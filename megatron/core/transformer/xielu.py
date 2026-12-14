"""xIELU activation for Megatron-LM MLPs: two implementations.

  --xielu        -> XIELU       faithful port of swiss-ai/Megatron-LM (Apertus) megatron/core/activations.py
  --xielu-fused  -> XIELUFused  optimized version (custom autograd, fp32 math, saves only x)

Both register their alphas for the TP gradient sum in finalize_model_grads. The swiss-ai
fork does not do this; it is a correctness fix, not part of the activation kernel, so the
two flags differ only in the activation implementation.

xIELU (Huang & Schlag, arXiv:2411.13010; used in Apertus).

    y = a_p * x^2 + beta * x                          for x > 0
    y = a_n * (expm1(min(x, eps)) - x) + beta * x     for x <= 0
    a_p = softplus(alpha_p),  a_n = beta + softplus(alpha_n)   (one scalar pair per layer)


Differences from a plain PyTorch / jit_fuser version:
  * custom autograd: only the input x is saved for backward (fc2 already saves the output),
    so activation memory matches SwiGLU instead of holding x^2, expm1(x), masks, ...
  * forward and backward are each one torch.compile'd region -> one fused elementwise
    kernel forward, one fused elementwise+reduction kernel backward.
  * alpha grads are partial sums on each tensor-parallel rank (each rank only sees its
    slice of the FFN dimension). The params carry `xielu_tp_partial_grad = True`, which
    finalize_model_grads._allreduce_non_tensor_model_parallel_grads sums over TP.

Env: XIELU_COMPILE=0 disables torch.compile (reference/debug path).
"""
import math
import os

import torch
import torch.nn.functional as F

from megatron.core.transformer.module import MegatronModule


def _inv_softplus(v: float) -> float:
    return v + math.log(-math.expm1(-v))


def _up(t):
    # compute in fp32 for bf16/fp16 inputs; keep fp32/fp64 as is
    return t.float() if t.dtype in (torch.bfloat16, torch.float16) else t


def _xielu_fwd(x, a_p, a_n, beta: float, eps: float):
    xf = _up(x)
    neg = a_n * (torch.expm1(torch.clamp(xf, max=eps)) - xf)
    y = torch.where(xf > 0, a_p * xf * xf, neg) + beta * xf
    return y.to(x.dtype)


def _xielu_bwd(x, g, a_p, a_n, beta: float, eps: float):
    xf, gf = _up(x), _up(g)
    pos = xf > 0
    xc = torch.clamp(xf, max=eps)
    d_expm1 = torch.where(xf < eps, torch.exp(xc), torch.zeros_like(xf))
    dydx = torch.where(pos, 2.0 * a_p * xf, a_n * (d_expm1 - 1.0)) + beta
    d_ap = torch.sum(gf * torch.where(pos, xf * xf, torch.zeros_like(xf)))
    d_an = torch.sum(gf * torch.where(pos, torch.zeros_like(xf), torch.expm1(xc) - xf))
    return (gf * dydx).to(g.dtype), d_ap, d_an


if os.environ.get("XIELU_COMPILE", "1") == "1":
    _fwd = torch.compile(_xielu_fwd, dynamic=True)
    _bwd = torch.compile(_xielu_bwd, dynamic=True)
else:
    _fwd, _bwd = _xielu_fwd, _xielu_bwd


class _XIELUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha_p, alpha_n, beta, eps):
        a_p = F.softplus(_up(alpha_p))
        a_n = beta + F.softplus(_up(alpha_n))
        ctx.save_for_backward(x, alpha_p, alpha_n)
        ctx.beta, ctx.eps = beta, eps
        return _fwd(x, a_p, a_n, beta, eps)

    @staticmethod
    def backward(ctx, grad_out):
        x, alpha_p, alpha_n = ctx.saved_tensors
        a_p = F.softplus(_up(alpha_p))
        a_n = ctx.beta + F.softplus(_up(alpha_n))
        dx, d_ap, d_an = _bwd(x, grad_out.contiguous(), a_p, a_n, ctx.beta, ctx.eps)
        # chain rule through the softplus re-parameterisation
        g_alpha_p = (d_ap * torch.sigmoid(_up(alpha_p))).to(alpha_p.dtype).reshape(alpha_p.shape)
        g_alpha_n = (d_an * torch.sigmoid(_up(alpha_n))).to(alpha_n.dtype).reshape(alpha_n.shape)
        return dx, g_alpha_p, g_alpha_n, None, None


class XIELUFused(MegatronModule):
    """Optimized xIELU. Same parameterisation/initialisation as Apertus (alpha_p=alpha_n=0.8, beta=0.5).

    MegatronModule (not nn.Module) so MLP.sharded_state_dict can checkpoint the alphas.
    """

    def __init__(self, config, alpha_p_init=0.8, alpha_n_init=0.8, beta=0.5, eps=-1e-6):
        super().__init__(config)
        self.beta, self.eps = float(beta), float(eps)
        self.alpha_p = torch.nn.Parameter(torch.tensor([_inv_softplus(alpha_p_init)]))
        self.alpha_n = torch.nn.Parameter(torch.tensor([_inv_softplus(alpha_n_init - beta)]))
        for p in (self.alpha_p, self.alpha_n):
            p.xielu_tp_partial_grad = True  # summed over TP in finalize_model_grads

    def forward(self, x):
        return _XIELUFunction.apply(x, self.alpha_p, self.alpha_n, self.beta, self.eps)



# ---------------------------------------------------------------------------------------------
# swiss-ai reference implementation, ported from swiss-ai/Megatron-LM @ 04edde0,
# megatron/core/activations.py L32-L51. Two deliberate deviations, neither changes the math:
#   * torch.compile is applied directly: the fork's jit_fuser is torch.compile, while in
#     Megatron v0.17 jit_fuser defaults to torch.jit.script unless enable_jit_fuser() is called.
#   * eps is created on CPU when no GPU is present (the fork hardcodes device='cuda').
# Plus the TP-partial-grad tag (see module docstring).
# ---------------------------------------------------------------------------------------------
@torch.compile
def compiled_xielu(x, alpha_p, alpha_n, beta=0.5, eps=-1e-6):
    return torch.where(x > 0,
                      alpha_p * x * x + beta * x,
                      alpha_n * torch.expm1(torch.min(x, eps)) - alpha_n * x + beta * x)


class XIELU(MegatronModule):
    def __init__(self, config=None, alpha_p_init=0.8, alpha_n_init=0.8, beta=0.5, eps=-1e-6, dtype=torch.float32):
        super().__init__(config=config)
        self.config = config
        self.alpha_p = torch.nn.Parameter(torch.log(torch.exp(torch.tensor(alpha_p_init, dtype=dtype)) - 1.0).unsqueeze(0))
        self.alpha_n = torch.nn.Parameter(torch.log(torch.exp(torch.tensor(alpha_n_init - beta, dtype=dtype)) - 1.0).unsqueeze(0))
        self.beta = beta
        self.eps = torch.tensor(eps, dtype=dtype, device='cuda' if torch.cuda.is_available() else 'cpu')
        for p in (self.alpha_p, self.alpha_n):
            p.xielu_tp_partial_grad = True  # summed over TP in finalize_model_grads (not in the fork)

    def forward(self, x):
        alpha_p = F.softplus(self.alpha_p)
        alpha_n = self.beta + F.softplus(self.alpha_n)
        return compiled_xielu(x, alpha_p, alpha_n, self.beta, self.eps)
