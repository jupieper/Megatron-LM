"""AdEMAMix (Pagliardini et al., arXiv:2409.03137): two implementations.

  --optimizer ademamix        -> AdEMAMix       swiss-ai/Megatron-LM (Apertus) code, copied unchanged
  --optimizer ademamix_fused  -> AdEMAMixFused  fused, in-place Triton step (below)

AdEMAMixFused:

Numerics follow the AdEMAMix implementation used for Apertus (swiss-ai Megatron-LM fork):
  m1 = b1*m1 + (1-b1)*g            (fast EMA, bias-corrected)
  m2 = b3*m2 + (1-b3)*g            (slow EMA, NOT bias-corrected)
  nu = b2*nu + (1-b2)*g^2          (bias-corrected)
  p -= lr * ( (m1/bc1 + alpha*m2) / (sqrt(nu)/sqrt(bc2) + eps) + wd*p )
  alpha: linear warmup 0 -> alpha;  beta3: warmup linear in half-life space from b1 -> b3.
State names: exp_avg_fast / exp_avg_slow / exp_avg_sq (as in the swiss-ai fork).

Env: ADEMAMIX_TRITON=0 makes AdEMAMixFused fall back to a plain PyTorch step (debugging only;
for the swiss-ai baseline use --optimizer ademamix).
"""
import math
import os

import torch
from typing import List, Dict, Optional, Callable, Tuple, Any

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None


def alpha_at(step, alpha_end, warmup):
    if not warmup or warmup <= 0:
        return alpha_end
    return min(step / warmup, 1.0) * alpha_end


def _half_life(beta, eps=1e-8):
    # eps matches swiss-ai's linear_hl_warmup_scheduler exactly
    return math.log(0.5) / math.log(beta + eps) - 1.0


def beta3_at(step, beta_start, beta_end, warmup):
    if not warmup or warmup <= 0 or step >= warmup:
        return beta_end
    frac = step / warmup
    t = (1.0 - frac) * _half_life(beta_start) + frac * _half_life(beta_end)
    return 0.5 ** (1.0 / (t + 1.0))


if triton is not None:

    @triton.jit
    def _ademamix_kernel(p_ptr, g_ptr, m1_ptr, m2_ptr, nu_ptr, n_elements,
                         lr, b1, b2, b3, alpha, eps, wd, inv_bc1, inv_sqrt_bc2,
                         BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        p = tl.load(p_ptr + offs, mask=mask)
        g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
        m1 = tl.load(m1_ptr + offs, mask=mask)
        m2 = tl.load(m2_ptr + offs, mask=mask)
        nu = tl.load(nu_ptr + offs, mask=mask)
        m1 = b1 * m1 + (1.0 - b1) * g
        m2 = b3 * m2 + (1.0 - b3) * g
        nu = b2 * nu + (1.0 - b2) * g * g
        update = (m1 * inv_bc1 + alpha * m2) / (tl.sqrt(nu) * inv_sqrt_bc2 + eps)
        p = p - lr * (update + wd * p)
        tl.store(p_ptr + offs, p, mask=mask)
        tl.store(m1_ptr + offs, m1, mask=mask)
        tl.store(m2_ptr + offs, m2, mask=mask)
        tl.store(nu_ptr + offs, nu, mask=mask)


def _torch_step_(p, g, m1, m2, nu, lr, b1, b2, b3, alpha, eps, wd, inv_bc1, inv_sqrt_bc2):
    g = g.float()
    m1.mul_(b1).add_(g, alpha=1 - b1)
    m2.mul_(b3).add_(g, alpha=1 - b3)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    denom = nu.sqrt().mul_(inv_sqrt_bc2).add_(eps)
    update = (m1 * inv_bc1).add_(m2, alpha=alpha).div_(denom)
    if wd != 0:
        update.add_(p, alpha=wd)
    p.add_(update, alpha=-lr)


class AdEMAMixFused(torch.optim.Optimizer):
    BLOCK = 4096

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=2.0,
                 beta3_warmup=None, alpha_warmup=None, eps=1e-8, weight_decay=0.0):
        if not 0.0 < betas[0] < 1.0:
            raise ValueError("this fused version needs 0 < beta1 < 1 (the fork supports beta1=0)")
        defaults = dict(lr=lr, betas=betas, alpha=alpha, beta3_warmup=beta3_warmup,
                        alpha_warmup=alpha_warmup, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.use_triton = triton is not None and os.environ.get("ADEMAMIX_TRITON", "1") == "1"

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            group["step"] = step = group.get("step", 0) + 1
            b1, b2, b3_end = group["betas"]
            b3 = beta3_at(step, b1, b3_end, group["beta3_warmup"])
            alpha = alpha_at(step, group["alpha"], group["alpha_warmup"])
            scalars = (float(group["lr"]), b1, b2, b3, alpha, float(group["eps"]),
                       float(group["weight_decay"]), 1.0 / (1.0 - b1 ** step),
                       1.0 / math.sqrt(1.0 - b2 ** step))
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "exp_avg_slow" not in st:
                    st["exp_avg_fast"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_slow"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                m1, m2, nu = st["exp_avg_fast"], st["exp_avg_slow"], st["exp_avg_sq"]
                fused_ok = (self.use_triton and p.dtype == torch.float32
                            and all(t.is_contiguous() for t in (p, p.grad, m1, m2, nu))
                            and (p.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"))
                if fused_ok:
                    n = p.numel()
                    grid = (triton.cdiv(n, self.BLOCK),)
                    _ademamix_kernel[grid](p, p.grad, m1, m2, nu, n, *scalars,
                                           BLOCK=self.BLOCK, num_warps=8)
                else:
                    _torch_step_(p, p.grad, m1, m2, nu, *scalars)
        return loss


# ---------------------------------------------------------------------------------------------
# swiss-ai reference implementation: swiss-ai/Megatron-LM @ 04edde0,
# megatron/core/optimizer/ademamix.py, copied unchanged below this line.
# (state_tensor_names, needed for checkpoint resume, is set where it is built in __init__.py.)
# ---------------------------------------------------------------------------------------------

def linear_warmup_scheduler(step: int, alpha_end: float, alpha_start: float = 0, warmup: int = 1) -> float:
    """Linear warmup scheduler for alpha parameter."""
    if step < warmup:
        a = step / float(warmup)
        return (1.0 - a) * alpha_start + a * alpha_end
    return alpha_end

def linear_hl_warmup_scheduler(step: int, beta_end: float, beta_start: float = 0, warmup: int = 1) -> float:
    """Half-life warmup scheduler for beta3 parameter."""
    def f(beta: float, eps: float = 1e-8) -> float:
        return math.log(0.5) / math.log(beta + eps) - 1

    def f_inv(t: float) -> float:
        return math.pow(0.5, 1 / (t + 1))

    if step < warmup:
        a = step / float(warmup)
        return f_inv((1.0 - a) * f(beta_start) + a * f(beta_end))
    return beta_end


class AdEMAMix(torch.optim.Optimizer):
    """
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.9999),
        alpha: float = 2.0,
        beta3_warmup: Optional[int] = None,
        alpha_warmup: Optional[int] = None,
        eps: float = 1e-8,
        weight_decay: float = 0
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if not 0.0 <= betas[2] < 1.0:
            raise ValueError(f"Invalid beta3 parameter: {betas[2]}")
        if not 0.0 <= alpha:
            raise ValueError(f"Invalid alpha value: {alpha}")

        defaults = dict(
            lr=lr,
            betas=betas,
            alpha=alpha,
            beta3_warmup=beta3_warmup,
            alpha_warmup=alpha_warmup,
            eps=eps,
            weight_decay=weight_decay,
            step=0
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            group["step"] += 1
            lr = group["lr"]
            lmbda = group["weight_decay"]
            eps = group["eps"]
            beta1, beta2, beta3_final = group["betas"]
            beta3_warmup = group["beta3_warmup"]
            alpha_final = group["alpha"]
            alpha_warmup = group["alpha_warmup"]
            step = group["step"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdEMAMix does not support sparse gradients.")

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    # state["step"] = torch.zeros((1,), dtype=torch.float32, device=p.device)
                    if beta1 != 0.0:  # save memory in case beta1 is 0.0
                        state["exp_avg_fast"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_slow"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"]   = torch.zeros_like(p, memory_format=torch.preserve_format)

                if beta1 != 0.0:
                    exp_avg_fast  = state["exp_avg_fast"]
                exp_avg_slow  = state["exp_avg_slow"]
                exp_avg_sq    = state["exp_avg_sq"]

                bias_correction1 = 1.0 - (beta1 ** step)
                bias_correction2 = 1.0 - (beta2 ** step)

                # Compute the effective alpha and beta3 in case warmup is used
                if alpha_warmup is not None:
                    alpha = linear_warmup_scheduler(step, alpha_end=alpha_final, alpha_start=0, warmup=alpha_warmup)
                else:
                    alpha = alpha_final

                if beta3_warmup is not None:
                    beta3 = linear_hl_warmup_scheduler(step, beta_end=beta3_final, beta_start=beta1, warmup=beta3_warmup)
                else:
                    beta3 = beta3_final

                if beta1 != 0.0:
                    exp_avg_fast.mul_(beta1).add_(grad, alpha=1 - beta1)
                else:
                    exp_avg_fast = grad
                exp_avg_slow.mul_(beta3).add_(grad, alpha=1 - beta3)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

                update = (
                    exp_avg_fast.div(bias_correction1) + alpha * exp_avg_slow
                ) / denom

                # decay
                update.add_(p, alpha=lmbda)

                p.add_(update, alpha=-lr)

        return loss
