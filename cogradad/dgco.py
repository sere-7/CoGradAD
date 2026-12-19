"""Decoupled Gradient Consensus Optimization (DGCO), Section 3.3 of CoGradAD."""

import math

import torch
from torch.optim import Optimizer

MIN_ENERGY = 1e-12
DGCO_RHO = 0.3
DGCO_EMA_BETA = 0.5


@torch.no_grad()
def update_gradient_ema(gradients, previous, beta=DGCO_EMA_BETA):
    """Update each category's gradient in a fixed category order (Eq. 4)."""
    if previous is None:
        return gradients.detach().clone()
    return previous.mul_(beta).add_(gradients.detach(), alpha=1.0 - beta)


@torch.no_grad()
def extract_gradient_consensus(
    class_gradients,
    *,
    rho=DGCO_RHO,
):
    """Extract a task's consensus from per-category gradients (C, L, D).

    Section 3.3.1, Eqs. (5)-(7). For each singular direction, h measures
    agreement across categories. The retained weight is max(h, 0) ** rho.
    """
    if rho <= 0 or not math.isfinite(rho):
        raise ValueError("DGCO exponent rho must be finite and positive")
    if class_gradients.ndim != 3:
        raise ValueError(
            f"Expected class_gradients of shape (C, L, D), got {tuple(class_gradients.shape)}"
        )

    num_classes, num_layers, _ = class_gradients.shape
    work_grads = class_gradients.detach().float()
    raw_mean = work_grads.mean(dim=0)  # (L, D)
    if num_classes <= 1:
        return raw_mean.to(dtype=class_gradients.dtype)

    filtered_layers = []
    for layer in range(num_layers):
        g_mat = work_grads[:, layer, :].T  # (D, C)
        raw_l = raw_mean[layer]
        raw_energy = float(raw_l.square().sum().item())
        if raw_energy <= MIN_ENERGY and float(g_mat.square().sum().item()) <= MIN_ENERGY:
            filtered_layers.append(torch.zeros_like(raw_l, dtype=class_gradients.dtype))
            continue

        u, singular_values, vh = torch.linalg.svd(g_mat, full_matrices=False)
        coeffs = singular_values[:, None] * vh  # (r, C)
        sum_c = coeffs.sum(dim=1)
        abs_sum_c = coeffs.abs().sum(dim=1)
        sq_sum_c = coeffs.square().sum(dim=1)
        cross_num = sum_c.square() - sq_sum_c
        cross_den = (abs_sum_c.square() - sq_sum_c).clamp_min(0.0)
        agreement = torch.where(
            cross_den > MIN_ENERGY,
            (cross_num / cross_den.clamp_min(MIN_ENERGY)).clamp(-1.0, 1.0),
            torch.zeros_like(cross_num),
        )
        mode_weights = agreement.clamp_min(0.0).pow(rho)
        mean_coeffs = sum_c / num_classes
        filtered_l = u @ (mode_weights * mean_coeffs)
        filtered_layers.append(filtered_l.to(dtype=class_gradients.dtype))

    return torch.stack(filtered_layers, dim=0)


@torch.no_grad()
def apply_dgco(
    loc_gradients,
    cls_gradients,
    *,
    rho=DGCO_RHO,
):
    """Apply DGCO to the localization and detection gradients (Section 3.3)."""
    loc_cons = extract_gradient_consensus(loc_gradients, rho=rho)
    cls_cons = extract_gradient_consensus(cls_gradients, rho=rho)
    return asymmetric_gradient_fusion(loc_cons, cls_cons)


@torch.no_grad()
def asymmetric_gradient_fusion(loc_cons, cls_cons):
    """Cap the detection gradient and project out conflicts with localization (Eq. 8)."""
    combined_layers = []
    num_layers = loc_cons.size(0)
    for layer in range(num_layers):
        g_loc = loc_cons[layer].float()
        g_cls = cls_cons[layer].float()
        loc_norm_sq = float(torch.dot(g_loc, g_loc).item())
        cls_norm_sq = float(torch.dot(g_cls, g_cls).item())
        raw_dot = float(torch.dot(g_cls, g_loc).item())
        loc_norm = math.sqrt(max(loc_norm_sq, 0.0))
        cls_norm = math.sqrt(max(cls_norm_sq, 0.0))
        cap_scale = 1.0
        if cls_norm > loc_norm and loc_norm > MIN_ENERGY:
            cap_scale = loc_norm / cls_norm
            g_cls = g_cls * cap_scale
        dot = raw_dot * cap_scale
        if dot < 0.0 and loc_norm_sq > MIN_ENERGY:
            g_cls = g_cls - (dot / loc_norm_sq) * g_loc
        combined_layers.append((g_loc + g_cls).to(dtype=loc_cons.dtype))

    return torch.stack(combined_layers, dim=0)


class LayerWiseAdamW(Optimizer):
    """Use one second moment per layer of the scoring weights (Section 3.3.2).

    For scalar and per-layer bias parameters, each entry has its own second moment.
    """

    def __init__(self, params, lr=1e-3, betas=(0.5, 0.999), eps=1e-8, weight_decay=0.0):
        if lr <= 0.0 or not math.isfinite(lr):
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0 or not math.isfinite(eps):
            raise ValueError(f"Invalid epsilon value: {eps}")
        if weight_decay < 0.0 or not math.isfinite(weight_decay):
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta parameters: {betas}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("LayerWiseAdamW does not support sparse gradients")

                state = self.state[param]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=param.device)
                    state["exp_avg"] = torch.zeros_like(param)
                    sq_shape = (param.size(0), 1) if param.ndim >= 2 else param.shape
                    state["exp_avg_sq"] = torch.zeros(sq_shape, dtype=torch.float32, device=param.device)

                if weight_decay != 0.0:
                    param.mul_(1.0 - lr * weight_decay)

                step_tensor = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                step_tensor.add_(1.0)
                step_val = float(step_tensor.item())

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                if param.ndim >= 2:
                    mean_sq = grad.float().flatten(1).square().mean(dim=-1, keepdim=True)
                else:
                    mean_sq = grad.float().square()
                exp_avg_sq.mul_(beta2).add_(mean_sq, alpha=1.0 - beta2)

                bias_correction1 = 1.0 - beta1 ** step_val
                bias_correction2 = 1.0 - beta2 ** step_val
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                step_size = lr / bias_correction1
                if param.ndim > 2:
                    denom = denom.reshape((param.size(0),) + (1,) * (param.ndim - 1))
                param.add_(exp_avg / denom.to(dtype=exp_avg.dtype), alpha=-step_size)

        return loss
