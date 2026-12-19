"""Self-Affinity Logit Propagation (SALP), Section 3.4 of CoGradAD."""

import math

import torch
from torch.nn import functional as F

SALP_KAPPA = 15.0


@torch.no_grad()
def compute_self_affinity(features, *, kappa=SALP_KAPPA):
    """Build the row-normalized patch affinity matrix A in Eq. (9)."""
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(f"kappa must be finite and positive, got {kappa}")
    if not features:
        raise ValueError("Expected non-empty multi-layer patch features")
    sim_sum = None
    for patches in features:
        z = F.layer_norm(patches.float(), (patches.shape[-1],))
        z_unit = F.normalize(z, dim=-1, eps=1e-6)
        layer_sim = torch.bmm(z_unit, z_unit.transpose(1, 2))
        sim_sum = layer_sim if sim_sum is None else sim_sum + layer_sim
    similarity = (sim_sum / len(features)).clamp(-1.0, 1.0)
    return torch.softmax(kappa * similarity, dim=-1)


@torch.no_grad()
def apply_salp(logits, features, *, kappa=SALP_KAPPA):
    """Propagate patch logits within each image before pooling and upsampling."""
    affinity = compute_self_affinity(features, kappa=kappa)
    propagated = torch.bmm(affinity, logits.float().unsqueeze(-1)).squeeze(-1)
    return propagated.to(dtype=logits.dtype)
