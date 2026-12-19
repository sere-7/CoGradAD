from math import isfinite, isqrt, log

import torch
from torch.nn import functional as F


DEFAULT_LSE_TAU = 2.0


def lse_image_score_pool(logits, tau=DEFAULT_LSE_TAU):
    """Pool patch logits with temperature-scaled mean LogSumExp (K-free, strictly monotonic)."""
    if not isfinite(tau) or tau <= 0:
        raise ValueError("LSE temperature tau must be finite and positive")
    scores = logits.flatten(start_dim=1)
    return (torch.logsumexp(tau * scores, dim=1) - log(scores.shape[1])) / tau


def _patch_positive_mask(logits, masks):
    side = isqrt(logits.shape[1])
    if side * side != logits.shape[1]:
        raise ValueError("Patch scores must form a square grid")
    return F.adaptive_max_pool2d(masks[:, None].float(), (side, side)).flatten(1) > 0.5


def upsample_patch_logits(logits, size):
    side = isqrt(logits.shape[1])
    if side * side != logits.shape[1]:
        raise ValueError("Patch scores must form a square grid")
    return F.interpolate(
        logits.reshape(logits.shape[0], 1, side, side),
        size=size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def supervision_loss(logits, masks, labels, image_bias, *, lse_tau=DEFAULT_LSE_TAU):
    pixel_logits = upsample_patch_logits(logits, masks.shape[-2:])
    probabilities = pixel_logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pixel_logits, masks, reduction="none")
    pt = torch.where(masks == 1, probabilities, 1 - probabilities)
    alpha = torch.where(masks == 1, 0.25, 0.75)
    focal = (alpha * (1 - pt).pow(4) * ce).mean()

    probabilities = probabilities.flatten(1)
    targets = masks.flatten(1)
    intersection = (probabilities * targets).sum(dim=1)
    denominator = probabilities.sum(dim=1) + targets.sum(dim=1)
    dice = (1 - (2 * intersection + 1) / (denominator + 1)).mean()
    image_logits = lse_image_score_pool(logits, tau=lse_tau) + image_bias
    bce = F.binary_cross_entropy_with_logits(image_logits, labels)
    return focal, dice, bce


def hard_patch_ranking_loss(logits, masks, *, rank_top_k=50, margin=1.0):
    """Rank weakest anomalous patches above strongest normal patches both intra-image and across paired normal images."""
    if rank_top_k <= 0:
        raise ValueError("rank_top_k must be positive")
    if not isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    patch_positive = _patch_positive_mask(logits, masks)
    cross_normal_hards = [
        image_logits.topk(min(rank_top_k, image_logits.numel()), largest=True).values
        for image_logits, positives in zip(logits, patch_positive)
        if not positives.any()
    ]
    losses = []
    for image_logits, positives in zip(logits, patch_positive):
        anomaly_scores = image_logits[positives]
        if anomaly_scores.numel() == 0:
            continue
        anomaly_hard = anomaly_scores.topk(min(rank_top_k, anomaly_scores.numel()), largest=False).values
        terms = []
        normal_scores = image_logits[~positives]
        if normal_scores.numel() > 0:
            intra_hard = normal_scores.topk(min(rank_top_k, normal_scores.numel()), largest=True).values
            terms.append(F.softplus(margin + intra_hard[:, None] - anomaly_hard[None, :]).mean())
        if cross_normal_hards:
            cross_losses = [
                F.softplus(margin + cross_hard[:, None] - anomaly_hard[None, :]).mean()
                for cross_hard in cross_normal_hards
            ]
            terms.append(torch.stack(cross_losses).mean())
        if terms:
            losses.append(torch.stack(terms).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()
