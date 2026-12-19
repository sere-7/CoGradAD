"""Train the CoGradAD patch detector with class-balanced source updates."""

from math import cos, pi, sqrt
from pathlib import Path
from random import Random

import torch
from tqdm import tqdm

from dataset import Dataset
from utils import get_transform
from utils.logger import get_logger
from utils.loss import hard_patch_ranking_loss, supervision_loss
from utils.runtime import seed_data_worker, select_device, set_random_seed
from .dgco import LayerWiseAdamW, apply_dgco, update_gradient_ema
from .checkpoint import make_detector, save_checkpoint
from .model_load import load_visual, require_local_weights

ADAM_BETAS = (0.5, 0.999)
GRAD_CLIP = 5.0
WEIGHT_DECAY = 5.0
ASYM_LR_SCALE = 10.0
RANK_WEIGHT = 0.1


def _source_selection(dataset, categories):
    selected = set(categories or dataset.cls_names)
    if not selected or (categories and len(categories) != len(selected)):
        raise ValueError("Source categories must be nonempty and unique")
    missing = selected.difference(dataset.cls_names)
    if missing:
        raise ValueError(f"Missing source categories: {sorted(missing)}")
    indices_by_class = {name: ([], []) for name in sorted(selected)}
    for index, item in enumerate(dataset.data_all):
        category = item["cls_name"]
        if category not in selected:
            continue
        label = item["anomaly"]
        if label not in (0, 1):
            raise ValueError(f"Source labels must be binary: {item['img_path']}")
        mask_path = item.get("mask_path")
        if label and (not mask_path or not (Path(dataset.root) / mask_path).is_file()):
            raise ValueError(f"Source anomaly needs a pixel mask: {item['img_path']}")
        indices_by_class[category][int(label)].append(index)
    for category, (normal, abnormal) in indices_by_class.items():
        if not normal or not abnormal:
            raise ValueError(f"Source category {category} needs normal and annotated anomalous images")
    return indices_by_class


def _cosine_lr_scale(step, max_steps):
    return 0.5 * (1.0 + cos(pi * (step - 1) / max_steps))


def _step_batches(indices_by_class, max_steps, seed):
    """Build deterministic step-indexed class-balanced normal/anomaly pair batches."""
    rng = Random(seed)
    categories = list(indices_by_class)
    pool_state = {
        (category, label): [rng.sample(indices, len(indices)), 0]
        for category, label_indices in indices_by_class.items()
        for label, indices in enumerate(label_indices)
    }
    batches = []
    for _ in range(max_steps):
        batch = []
        for category in rng.sample(categories, len(categories)):
            for label in (0, 1):
                order, cursor = pool_state[(category, label)]
                if cursor >= len(order):
                    order = rng.sample(indices_by_class[category][label], len(order))
                    cursor = 0
                batch.append(order[cursor])
                pool_state[(category, label)] = [order, cursor + 1]
        batches.append(batch)
    return batches


def _encoded_batch(backbone, images, layers, batch_size, device):
    chunks = [
        backbone.encode_image(chunk.to(device, non_blocking=True), layers)
        for chunk in images.split(batch_size)
    ]
    return [torch.cat(level) for level in zip(*chunks)]


def _targets(items, device):
    labels = items["anomaly"].to(device, dtype=torch.float32, non_blocking=True)
    raw_masks = items["img_mask"].to(device, non_blocking=True).squeeze(1)
    if not torch.isfinite(raw_masks).all():
        raise ValueError("Source masks contain non-finite values")
    masks = (raw_masks > 0.5).float()
    # Tiny anomalies (e.g. a few pixels in high-res VisA images) can be attenuated into (0, 0.5]
    # by bilinear resizing; preserve their positive support instead of erasing the defect mask.
    erased_tiny = labels.bool() & ~masks.flatten(1).any(dim=1) & raw_masks.flatten(1).gt(0).any(dim=1)
    if erased_tiny.any():
        masks = torch.where(erased_tiny[:, None, None], (raw_masks > 0).float(), masks)
    if (masks.flatten(1).any(dim=1) != labels.bool()).any():
        raise ValueError("Source image labels and transformed masks disagree")
    return masks, labels


def _class_pair_gradients(detector, features, targets, *, lse_tau, rank_weight):
    masks, labels = targets
    aux_params = (detector.asym_scale, detector.asym_shift)
    loc_params = (detector.weights, *aux_params, detector.bias)
    cls_params = (detector.weights, *aux_params, detector.image_bias)
    loc_gradients, cls_gradients = [], []
    aux_gradients = [[], []]
    bias_gradients, image_bias_gradients = [], []
    losses_by_class, rank_losses = [], []
    for position in range(0, labels.numel(), 2):
        pair = slice(position, position + 2)
        logits = detector([level[pair] for level in features])
        focal, dice, bce = supervision_loss(
            logits, masks[pair], labels[pair], detector.image_bias, lse_tau=lse_tau,
        )
        rank = hard_patch_ranking_loss(logits, masks[pair]) if rank_weight else logits.new_zeros(())
        loc_loss = focal + dice + rank_weight * rank
        loc_grads = torch.autograd.grad(loc_loss, loc_params, retain_graph=True)
        cls_grads = torch.autograd.grad(bce, cls_params)
        loc_gradients.append(loc_grads[0])
        cls_gradients.append(cls_grads[0])
        for idx, gradients in enumerate(aux_gradients, start=1):
            gradients.append(loc_grads[idx] + cls_grads[idx])
        bias_gradients.append(loc_grads[-1])
        image_bias_gradients.append(cls_grads[-1])
        losses_by_class.append(torch.stack((focal, dice, bce)).detach())
        rank_losses.append(rank.detach())

    return (
        torch.stack(loc_gradients),
        torch.stack(cls_gradients),
        aux_params,
        tuple(torch.stack(grads).mean(dim=0) for grads in aux_gradients),
        torch.stack(bias_gradients).mean(dim=0),
        torch.stack(image_bias_gradients).mean(),
        torch.stack(losses_by_class).mean(dim=0),
        torch.stack(rank_losses).mean(),
    )


def _reorder_canonical(class_gradients, pair_categories, category_to_slot):
    ordered = torch.empty_like(class_gradients)
    for pair_pos, category in enumerate(pair_categories):
        ordered[category_to_slot[category]] = class_gradients[pair_pos]
    return ordered


def _run_dgco_step(loc_grads, cls_grads, pair_categories, category_to_slot, loc_ema, cls_ema, *, rho, beta):
    loc = _reorder_canonical(loc_grads, pair_categories, category_to_slot)
    cls = _reorder_canonical(cls_grads, pair_categories, category_to_slot)
    loc_ema = update_gradient_ema(loc, loc_ema, beta=beta)
    cls_ema = update_gradient_ema(cls, cls_ema, beta=beta)
    return apply_dgco(loc_ema, cls_ema, rho=rho), loc_ema, cls_ema


def train_source(args):
    device = select_device(args.gpu)
    set_random_seed(args.seed)
    output = Path(args.save_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh output directory for training")
    backbone_type = str(getattr(args, "backbone_type", "clip")).lower()
    args.backbone_type = backbone_type
    require_local_weights(args.model_path, backbone_type)
    preprocess, mask_transform = get_transform(args)
    dataset = Dataset(args.data_path, preprocess, mask_transform, args.dataset, mode=args.source_split, is_train=True)
    indices_by_class = _source_selection(dataset, args.categories)
    categories = list(indices_by_class)

    max_steps = args.max_steps
    backbone = load_visual(args.model_path, device, backbone_type=backbone_type)
    config = {
        "model_path": args.model_path,
        "backbone_type": backbone_type,
        "backbone_state_digest": backbone.pretrained_digest,
        "source_dataset": args.dataset,
        "categories": categories,
        "image_size": args.image_size,
        "extract_layers": args.extract_layers,
        "patch_scales": args.patch_scales,
        "max_steps": max_steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "rank_weight": args.rank_weight,
        "dgco_rho": args.dgco_rho,
        "dgco_ema_beta": args.dgco_ema_beta,
        "lse_tau": args.lse_tau,
        "seed": args.seed,
    }
    detector = make_detector(backbone, config, device)
    lr = args.learning_rate
    param_groups = [
        {"params": [detector.weights], "lr": lr, "weight_decay": args.weight_decay},
        {"params": [detector.bias], "lr": lr, "weight_decay": 0.0},
        {
            "params": [detector.asym_scale, detector.asym_shift],
            "lr": lr * ASYM_LR_SCALE,
            "weight_decay": args.weight_decay / ASYM_LR_SCALE,
        },
        {"params": [detector.image_bias], "lr": lr * sqrt(backbone.feature_dim), "weight_decay": 0.0},
    ]
    parameters = tuple(param for group in param_groups for param in group["params"])
    base_lrs = [group["lr"] for group in param_groups]
    optimizer = LayerWiseAdamW(param_groups, lr=lr, betas=ADAM_BETAS)
    detector.train()

    logger = get_logger(output, config)
    category_to_slot = {category: idx for idx, category in enumerate(categories)}
    dgco_loc_ema, dgco_cls_ema = None, None

    batches = _step_batches(indices_by_class, max_steps, args.seed)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=batches, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", worker_init_fn=seed_data_worker,
        generator=torch.Generator().manual_seed(args.seed),
    )

    last_loss = None
    progress = tqdm(loader, desc="Train", total=max_steps, dynamic_ncols=True)
    for step, items in enumerate(progress, start=1):
        targets = _targets(items, device)
        features = _encoded_batch(
            backbone, items["img"], args.extract_layers, args.batch_size, device,
        )
        (
            loc_grads, cls_grads, aux_params, aux_gradients,
            bias_gradient, image_bias_gradient, mean_losses, mean_rank,
        ) = _class_pair_gradients(
            detector, features, targets, lse_tau=args.lse_tau, rank_weight=args.rank_weight,
        )
        weight_gradient, dgco_loc_ema, dgco_cls_ema = _run_dgco_step(
            loc_grads, cls_grads, items["cls_name"][0::2], category_to_slot,
            dgco_loc_ema, dgco_cls_ema,
            rho=args.dgco_rho, beta=args.dgco_ema_beta,
        )

        lr_scale = _cosine_lr_scale(step, max_steps)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * lr_scale

        optimizer.zero_grad(set_to_none=True)
        detector.weights.grad = weight_gradient
        for param, grad in zip(aux_params, aux_gradients):
            param.grad = grad
        detector.bias.grad = bias_gradient
        detector.image_bias.grad = image_bias_gradient
        try:
            torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP, error_if_nonfinite=True)
        except RuntimeError:
            progress.close()
            nonfinite = [
                name for name, parameter in detector.named_parameters()
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            ]
            logger.exception(
                "Gradient clipping failed at step %d | images=%s | "
                "losses=%s | non-finite gradients=%s",
                step, items["img_path"], mean_losses.tolist(), nonfinite,
            )
            raise
        optimizer.step()

        focal, dice, bce = mean_losses
        loss = focal + dice + args.rank_weight * mean_rank + bce
        last_loss = loss.item()
        progress.set_postfix_str(f"loss={last_loss:.4f}", refresh=False)

    final = output / "final.pth"
    save_checkpoint(final, config, detector)
    if last_loss is not None:
        logger.info("Final loss  %.4f", last_loss, extra={"file_only": True})
    return final
