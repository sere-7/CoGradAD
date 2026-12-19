import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)
from skimage import measure


def cal_pro_score(masks, anomaly_maps, max_step=200, expect_fpr=0.3):
    """Compute per-region overlap integrated up to ``expect_fpr``.

    Connected components and score orderings are independent of the decision
    threshold.  Precomputing them avoids the former ``threshold x image``
    connected-component loop while preserving the same threshold grid and
    strict ``score > threshold`` decision rule.
    """
    masks = np.asarray(masks)
    anomaly_maps = np.asarray(anomaly_maps)
    if masks.shape != anomaly_maps.shape:
        raise ValueError("PRO masks and anomaly maps must have matching shapes")
    if masks.ndim != 3:
        raise ValueError("PRO expects arrays with shape [images, height, width]")
    if max_step <= 0:
        raise ValueError("max_step must be positive")
    if not 0 < expect_fpr <= 1:
        raise ValueError("expect_fpr must be in (0, 1]")
    if not np.isfinite(anomaly_maps).all():
        raise ValueError("PRO anomaly maps contain NaN or infinite values")

    min_threshold, max_threshold = anomaly_maps.min(), anomaly_maps.max()
    if max_threshold <= min_threshold:
        return 0.0
    thresholds = np.linspace(
        min_threshold, max_threshold, num=max_step, endpoint=False
    )

    foreground = masks != 0
    normal_scores = np.sort(anomaly_maps[~foreground].reshape(-1))
    if normal_scores.size == 0:
        return 0.0
    normal_above = normal_scores.size - np.searchsorted(
        normal_scores, thresholds, side="right"
    )
    fprs = normal_above.astype(np.float64) / normal_scores.size

    region_overlaps = []
    for anomaly_map, mask in zip(anomaly_maps, foreground):
        labels = measure.label(mask)
        for region in measure.regionprops(labels):
            coordinates = region.coords
            scores = np.sort(
                anomaly_map[coordinates[:, 0], coordinates[:, 1]].reshape(-1)
            )
            above = scores.size - np.searchsorted(
                scores, thresholds, side="right"
            )
            region_overlaps.append(above.astype(np.float64) / region.area)
    pros = (
        np.mean(np.stack(region_overlaps, axis=0), axis=0)
        if region_overlaps
        else np.zeros_like(thresholds, dtype=np.float64)
    )

    selected = fprs < expect_fpr
    fprs, pros = fprs[selected], pros[selected]
    if len(fprs) < 2:
        return 0.0
    fprs = (fprs - fprs.min()) / (fprs.max() - fprs.min() + 1e-8)
    return auc(fprs, pros)


def cal_f1_max(targets, predictions):
    """Return the best F1 score across all prediction thresholds."""
    precision, recall, _ = precision_recall_curve(targets, predictions)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    return float(np.max(f1_scores))


def safe_metric(metric_func, targets, predictions):
    if len(np.unique(targets)) <= 1:
        return np.nan
    return metric_func(targets, predictions)


def binary_ranking_metrics(targets, predictions):
    """Compute AUROC, average precision and F1-max from one stable sort.

    The three ranking metrics previously called separate scikit-learn helpers,
    each of which sorted the same (very large) pixel-score vector.  This
    implementation groups tied scores after one descending stable sort and
    derives all three metrics from the shared cumulative confusion counts.
    """
    targets = np.asarray(targets).ravel()
    predictions = np.asarray(predictions).ravel()
    if targets.shape != predictions.shape:
        raise ValueError(
            "Targets and predictions must have identical flattened shapes, "
            f"got {targets.shape} and {predictions.shape}"
        )
    if targets.size == 0:
        raise ValueError("Cannot compute ranking metrics from empty arrays")
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain NaN or infinite values")

    positive = targets > 0.5
    positive_count = int(positive.sum())
    negative_count = int(positive.size - positive_count)
    if positive_count == 0 or negative_count == 0:
        return np.nan, np.nan, np.nan

    # Stable sorting plus score-group reduction matches sklearn's treatment of
    # tied predictions: every sample with the same score shares one threshold.
    order = np.argsort(predictions, kind="mergesort")[::-1]
    sorted_predictions = predictions[order]
    sorted_positive = positive[order]
    distinct_indices = np.flatnonzero(np.diff(sorted_predictions))
    threshold_indices = np.r_[distinct_indices, positive.size - 1]

    true_positives = np.cumsum(sorted_positive, dtype=np.float64)[
        threshold_indices
    ]
    false_positives = 1 + threshold_indices - true_positives
    recall = true_positives / positive_count
    precision = true_positives / (true_positives + false_positives)

    # Non-interpolated AP, identical to sklearn's binary average precision:
    # each recall increment is weighted by precision at that threshold.
    recall_increment = np.diff(np.r_[0.0, recall])
    average_precision = float(np.sum(recall_increment * precision))

    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    f1_max = float(np.max(f1_scores))

    false_positive_rate = false_positives / negative_count
    true_positive_rate = recall
    roc_auc = float(
        auc(
            np.r_[0.0, false_positive_rate],
            np.r_[0.0, true_positive_rate],
        )
    )
    return roc_auc, average_precision, f1_max


def image_level_metrics(results, obj, metric):
    targets = np.asarray(results[obj]["gt_sp"])
    predictions = np.asarray(results[obj]["pr_sp"])
    metrics = {
        "image-auroc": roc_auc_score,
        "image-ap": average_precision_score,
        "image-f1max": cal_f1_max,
    }
    if metric not in metrics:
        raise ValueError(f"Unknown image metric: {metric}")
    return safe_metric(metrics[metric], targets, predictions)


def pixel_level_metrics(results, obj, metric, compute_pro=False):
    targets = np.asarray(results[obj]["imgs_masks"])
    predictions = np.asarray(results[obj]["anomaly_maps"])
    if targets.ndim == 4:
        targets = targets.squeeze(1)
    if predictions.ndim == 4:
        predictions = predictions.squeeze(1)

    if metric == "pixel-pro":
        return cal_pro_score(targets, predictions) if compute_pro else None

    metrics = {
        "pixel-auroc": roc_auc_score,
        "pixel-ap": average_precision_score,
        "pixel-f1max": cal_f1_max,
    }
    if metric not in metrics:
        raise ValueError(f"Unknown pixel metric: {metric}")
    return safe_metric(metrics[metric], targets.ravel(), predictions.ravel())


def pixel_level_metric_bundle(results, obj):
    """Return exact pixel AUROC/AP/F1-max while sorting predictions once."""
    targets = np.asarray(results[obj]["imgs_masks"])
    predictions = np.asarray(results[obj]["anomaly_maps"])
    if targets.ndim == 4:
        targets = targets.squeeze(1)
    if predictions.ndim == 4:
        predictions = predictions.squeeze(1)
    return binary_ranking_metrics(targets, predictions)
