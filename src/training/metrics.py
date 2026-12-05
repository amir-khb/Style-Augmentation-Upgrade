"""
Evaluation metrics for multi-label classification.
Computes mAP, OF1, CF1, OP, OR, CP, CR over the 6 shared labels.

F1/precision/recall are computed using per-label threshold tuned on the
source validation set (passed via `thresholds`).  If no thresholds are
supplied, the threshold is found that maximises CF1 on the same set being
evaluated (upper bound — use only for sanity checks, not paper numbers).
"""
import numpy as np
from sklearn.metrics import average_precision_score


def find_optimal_thresholds(targets: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """
    Find the per-label decision threshold that maximises per-label F1.
    Call on the SOURCE VALIDATION SET and pass the result to compute_metrics
    for the test set.

    Returns thresholds: (L,) array of float in [0, 1].
    """
    L = targets.shape[1]
    thresholds = np.zeros(L)
    for l in range(L):
        if targets[:, l].sum() == 0:
            thresholds[l] = 0.5
            continue
        best_f1, best_t = 0.0, 0.5
        for t in np.linspace(0.1, 0.9, 81):
            preds = (probs[:, l] >= t).astype(np.int32)
            tp = (preds * targets[:, l]).sum()
            fp = (preds * (1 - targets[:, l])).sum()
            fn = ((1 - preds) * targets[:, l]).sum()
            eps = 1e-8
            f1 = 2 * tp / (2 * tp + fp + fn + eps)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[l] = best_t
    return thresholds


def compute_metrics(all_targets: np.ndarray, all_probs: np.ndarray,
                    thresholds=None) -> dict:
    """
    Compute multi-label classification metrics.

    Args:
        all_targets : (N, L) binary ground-truth labels
        all_probs   : (N, L) predicted probabilities (after sigmoid)
        thresholds  : (L,) per-label decision thresholds, or a scalar.
                      If None, per-label optimal thresholds are found from
                      this same split (for sanity checks only).

    Returns:
        dict with keys: mAP, OF1, CF1, OP, OR, CP, CR, per_label_AP,
                        thresholds_used
    """
    N, L = all_targets.shape

    # Guard: replace any NaN/Inf in probabilities with 0.5 (maximally uncertain)
    if not np.isfinite(all_probs).all():
        all_probs = np.where(np.isfinite(all_probs), all_probs, 0.5)

    # Determine thresholds
    if thresholds is None:
        thresholds = find_optimal_thresholds(all_targets, all_probs)
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=np.float32), (L,)).copy()

    all_preds = (all_probs >= thresholds[np.newaxis, :]).astype(np.int32)

    # ── mAP ────────────────────────────────────────────────────────────────
    per_label_AP = np.zeros(L)
    for l in range(L):
        if all_targets[:, l].sum() > 0:
            per_label_AP[l] = average_precision_score(all_targets[:, l], all_probs[:, l])
        else:
            per_label_AP[l] = 0.0
    mAP = per_label_AP.mean()

    # ── Overall (micro) metrics ─────────────────────────────────────────────
    eps = 1e-8
    TP_all = (all_preds * all_targets).sum()
    FP_all = (all_preds * (1 - all_targets)).sum()
    FN_all = ((1 - all_preds) * all_targets).sum()

    OP = TP_all / (TP_all + FP_all + eps)
    OR = TP_all / (TP_all + FN_all + eps)
    OF1 = 2 * OP * OR / (OP + OR + eps)

    # ── Per-class (macro) metrics ───────────────────────────────────────────
    CP_list, CR_list, CF1_list = [], [], []
    for l in range(L):
        tp  = (all_preds[:, l] * all_targets[:, l]).sum()
        fp  = (all_preds[:, l] * (1 - all_targets[:, l])).sum()
        fn  = ((1 - all_preds[:, l]) * all_targets[:, l]).sum()
        cp  = tp / (tp + fp + eps)
        cr  = tp / (tp + fn + eps)
        cf1 = 2 * cp * cr / (cp + cr + eps)
        CP_list.append(cp); CR_list.append(cr); CF1_list.append(cf1)

    return {
        'mAP':            float(mAP),
        'OF1':            float(OF1),
        'CF1':            float(np.mean(CF1_list)),
        'OP':             float(OP),
        'OR':             float(OR),
        'CP':             float(np.mean(CP_list)),
        'CR':             float(np.mean(CR_list)),
        'per_label_AP':   per_label_AP.tolist(),
        'thresholds_used': thresholds.tolist(),
    }

    