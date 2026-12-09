"""Class-wise GT components and sparse one-to-one IoU matching."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


CONNECTIVITY = np.ones((3, 3), dtype=bool)
IOU_LEVELS = (0.10, 0.25, 0.50)


def ground_truth(label):
    ids = np.zeros(label.shape, dtype=np.int32)
    classes = [0]
    for kind in range(1, 5):
        components, count = ndimage.label(label == kind, structure=CONNECTIVITY)
        active = components > 0
        ids[active] = components[active] + len(classes) - 1
        classes.extend([kind] * count)
    return ids, np.asarray(classes), np.bincount(ids.ravel(), minlength=len(classes))


def match_objects(n_gt, n_pred, gt, pred, iou, cutoff):
    """Dummy edges allow misses; one extra match outweighs any IoU tie-break."""
    if not n_gt or not n_pred:
        return np.array([], dtype=int), np.array([], dtype=int), np.array([])
    eligible = iou >= cutoff
    gt, pred, iou = gt[eligible], pred[eligible], iou[eligible]
    dummy = np.arange(n_gt)
    cost = coo_matrix((
        np.r_[1.0 - iou / (n_gt + 1), np.full(n_gt, 2.0)],
        (np.r_[gt, dummy], np.r_[pred, n_pred + dummy]),
    ), shape=(n_gt, n_pred + n_gt)).tocsr()
    rows, cols = min_weight_full_bipartite_matching(cost)
    real = cols < n_pred
    matched_gt, matched_pred = rows[real], cols[real]
    matched_iou = (1.0 - np.asarray(cost[matched_gt, matched_pred]).ravel()) * (n_gt + 1) if real.any() else np.array([])
    return matched_gt, matched_pred, matched_iou


def evaluate_objects(pred, valid, truth):
    gt_ids, _, gt_area = truth
    pred_ids, n_pred = ndimage.label(pred & valid, structure=CONNECTIVITY)
    pred_area = np.bincount(pred_ids.ravel(), minlength=n_pred + 1)
    overlap = (gt_ids > 0) & (pred_ids > 0)
    pairs, intersection = np.unique(
        gt_ids[overlap].astype(np.int64) * (n_pred + 1) + pred_ids[overlap],
        return_counts=True,
    )
    gt, pred = np.divmod(pairs, n_pred + 1)
    iou = intersection / (gt_area[gt] + pred_area[pred] - intersection)
    matches = {
        cutoff: match_objects(len(gt_area) - 1, n_pred, gt - 1, pred - 1, iou, cutoff)
        for cutoff in IOU_LEVELS
    }
    return pred_area, matches
