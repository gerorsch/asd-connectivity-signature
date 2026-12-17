"""Shared binary classification metrics (acc, recall, precision, f1, AUC)."""
import numpy as np


def binary_metrics(y_true, y_prob, threshold: float = 0.5):
    """Return (acc, recall, precision, f1, auc). AUC via trapezoidal ROC; NaN if single class."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    acc = (tp + tn) / max(len(y_true), 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    pos, neg = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        auc = float("nan")
    else:
        order = np.argsort(-y_prob)
        y = y_true[order]
        tpr = np.concatenate(([0.0], np.cumsum(y == 1) / pos))
        fpr = np.concatenate(([0.0], np.cumsum(y == 0) / neg))
        try:
            auc = float(np.trapezoid(tpr, fpr))
        except AttributeError:
            auc = float(np.trapz(tpr, fpr))
    return acc, rec, prec, f1, auc
