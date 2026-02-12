"""Classification metrics (accuracy, precision, recall, F1, MCC, AUC)."""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix
)


def calculate_classification_metrics(y_true, y_pred, y_prob=None):
    """Compute accuracy, precision, recall, F1, MCC; AUC if y_prob given."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'matthews_corrcoef': matthews_corrcoef(y_true, y_pred)
    }
    if y_prob is not None:
        try:
            if y_prob.ndim == 1:
                metrics['auc'] = roc_auc_score(y_true, y_prob)
            else:
                metrics['auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
        except ValueError:
            metrics['auc'] = None
    else:
        metrics['auc'] = None
    return metrics


def get_confusion_matrix(y_true, y_pred):
    """Confusion matrix for y_true vs y_pred."""
    return confusion_matrix(y_true, y_pred)
