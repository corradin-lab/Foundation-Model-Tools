"""Classification metrics and optional matched baselines."""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

from .prepare import canonical

FINE = "dnabert2_finetuned"
BASE = "dnabert2_base"
KMER = "kmer4"


def fourmers(s):
    return (canonical(s[j : j + 4]) for j in range(len(s) - 3))


def baselines(model, train, test, seed):
    def lr():
        return LogisticRegression(solver="liblinear", C=1, max_iter=2000, random_state=seed)

    kmer = make_pipeline(CountVectorizer(analyzer=fourmers), Normalizer(norm="l1"), lr())
    kmer.fit(train.seqs, train.y)
    probe = make_pipeline(StandardScaler(), lr())
    probe.fit(model.infer(train.tokens, embeddings=True), train.y)
    return {
        KMER: kmer.predict_proba(test.seqs)[:, 1],
        BASE: probe.predict_proba(model.infer(test.tokens, embeddings=True))[:, 1],
    }


def metrics(labels, p):
    y = np.asarray(labels, dtype=bool)
    calls = p > 0.5
    tp, fp = int(sum(y & calls)), int(sum(~y & calls))
    tn, fn = int(sum(~y & ~calls)), int(sum(y & ~calls))
    sensitivity, specificity = tp / (tp + fn), tn / (tn + fp)
    return {
        "n": len(y),
        "n_group_a": int(y.sum()),
        "auroc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "accuracy": (tp + tn) / len(y),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "positive_call_fraction": float(calls.mean()),
        "mean_p_a": float(p.mean()),
        "sd_p_a": float(p.std()),
        "one_class_calls": int(calls.min() == calls.max()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def repository_metrics(labels, p, elapsed):
    """Match the macro metrics consumed by the two existing top-level scripts."""
    y = np.asarray(labels, dtype=int)
    calls = (np.asarray(p) > 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, calls, average="macro", zero_division=0
    )
    return {
        "eval_accuracy": float(accuracy_score(y, calls)),
        "eval_f1": float(f1),
        "eval_precision": float(precision),
        "eval_recall": float(recall),
        "eval_matthews_correlation": float(matthews_corrcoef(y, calls)),
        "eval_loss": float(log_loss(y, p)),
        "eval_runtime": elapsed,
        "eval_auroc": float(roc_auc_score(y, p)),
        "eval_average_precision": float(average_precision_score(y, p)),
    }
