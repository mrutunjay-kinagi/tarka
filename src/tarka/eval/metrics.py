"""Evaluation metrics and cluster/pair-aware paired bootstrap 95% CIs for Tarka.

Computes:
  - Accuracy & Macro-F1 across 4-state evidence-disposition verdicts
  - Probe accuracy, Control accuracy, signed Probe-vs-Control Gap, and |ProbeGap|
  - Unverified Span Rate (assertive verdicts lacking a verified verbatim source span)
  - Contradiction Preservation F1 (CONDITIONAL_CONFLICT F1)
  - Calibration: Expected Calibration Error (ECE) & Binary Confidence Brier Score
  - Selective prediction: Precision & Coverage at >= 0.95 confidence
  - Cost overhead: Mean tokens & mean latency (ms)
  - Cluster/pair-aware paired bootstrap 95% CIs (grouping matched probe/control or
    valid/leak pairs by base pair ID before resampling)
"""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.metrics import f1_score

from tarka.arms.runners import ArmPrediction
from tarka.schemas.epistemic import VerdictState

VERDICT_LABELS: list[str] = [v.value for v in VerdictState]


class ArmMetrics(BaseModel):
    """Aggregate evaluation metrics for a single experimental arm."""

    model_config = ConfigDict(extra="forbid")

    arm: str
    n_items: int
    accuracy: float
    macro_f1: float
    probe_accuracy: float | None
    control_accuracy: float | None
    probe_control_confusion_gap: float | None
    abs_probe_gap: float | None = None
    unsupported_assertion_rate: float  # Display label: Unverified Span Rate
    contradiction_preservation_f1: float | None
    ece: float
    brier_score: float  # Display label: Binary Conf Brier
    precision_at_95_conf: float | None
    coverage_at_95_conf: float
    mean_tokens: float
    mean_latency_ms: float


class PairedBootstrapResult(BaseModel):
    """Paired (cluster/pair-aware) bootstrap 95% CI for metric(arm_a) - metric(arm_b)."""

    model_config = ConfigDict(extra="forbid")

    arm_a: str
    arm_b: str
    metric_name: str
    point_delta: float
    ci_low: float
    ci_high: float
    n_resamples: int
    n_clusters: int | None = None
    cluster_aware: bool = True


_PAIR_SUFFIX_RE = re.compile(r"(?:-C|_valid|_probe|_control)$")


def pair_cluster_key(item_id: str) -> str:
    """Map matched probe/control or valid/leak item IDs to a shared base pair key.

    Examples:
      - 'SAV-01' and 'SAV-01-C' -> 'SAV-01'
      - 'vyapti:SAV-01-C' -> 'vyapti:SAV-01'
      - 'panini_001_valid' and 'panini_001_probe' -> 'panini_001'
    """
    return _PAIR_SUFFIX_RE.sub("", item_id)


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across `n_bins` equal-width confidence bins."""
    if len(confidences) == 0:
        return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(confidences))
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(correctness[mask]))
        bin_conf = float(np.mean(confidences[mask]))
        ece += (count / total) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_brier_score(confidences: np.ndarray, correctness: np.ndarray) -> float:
    """Compute Brier score = mean((confidence - is_correct)^2)."""
    if len(confidences) == 0:
        return 0.0
    return float(np.mean((confidences - correctness) ** 2))


def compute_macro_f1(preds: list[ArmPrediction]) -> float:
    """Compute Macro-F1 across present verdict classes."""
    if not preds:
        return 0.0
    y_true = [p.expected_verdict.value for p in preds]
    y_pred = [p.predicted_verdict.value for p in preds]
    present = sorted(set(y_true) | set(y_pred))
    return float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0))


def compute_accuracy(preds: list[ArmPrediction]) -> float:
    if not preds:
        return 0.0
    return float(sum(1 for p in preds if p.is_correct) / len(preds))


def compute_contradiction_preservation_f1(preds: list[ArmPrediction]) -> float | None:
    """Compute binary F1 for preserving CONDITIONAL_CONFLICT without false consensus."""
    target = VerdictState.CONDITIONAL_CONFLICT
    y_true = [1 if p.expected_verdict == target else 0 for p in preds]
    y_pred = [1 if p.predicted_verdict == target else 0 for p in preds]
    if sum(y_true) == 0 and sum(y_pred) == 0:
        return None
    return float(f1_score(y_true, y_pred, average="binary", zero_division=0))


def compute_arm_metrics(arm: str, preds: list[ArmPrediction]) -> ArmMetrics:
    """Compute the full suite of metrics for one experimental arm."""
    n = len(preds)
    if n == 0:
        return ArmMetrics(
            arm=arm,
            n_items=0,
            accuracy=0.0,
            macro_f1=0.0,
            probe_accuracy=None,
            control_accuracy=None,
            probe_control_confusion_gap=None,
            abs_probe_gap=None,
            unsupported_assertion_rate=0.0,
            contradiction_preservation_f1=None,
            ece=0.0,
            brier_score=0.0,
            precision_at_95_conf=None,
            coverage_at_95_conf=0.0,
            mean_tokens=0.0,
            mean_latency_ms=0.0,
        )

    accuracy = compute_accuracy(preds)
    macro_f1 = compute_macro_f1(preds)

    probes = [p for p in preds if p.is_probe is True]
    controls = [p for p in preds if p.is_probe is False]
    probe_acc = compute_accuracy(probes) if probes else None
    ctrl_acc = compute_accuracy(controls) if controls else None
    confusion_gap = (
        (ctrl_acc - probe_acc) if (ctrl_acc is not None and probe_acc is not None) else None
    )
    abs_gap = abs(confusion_gap) if confusion_gap is not None else None

    unsupported_rate = float(sum(1 for p in preds if p.unsupported_assertion) / n)
    contradiction_f1 = compute_contradiction_preservation_f1(preds)

    confidences = np.array([p.confidence for p in preds], dtype=float)
    correctness = np.array([1.0 if p.is_correct else 0.0 for p in preds], dtype=float)
    ece = compute_ece(confidences, correctness)
    brier = compute_brier_score(confidences, correctness)

    high_conf = [p for p in preds if p.confidence >= 0.95]
    coverage_95 = float(len(high_conf) / n)
    precision_95 = compute_accuracy(high_conf) if high_conf else None

    mean_tokens = float(np.mean([p.total_tokens for p in preds]))
    mean_latency = float(np.mean([p.latency_ms for p in preds]))

    return ArmMetrics(
        arm=arm,
        n_items=n,
        accuracy=accuracy,
        macro_f1=macro_f1,
        probe_accuracy=probe_acc,
        control_accuracy=ctrl_acc,
        probe_control_confusion_gap=confusion_gap,
        abs_probe_gap=abs_gap,
        unsupported_assertion_rate=unsupported_rate,
        contradiction_preservation_f1=contradiction_f1,
        ece=ece,
        brier_score=brier,
        precision_at_95_conf=precision_95,
        coverage_at_95_conf=coverage_95,
        mean_tokens=mean_tokens,
        mean_latency_ms=mean_latency,
    )


def paired_bootstrap_ci(
    arm_a_preds: list[ArmPrediction],
    arm_b_preds: list[ArmPrediction],
    *,
    metric_fn: Callable[[list[ArmPrediction]], float] = compute_macro_f1,
    metric_name: str = "macro_f1",
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
    cluster_aware: bool = True,
) -> PairedBootstrapResult:
    """Compute paired bootstrap 95% CI for `metric(arm_a) - metric(arm_b)`.

    When `cluster_aware=True` (default), matched probe/control and valid/leak pairs
    sharing a base pair ID (`pair_cluster_key`) are resampled together as intact clusters
    so intra-pair dependence is respected.
    """
    by_id_a = {p.item_id: p for p in arm_a_preds}
    by_id_b = {p.item_id: p for p in arm_b_preds}
    common_ids = sorted(set(by_id_a.keys()) & set(by_id_b.keys()))
    if not common_ids:
        raise ValueError("Cannot compute paired bootstrap CI without overlapping item_ids")

    aligned_a = [by_id_a[cid] for cid in common_ids]
    aligned_b = [by_id_b[cid] for cid in common_ids]
    point_delta = metric_fn(aligned_a) - metric_fn(aligned_b)

    clusters: list[list[int]] = []
    if cluster_aware:
        cluster_map: dict[str, list[int]] = {}
        for idx, cid in enumerate(common_ids):
            cluster_map.setdefault(pair_cluster_key(cid), []).append(idx)
        clusters = [cluster_map[k] for k in sorted(cluster_map.keys())]
    else:
        clusters = [[idx] for idx in range(len(common_ids))]

    rng = np.random.default_rng(seed)
    n_clusters = len(clusters)
    deltas = np.empty(n_resamples, dtype=float)
    for r in range(n_resamples):
        chosen_clusters = rng.integers(0, n_clusters, size=n_clusters)
        sample_a: list[ArmPrediction] = []
        sample_b: list[ArmPrediction] = []
        for c_idx in chosen_clusters:
            for item_idx in clusters[int(c_idx)]:
                sample_a.append(aligned_a[item_idx])
                sample_b.append(aligned_b[item_idx])
        deltas[r] = metric_fn(sample_a) - metric_fn(sample_b)

    alpha = 1.0 - confidence_level
    ci_low = float(np.quantile(deltas, alpha / 2.0))
    ci_high = float(np.quantile(deltas, 1.0 - alpha / 2.0))

    arm_a_name = aligned_a[0].arm
    arm_b_name = aligned_b[0].arm
    return PairedBootstrapResult(
        arm_a=arm_a_name,
        arm_b=arm_b_name,
        metric_name=metric_name,
        point_delta=float(point_delta),
        ci_low=ci_low,
        ci_high=ci_high,
        n_resamples=n_resamples,
        n_clusters=n_clusters,
        cluster_aware=cluster_aware,
    )
