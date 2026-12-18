"""Deterministic recomputation of all paper metrics and 1,000-resample cluster bootstrap CIs.

Normalizes legacy `arm5_epistemic_iks` keys to `arm5_tarka` across the five untouched
v0.2.0 held-out JSON artifacts (`n=150` items, 710 live calls) without altering raw files,
and writes:
  - `results/paper_metrics_v3.json`
  - `results/bootstrap_1000_v3.json`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tarka.arms.runners import ArmPrediction
from tarka.eval.metrics import (
    compute_accuracy,
    compute_arm_metrics,
    compute_macro_f1,
    paired_bootstrap_ci,
)

SUITE_FILES: dict[str, Path] = {
    "vyapti": Path("results/heldout_vyapti_40.json"),
    "sat": Path("results/heldout_sat_30.json"),
    "conflicts": Path("results/heldout_conflicts_30_v3.json"),
    "scifact": Path("results/heldout_scifact_30.json"),
    "panini": Path("results/heldout_panini_20.json"),
}

FIVE_ARM_ORDER: tuple[str, ...] = (
    "arm1_cot",
    "arm2_generic_graph",
    "arm3_western_canons",
    "arm4_placebo_shuffled",
    "arm5_tarka",
)

THREE_ARM_ORDER: tuple[str, ...] = (
    "arm1_cot",
    "arm2_generic_graph",
    "arm5_tarka",
)


def _normalize_arm(name: str) -> str:
    return "arm5_tarka" if name == "arm5_epistemic_iks" else name


def _load_suite_predictions(path: Path) -> dict[str, list[ArmPrediction]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[ArmPrediction]] = {}
    for arm_key, rows in raw["predictions"].items():
        norm_arm = _normalize_arm(arm_key)
        out[norm_arm] = [
            ArmPrediction.model_validate(r).model_copy(update={"arm": norm_arm})
            for r in rows
        ]
    return out


def _compute_ci_block(
    preds_by_arm: dict[str, list[ArmPrediction]],
    baselines: list[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    ref = preds_by_arm["arm5_tarka"]
    rows: list[dict[str, Any]] = []
    for base in baselines:
        if base not in preds_by_arm:
            continue
        other = preds_by_arm[base]
        for metric_name, metric_fn in (("accuracy", compute_accuracy), ("macro_f1", compute_macro_f1)):
            c_res = paired_bootstrap_ci(
                ref,
                other,
                metric_fn=metric_fn,
                metric_name=metric_name,
                n_resamples=n_resamples,
                seed=seed,
                cluster_aware=True,
            )
            i_res = paired_bootstrap_ci(
                ref,
                other,
                metric_fn=metric_fn,
                metric_name=metric_name,
                n_resamples=n_resamples,
                seed=seed,
                cluster_aware=False,
            )
            rows.append(
                {
                    "comparison": f"arm5_tarka - {base}",
                    "metric": metric_name,
                    "point_delta": round(c_res.point_delta, 4),
                    "cluster_ci_95": [round(c_res.ci_low, 4), round(c_res.ci_high, 4)],
                    "n_clusters": c_res.n_clusters,
                    "item_ci_95": [round(i_res.ci_low, 4), round(i_res.ci_high, 4)],
                    "n_resamples": n_resamples,
                    "seed": seed,
                }
            )
    return rows


def main() -> None:
    per_suite_preds: dict[str, dict[str, list[ArmPrediction]]] = {
        suite: _load_suite_predictions(path) for suite, path in SUITE_FILES.items()
    }

    # Build pooled 4-suite (5 arms, n=130) and pooled 5-suite (3 arms, n=150)
    pooled_130: dict[str, list[ArmPrediction]] = {a: [] for a in FIVE_ARM_ORDER}
    for suite in ("vyapti", "sat", "conflicts", "scifact"):
        for arm in FIVE_ARM_ORDER:
            for p in per_suite_preds[suite][arm]:
                pooled_130[arm].append(p.model_copy(update={"item_id": f"{suite}:{p.item_id}"}))

    pooled_150: dict[str, list[ArmPrediction]] = {a: [] for a in THREE_ARM_ORDER}
    for suite in ("vyapti", "sat", "conflicts", "scifact", "panini"):
        for arm in THREE_ARM_ORDER:
            for p in per_suite_preds[suite][arm]:
                pooled_150[arm].append(p.model_copy(update={"item_id": f"{suite}:{p.item_id}"}))

    metrics_payload: dict[str, Any] = {
        "protocol": {
            "source_pilot_version": "v0.2.0 (vyapti/sat/scifact/panini) + v0.3.1 hardened (conflicts v3)",
            "model": "gemini-3.5-flash-lite",
            "total_heldout_items": 150,
            "total_live_calls": 710,
            "normalized_arm5_name": "arm5_tarka",
            "source_files": {k: str(v) for k, v in SUITE_FILES.items()},
        },
        "per_suite": {},
        "pooled_5arm_130": {},
        "pooled_3arm_150": {},
    }

    for suite, preds_by_arm in per_suite_preds.items():
        arm_order = THREE_ARM_ORDER if suite == "panini" else FIVE_ARM_ORDER
        metrics_payload["per_suite"][suite] = {
            arm: compute_arm_metrics(arm, preds_by_arm[arm]).model_dump()
            for arm in arm_order
            if arm in preds_by_arm
        }

    metrics_payload["pooled_5arm_130"] = {
        arm: compute_arm_metrics(arm, pooled_130[arm]).model_dump() for arm in FIVE_ARM_ORDER
    }
    metrics_payload["pooled_3arm_150"] = {
        arm: compute_arm_metrics(arm, pooled_150[arm]).model_dump() for arm in THREE_ARM_ORDER
    }

    bootstrap_payload: dict[str, Any] = {
        "protocol": {
            "n_resamples": 1000,
            "seed": 42,
            "confidence_level": 0.95,
            "cluster_grouping": "Base pair ID via pair_cluster_key (-C, _valid, _probe, _control)",
            "normalized_arm5_name": "arm5_tarka",
        },
        "per_suite": {},
        "pooled_5arm_130": _compute_ci_block(
            pooled_130,
            ["arm1_cot", "arm2_generic_graph", "arm3_western_canons", "arm4_placebo_shuffled"],
        ),
        "pooled_3arm_150": _compute_ci_block(
            pooled_150,
            ["arm1_cot", "arm2_generic_graph"],
        ),
    }

    for suite, preds_by_arm in per_suite_preds.items():
        baselines = (
            ["arm1_cot", "arm2_generic_graph"]
            if suite == "panini"
            else ["arm1_cot", "arm2_generic_graph", "arm3_western_canons", "arm4_placebo_shuffled"]
        )
        bootstrap_payload["per_suite"][suite] = _compute_ci_block(preds_by_arm, baselines)

    out_metrics = Path("results/paper_metrics_v3.json")
    out_boot = Path("results/bootstrap_1000_v3.json")
    out_metrics.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    out_boot.write_text(json.dumps(bootstrap_payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {out_metrics} and {out_boot} successfully.")
    for scope, rows in (
        ("pooled_5arm_130", bootstrap_payload["pooled_5arm_130"]),
        ("pooled_3arm_150", bootstrap_payload["pooled_3arm_150"]),
    ):
        print(f"\n=== {scope} (1000 resamples, seed=42) ===")
        for row in rows:
            print(
                f"  {row['comparison']:36s} {row['metric']:8s} "
                f"delta={row['point_delta']:+.4f} "
                f"cluster_CI(k={row['n_clusters']})={row['cluster_ci_95']} "
                f"item_CI={row['item_ci_95']}"
            )


if __name__ == "__main__":
    main()
