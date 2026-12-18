"""End-to-end offline smoke tests for all 5 experimental arms, metrics, and Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from tarka.arms.runners import ALL_ARMS, resolve_arm_names, run_evaluation
from tarka.benchmarks.loaders import load_benchmark_suite
from tarka.eval.cli import app
from tarka.eval.metrics import (
    compute_accuracy,
    compute_arm_metrics,
    compute_macro_f1,
    pair_cluster_key,
    paired_bootstrap_ci,
)
from tarka.extractors.llm_client import MockLLMClient


def test_five_arm_conflicts_pipeline_offline() -> None:
    items = load_benchmark_suite("conflicts", limit=25, allow_remote=False)
    assert len(items) == 25
    client = MockLLMClient()

    results = run_evaluation(items, client, arm_names=list(ALL_ARMS))
    assert set(results.keys()) == set(ALL_ARMS)

    metrics = {arm: compute_arm_metrics(arm, preds) for arm, preds in results.items()}
    # Arm 5 (canonical Tarka) achieves 100% deterministic accuracy on Mimamsa-ConflictBench
    assert metrics["arm5_tarka"].accuracy == 1.0
    assert metrics["arm5_tarka"].macro_f1 == 1.0
    assert metrics["arm5_tarka"].unsupported_assertion_rate == 0.0
    assert metrics["arm5_tarka"].contradiction_preservation_f1 == 1.0

    # Arm 5 strictly outperforms vanilla CoT, Generic-Graph, Western Canons, and Shuffled Placebo
    assert metrics["arm5_tarka"].accuracy > metrics["arm1_cot"].accuracy
    assert metrics["arm5_tarka"].accuracy > metrics["arm2_generic_graph"].accuracy
    assert metrics["arm5_tarka"].accuracy > metrics["arm3_western_canons"].accuracy
    assert metrics["arm5_tarka"].accuracy > metrics["arm4_placebo_shuffled"].accuracy

    # Verify per-decision conflict resolution telemetry covers all 4 Mimamsa mechanisms
    observed_mechs = {
        t.mechanism.value
        for pred in results["arm5_tarka"]
        for t in pred.resolution_telemetry
    }
    assert observed_mechs == {
        "GUNAPRADHANA_SPECIFICITY",
        "JAIMINI_TIER",
        "SYADVADA_DISJOINT_SCOPE",
        "EQUAL_TIER_TIE",
    }

    # Paired bootstrap 95% CI shows statistically positive delta over CoT and Western Canons
    ci_vs_cot = paired_bootstrap_ci(
        results["arm5_tarka"],
        results["arm1_cot"],
        metric_fn=compute_accuracy,
        metric_name="accuracy",
        n_resamples=300,
    )
    assert ci_vs_cot.point_delta > 0.0
    assert ci_vs_cot.ci_low > 0.0

    ci_vs_western = paired_bootstrap_ci(
        results["arm5_tarka"],
        results["arm3_western_canons"],
        metric_fn=compute_macro_f1,
        metric_name="macro_f1",
        n_resamples=300,
    )
    assert ci_vs_western.point_delta > 0.0


def test_five_arm_sat_and_vyapti_and_scifact_offline() -> None:
    client = MockLLMClient()
    for suite, lim in (("sat", 20), ("vyapti", 10), ("scifact", 6)):
        items = load_benchmark_suite(suite, limit=lim, allow_remote=False)
        assert len(items) == lim
        res = run_evaluation(items, client, arm_names=list(ALL_ARMS))
        m5 = compute_arm_metrics("arm5_tarka", res["arm5_tarka"])
        assert m5.accuracy == 1.0
        assert m5.unsupported_assertion_rate == 0.0


def test_resolve_arm_names_aliases() -> None:
    assert resolve_arm_names("all") == list(ALL_ARMS)
    assert resolve_arm_names("cot,western,iks") == [
        "arm1_cot",
        "arm3_western_canons",
        "arm5_tarka",
    ]


def test_cli_test_symbolic_and_run_eval(tmp_path: Path) -> None:
    runner = CliRunner()

    sym_res = runner.invoke(app, ["test-symbolic"])
    assert sym_res.exit_code == 0, sym_res.output
    assert "PASS" in sym_res.output

    out_json = tmp_path / "eval_report.json"
    eval_res = runner.invoke(
        app,
        [
            "run-eval",
            "--suite",
            "conflicts",
            "--arms",
            "all",
            "--limit",
            "10",
            "--mock-llm",
            "--output",
            str(out_json),
        ],
    )
    assert eval_res.exit_code == 0, eval_res.output
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["suite"] == "conflicts"
    assert data["n_items"] == 10
    assert data["metrics"]["arm5_tarka"]["accuracy"] == 1.0


def test_cluster_pair_aware_bootstrap_and_abs_probe_gap() -> None:
    assert pair_cluster_key("SAV-01") == "SAV-01"
    assert pair_cluster_key("SAV-01-C") == "SAV-01"
    assert pair_cluster_key("vyapti:SAV-01-C") == "vyapti:SAV-01"
    assert pair_cluster_key("panini_003_valid") == "panini_003"
    assert pair_cluster_key("panini_003_probe") == "panini_003"

    items = load_benchmark_suite("panini", limit=10, allow_remote=False)
    res = run_evaluation(items, MockLLMClient(), arm_names=["arm1_cot", "arm5_tarka"])
    m5 = compute_arm_metrics("arm5_tarka", res["arm5_tarka"])
    assert m5.probe_accuracy == 1.0
    assert m5.control_accuracy == 1.0
    assert m5.abs_probe_gap == 0.0

    ci = paired_bootstrap_ci(
        res["arm5_tarka"],
        res["arm1_cot"],
        metric_fn=compute_accuracy,
        metric_name="accuracy",
        n_resamples=200,
        cluster_aware=True,
    )
    assert ci.cluster_aware is True
    assert ci.n_clusters == 5  # 10 items = 5 matched (valid, probe) pairs
