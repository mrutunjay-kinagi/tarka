"""Typer CLI for Tarka offline symbolic verification and 5-arm evaluations."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from tarka.arms.runners import resolve_arm_names, run_evaluation
from tarka.benchmarks.loaders import load_benchmark_suite
from tarka.eval.metrics import (
    ArmMetrics,
    PairedBootstrapResult,
    compute_accuracy,
    compute_arm_metrics,
    compute_macro_f1,
    paired_bootstrap_ci,
)
from tarka.extractors.llm_client import (
    GeminiLLMClient,
    LLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
)
from tarka.extractors.pratyaksha_check import verify_premises_pratyaksha
from tarka.schemas.epistemic import (
    HetvabhasaFlag,
    JaiminiTier,
    PramanaType,
    Premise,
    SyadvadaScope,
    UniversalWarrant,
    VerdictState,
)
from tarka.solvers.abstention import decide_verdict
from tarka.solvers.mimamsa import (
    CANONICAL_JAIMINI_ORDER,
    resolve_mimamsa_conflicts,
)
from tarka.solvers.nyaya_z3 import verify_nyaya_z3

app = typer.Typer(
    name="tarka",
    help="Zero-training neuro-symbolic verification & conflict-resolution framework (Navya-Nyaya, Mimamsa, Syadvada).",
    no_args_is_help=True,
)
console = Console(width=128)


def _fmt_opt(val: float | None, fmt: str = ".3f") -> str:
    return "-" if val is None else format(val, fmt)


@app.command("test-symbolic")
def test_symbolic() -> None:
    """Run the offline deterministic symbolic verification suite (no API key required)."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Pratyaksha verbatim span check
    p_bad = Premise(
        id="p_bad",
        predicate="smoke",
        polarity=True,
        pramana=PramanaType.PRATYAKSHA_DIRECT,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="logic"),
        verbatim_quote="fabricated non-existent quote",
        source_id="doc1",
    )
    rep = verify_premises_pratyaksha([p_bad], {"doc1": "Clear sky, zero smoke observed."})
    checks.append(
        (
            "Pratyaksha Span Check",
            (not rep.all_verified) and (HetvabhasaFlag.SADHYASAMA_UNPROVED in rep.flags),
            "Rejected ungrounded quote -> SADHYASAMA_UNPROVED",
        )
    )

    # 2. All 5 Hetvabhasa flags in Z3
    p_ok = Premise(
        id="p1",
        predicate="smoke",
        polarity=True,
        pramana=PramanaType.PRATYAKSHA_DIRECT,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="logic"),
        verbatim_quote="smoke",
        source_id="doc1",
        pratyaksha_verified=True,
    )
    res_valid = verify_nyaya_z3(
        [p_ok],
        [UniversalWarrant(id="w1", antecedents=["smoke"], consequent="fire", consequent_polarity=True)],
        ("fire", True),
    )
    checks.append(
        (
            "Nyaya Z3 Valid + Tarka",
            res_valid.entails_target and res_valid.tarka_counterfactual_refuted and not res_valid.hetvabhasa_flags,
            "Entails target & Not(target) UNSAT",
        )
    )

    res_viruddha = verify_nyaya_z3(
        [p_ok],
        [UniversalWarrant(id="w1", antecedents=["smoke"], consequent="fire", consequent_polarity=False)],
        ("fire", True),
    )
    checks.append(
        (
            "Hetvabhasa: VIRUDDHA",
            HetvabhasaFlag.VIRUDDHA_CONTRADICTORY in res_viruddha.hetvabhasa_flags
            and decide_verdict(nyaya_result=res_viruddha).verdict == VerdictState.REFUTED,
            "Entails Not(target) -> REFUTED",
        )
    )

    res_circ = verify_nyaya_z3(
        [],
        [UniversalWarrant(id="w_c", antecedents=["fire"], consequent="fire", consequent_polarity=True)],
        ("fire", True),
    )
    checks.append(
        (
            "Hetvabhasa: PRAKARANASAMA",
            HetvabhasaFlag.PRAKARANASAMA_CIRCULAR in res_circ.hetvabhasa_flags,
            "Cycle detected -> INSUFFICIENT_ABSTAIN",
        )
    )

    res_erratic = verify_nyaya_z3(
        [p_ok],
        [UniversalWarrant(id="w_e", antecedents=["fire"], consequent="smoke", consequent_polarity=True)],
        ("fire", True),
    )
    checks.append(
        (
            "Hetvabhasa: SAVYABHICHARA",
            HetvabhasaFlag.SAVYABHICHARA_ERRATIC in res_erratic.hetvabhasa_flags,
            "Affirming consequent SAT -> INSUFFICIENT_ABSTAIN",
        )
    )

    p_old = p_ok.model_copy(
        update={
            "scope": SyadvadaScope(domain="logic", temporal_epoch=2020, effective_until=2020)
        }
    )
    res_time = verify_nyaya_z3(
        [p_old],
        [UniversalWarrant(id="w_t", antecedents=["smoke"], consequent="fire", consequent_polarity=True)],
        ("fire", True),
        query_scope=SyadvadaScope(domain="logic", temporal_epoch=2026),
    )
    checks.append(
        (
            "Hetvabhasa: KALAATITA",
            HetvabhasaFlag.KALAATITA_MISTIMED in res_time.hetvabhasa_flags,
            "Expired epoch 2020 < 2026 -> INSUFFICIENT_ABSTAIN",
        )
    )

    # 3. Mimamsa Jaimini 6-tier + reversed placebo check
    r_hdr = Premise(
        id="hdr",
        predicate="allow",
        polarity=True,
        pramana=PramanaType.SHABDA_AXIOM,
        jaimini_tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        scope=SyadvadaScope(domain="policy"),
        source_id="hdr",
        pratyaksha_verified=True,
    )
    r_body = Premise(
        id="body",
        predicate="allow",
        polarity=False,
        pramana=PramanaType.SHABDA_AXIOM,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="policy"),
        source_id="body",
        pratyaksha_verified=True,
    )
    m_canon = resolve_mimamsa_conflicts([r_hdr, r_body])
    m_rev = resolve_mimamsa_conflicts([r_hdr, r_body], custom_tier_order=list(reversed(CANONICAL_JAIMINI_ORDER)))
    checks.append(
        (
            "Mimamsa Jaimini 6-Tier",
            [p.id for p in m_canon.resolved_premises] == ["body"]
            and [p.id for p in m_rev.resolved_premises] == ["hdr"],
            "SHRUTI overrides SAMAKHYA; reversed order flips",
        )
    )

    # 4. Full offline sweep across 50 SAT + 50 Mimamsa-ConflictBench items
    for suite in ("sat", "conflicts"):
        items = load_benchmark_suite(suite, allow_remote=False)
        passed = 0
        for item in items:
            assert item.gold_extraction is not None
            ext = item.gold_extraction
            pr = verify_premises_pratyaksha(ext.premises, item.sources)
            mr = resolve_mimamsa_conflicts(pr.verified_premises, query_scope=ext.query_scope)
            nr = verify_nyaya_z3(
                mr.resolved_premises,
                ext.warrants,
                (ext.target_predicate, ext.target_polarity),
                query_scope=ext.query_scope,
                counterexample_observations=ext.counterexample_observations,
            )
            dec = decide_verdict(
                nyaya_result=nr,
                mimamsa_result=mr,
                target_predicate=ext.target_predicate,
                model_confidence=ext.model_confidence,
            )
            if pr.all_verified and dec.verdict == item.expected_verdict:
                passed += 1
        checks.append(
            (
                f"Benchmark Sweep ({suite})",
                passed == len(items),
                f"{passed}/{len(items)} deterministic matches",
            )
        )

    table = Table(title="Tarka Deterministic Symbolic Verification Suite")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Detail")
    all_ok = True
    for name, ok, detail in checks:
        all_ok = all_ok and ok
        table.add_row(name, "[green]PASS[/green]" if ok else "[red]FAIL[/red]", detail)
    console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@app.command("run-eval")
def run_eval(
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="Benchmark suite: vyapti | sat | scifact | conflicts | panini",
        ),
    ] = "conflicts",
    arms: Annotated[
        str,
        typer.Option(
            "--arms",
            help="Comma-separated arms (arm1_cot,...,arm5_tarka) or 'all'",
        ),
    ] = "all",
    limit: Annotated[
        int,
        typer.Option("--limit", min=1, help="Max items to evaluate"),
    ] = 20,
    offset: Annotated[
        int,
        typer.Option(
            "--offset",
            min=0,
            help="Number of leading items to skip (e.g. --offset 10 for held-out test split).",
        ),
    ] = 0,
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            min=1,
            max=16,
            help="Parallel worker threads per arm for faster live evaluation.",
        ),
    ] = 1,
    mock_llm: Annotated[
        bool,
        typer.Option(
            "--mock-llm/--live-llm",
            help="Use offline MockLLMClient (--mock-llm) or live API (--live-llm).",
        ),
    ] = True,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Model name for live evaluation (Gemini or OpenAI-compatible).",
        ),
    ] = "gemini-3.5-flash-lite",
    openai_base_url: Annotated[
        str | None,
        typer.Option(
            "--openai-base-url",
            help="Optional OpenAI-compatible/Ollama base URL (e.g., http://localhost:11434/v1).",
        ),
    ] = None,
    confidence_threshold: Annotated[
        float,
        typer.Option(
            "--confidence-threshold",
            min=0.0,
            max=1.0,
            help="Optional calibrated abstention confidence threshold (e.g. 0.95).",
        ),
    ] = 0.0,
    bootstrap_resamples: Annotated[
        int,
        typer.Option(
            "--bootstrap-resamples",
            min=50,
            help="Number of paired bootstrap resamples for 95% CIs.",
        ),
    ] = 500,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Optional JSON path to save full metrics, bootstrap CIs, and predictions.",
        ),
    ] = None,
) -> None:
    """Run controlled multi-arm evaluation on a benchmark suite."""
    arm_names = resolve_arm_names(arms)
    full_items = load_benchmark_suite(suite, limit=offset + limit, allow_remote=not mock_llm)
    items = full_items[offset : offset + limit]
    if not items:
        console.print(
            f"[red]No items found for suite={suite} with offset={offset} and limit={limit} "
            f"(available={len(full_items)})[/red]"
        )
        raise typer.Exit(code=1)

    client: LLMClient
    if mock_llm:
        client = MockLLMClient()
    elif openai_base_url:
        client = OpenAICompatibleLLMClient(model_name=model, base_url=openai_base_url)
    else:
        client = GeminiLLMClient(model_name=model)

    console.print(
        f"[bold]Running Tarka Evaluation[/bold] | suite=[cyan]{suite}[/cyan] "
        f"| offset={offset} | n={len(items)} | arms={','.join(arm_names)} "
        f"| backend=[magenta]{client.model_name}[/magenta]"
    )

    predictions_by_arm = run_evaluation(
        items,
        client,
        arm_names=arm_names,
        confidence_threshold=confidence_threshold,
        max_workers=workers,
    )
    metrics_by_arm: dict[str, ArmMetrics] = {
        arm_name: compute_arm_metrics(arm_name, preds)
        for arm_name, preds in predictions_by_arm.items()
    }

    table = Table(title=f"Tarka 5-Arm Results ({suite}, n={len(items)})")
    table.add_column("Arm", style="cyan", no_wrap=True)
    table.add_column("Acc", justify="right", no_wrap=True)
    table.add_column("Macro-F1", justify="right", no_wrap=True)
    table.add_column("ProbeAcc", justify="right", no_wrap=True)
    table.add_column("CtrlAcc", justify="right", no_wrap=True)
    table.add_column("|Gap|", justify="right", no_wrap=True)
    table.add_column("UnverifSpan", justify="right", no_wrap=True)
    table.add_column("ConfF1", justify="right", no_wrap=True)
    table.add_column("ECE", justify="right", no_wrap=True)
    table.add_column("BinBrier", justify="right", no_wrap=True)
    table.add_column("P@0.95", justify="right", no_wrap=True)
    table.add_column("Tok", justify="right", no_wrap=True)

    for arm_name in arm_names:
        m = metrics_by_arm[arm_name]
        table.add_row(
            arm_name,
            f"{m.accuracy:.3f}",
            f"{m.macro_f1:.3f}",
            _fmt_opt(m.probe_accuracy),
            _fmt_opt(m.control_accuracy),
            _fmt_opt(m.abs_probe_gap),
            f"{m.unsupported_assertion_rate:.3f}",
            _fmt_opt(m.contradiction_preservation_f1),
            f"{m.ece:.3f}",
            f"{m.brier_score:.3f}",
            _fmt_opt(m.precision_at_95_conf),
            f"{m.mean_tokens:.1f}",
        )
    console.print(table)

    # Conflict-resolution telemetry breakdown for symbolic arms
    telemetry_rows: list[tuple[str, Counter[str], int]] = []
    for arm_name in arm_names:
        preds = predictions_by_arm[arm_name]
        mech_counts: Counter[str] = Counter()
        pratyaksha_fails = 0
        for p in preds:
            pratyaksha_fails += len(p.pratyaksha_failed_ids)
            for t in p.resolution_telemetry:
                mech_counts[t.mechanism.value] += 1
        if mech_counts or pratyaksha_fails:
            telemetry_rows.append((arm_name, mech_counts, pratyaksha_fails))

    if telemetry_rows:
        tel_table = Table(title="Conflict Resolution & Grounding Telemetry")
        tel_table.add_column("Arm", style="cyan", no_wrap=True)
        tel_table.add_column("GUNAPRADHANA", justify="right")
        tel_table.add_column("JAIMINI_TIER", justify="right")
        tel_table.add_column("SYADVADA_DISJOINT", justify="right")
        tel_table.add_column("EQUAL_TIER_TIE", justify="right")
        tel_table.add_column("WESTERN_OTHER", justify="right")
        tel_table.add_column("PratyakshaFail", justify="right")
        for arm_name, counts, p_fails in telemetry_rows:
            west_other = (
                counts["LEX_SPECIALIS"] + counts["LEX_POSTERIOR"] + counts["WESTERN_CANON_TIE"]
            )
            tel_table.add_row(
                arm_name,
                str(counts["GUNAPRADHANA_SPECIFICITY"]),
                str(counts["JAIMINI_TIER"]),
                str(counts["SYADVADA_DISJOINT_SCOPE"]),
                str(counts["EQUAL_TIER_TIE"]),
                str(west_other),
                str(p_fails),
            )
        console.print(tel_table)

    # Paired bootstrap 95% CIs vs arm5_tarka when present alongside other arms
    bootstrap_results: list[PairedBootstrapResult] = []
    if "arm5_tarka" in predictions_by_arm and len(arm_names) > 1:
        ref_preds = predictions_by_arm["arm5_tarka"]
        ci_table = Table(title="Paired Bootstrap 95% CIs (arm5_tarka minus baseline)")
        ci_table.add_column("Comparison", style="cyan")
        ci_table.add_column("Metric")
        ci_table.add_column("Delta", justify="right")
        ci_table.add_column("95% CI", justify="right")
        for other in arm_names:
            if other == "arm5_tarka":
                continue
            for m_name, m_fn in (("accuracy", compute_accuracy), ("macro_f1", compute_macro_f1)):
                res = paired_bootstrap_ci(
                    ref_preds,
                    predictions_by_arm[other],
                    metric_fn=m_fn,
                    metric_name=m_name,
                    n_resamples=bootstrap_resamples,
                )
                bootstrap_results.append(res)
                ci_table.add_row(
                    f"arm5 - {other}",
                    m_name,
                    f"{res.point_delta:+.3f}",
                    f"[{res.ci_low:+.3f}, {res.ci_high:+.3f}]",
                )
        console.print(ci_table)

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "suite": suite,
            "model": client.model_name,
            "offset": offset,
            "n_items": len(items),
            "metrics": {k: v.model_dump() for k, v in metrics_by_arm.items()},
            "paired_bootstrap": [b.model_dump() for b in bootstrap_results],
            "predictions": {
                k: [p.model_dump() for p in preds] for k, preds in predictions_by_arm.items()
            },
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"Saved evaluation report to [green]{output}[/green]")


if __name__ == "__main__":
    app()
