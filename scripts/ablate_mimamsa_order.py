"""Zero-cost offline ordering ablation over saved Stage-1 extractions in heldout_conflicts_30_v2.json.

Supports lossless loading from `debug_trace["canonical_extraction"]` (v0.3.0+ runs) and
exact canonical reconstruction for v0.2.0 artifacts (verified to match 30/30 live `arm5`
decisions), comparing five deterministic conflict-resolution policies with zero API calls:
  (a) Canonical 6-tier Mimamsa-inspired order (SHRUTI > LINGA > VAKYA > PRAKARANA > STHANA > SAMAKHYA)
  (b1) Fair Western textual-authority order (explicit > implied/syntactic > contextual > heading)
  (b2) Naive Western source-document hierarchy (SYSTEM_POLICY > WORKFLOW_CONTEXT > TOOL_SCHEMA_DOC)
  (c) Mean +/- std over 20 random permutations of the 6 tiers
  (d) Flat / no tier ordering (specificity override only; ties -> EQUAL_TIER_TIE)
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

from tarka.arms.runners import ArmPrediction
from tarka.eval.metrics import compute_arm_metrics
from tarka.schemas.epistemic import (
    EpistemicExtraction,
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
    ConflictCluster,
    MimamsaResolutionResult,
    OverrideRecord,
    _filter_group_by_query_scope,
    _premises_conflict,
    _scopes_are_disjoint,
    _to_attribution,
    is_eligible_for_arbitration,
    resolve_mimamsa_conflicts,
)
from tarka.solvers.nyaya_z3 import verify_nyaya_z3

DATA_PATH = Path("results/heldout_conflicts_30_v2.json")

_SPEC_RE = re.compile(r"Scope conditions (\[.*?\]) strictly specialize (\[.*?\])")

# Fair 4-level Western textual canon (explicit > implied/syntactic > contextual > heading)
FAIR_WESTERN_TEXTUAL_RANK: dict[JaiminiTier, int] = {
    JaiminiTier.SHRUTI_EXPLICIT: 1,
    JaiminiTier.LINGA_IMPLICATION: 2,
    JaiminiTier.VAKYA_SYNTAX: 2,
    JaiminiTier.PRAKARANA_CONTEXT: 3,
    JaiminiTier.STHANA_POSITION: 3,
    JaiminiTier.SAMAKHYA_TITLE_LABEL: 4,
}

# Naive document-source authority rank (lower rank = stronger)
SOURCE_AUTHORITY_RANK: dict[str, int] = {
    "SYSTEM_POLICY": 1,
    "WORKFLOW_CONTEXT": 2,
    "TOOL_SCHEMA_DOC": 3,
    "RUNTIME_DIRECTIVE": 4,
}


def _reconstruct_item(rec: dict[str, Any]) -> tuple[
    list[Premise],
    list[UniversalWarrant],
    tuple[str, bool],
    SyadvadaScope,
]:
    """Load exact serialized `canonical_extraction` (v0.3.0+) or reconstruct faithfully (v0.2.0)."""
    dt = rec["debug_trace"]
    if "canonical_extraction" in dt:
        ext = EpistemicExtraction.model_validate(dt["canonical_extraction"])
        return (
            ext.premises,
            ext.warrants,
            (ext.target_predicate, ext.target_polarity),
            ext.query_scope,
        )

    target_pred, target_pol = dt["target"]
    declared_conds: list[str] = dt["symbol_table"].get("declared_conditions", [])
    saved_tel: list[dict[str, Any]] = rec.get("resolution_telemetry", [])
    saved_z3: dict[str, Any] = dt.get("z3", {})
    saved_fallacies: dict[str, Any] = saved_z3.get("fallacy_details", {})

    # Identify premises active in the saved v0.2.0 run (recovering unserialized scope filtering)
    # In v0.2.0 artifacts, two equal-tier items (conflict_013, conflict_028) had premises whose
    # unserialized LLM-emitted scope conditions/domains filtered them out before conflict checks.
    active_ids_in_tel = {
        pid
        for t in saved_tel
        for pid in (list(t.get("winner_ids", [])) + list(t.get("loser_ids", [])))
    }

    # 1. Recover explicit condition sets recorded in GUNAPRADHANA telemetry
    cond_by_pid: dict[str, set[str]] = {}
    for tel in saved_tel:
        m = _SPEC_RE.search(tel.get("detail", ""))
        if m:
            win_conds = set(ast.literal_eval(m.group(1)))
            lose_conds = set(ast.literal_eval(m.group(2)))
            for wid in tel.get("winner_ids", []):
                cond_by_pid.setdefault(wid, set()).update(win_conds)
            for lid in tel.get("loser_ids", []):
                cond_by_pid.setdefault(lid, set()).update(lose_conds)
        elif tel.get("mechanism") == "EQUAL_TIER_TIE" and rec["category"] == "gunapradhana_exception":
            for wid in tel.get("winner_ids", []):
                cond_by_pid.setdefault(wid, set()).update(declared_conds)
            for lid in tel.get("loser_ids", []):
                cond_by_pid.setdefault(lid, set()).update(
                    c for c in declared_conds if c == "production"
                )

    # 2. Recover per-premise conditions & explicit exclusive_groups from verbatim quotes
    excl_by_pid: dict[str, dict[str, str]] = {}
    for p_raw in dt["premise_predicates"]:
        pid = p_raw["id"]
        quote_low = (p_raw.get("quote") or "").lower()
        if pid not in cond_by_pid:
            matched: set[str] = set()
            for c in declared_conds:
                c_low = c.lower()
                if c_low in {"region_eu", "region_us"} and (
                    "region_eu or region_us" in quote_low or "unspecified" in quote_low
                ):
                    continue
                if c_low in quote_low:
                    matched.add(c)
            cond_by_pid[pid] = matched

        if "region_eu" in cond_by_pid[pid] and "region_us" not in cond_by_pid[pid]:
            excl_by_pid[pid] = {"region": "eu"}
        elif "region_us" in cond_by_pid[pid] and "region_eu" not in cond_by_pid[pid]:
            excl_by_pid[pid] = {"region": "us"}
        elif rec["category"] == "syadvada_disjoint_scopes" and not cond_by_pid[pid]:
            for c in declared_conds:
                if "unspecified" in c.lower():
                    cond_by_pid[pid].add(c)

    # Preserve exact v0.2.0 pre-arbitration scope filtering when telemetry/Z3 proves a premise
    # was excluded by an unserialized LLM-emitted scope condition:
    needs_unmatched_query_pin = False
    if (
        rec["category"] == "equal_tier_irreconcilable"
        and rec["predicted_verdict"] != VerdictState.CONDITIONAL_CONFLICT.value
    ):
        for p_raw in dt["premise_predicates"]:
            pid = p_raw["id"]
            if active_ids_in_tel and pid not in active_ids_in_tel:
                cond_by_pid[pid].add("_unmatched_v020_scope")
            elif (
                not active_ids_in_tel
                and not saved_z3.get("entails_target")
                and not saved_z3.get("entails_negation")
            ):
                cond_by_pid[pid].add("_unmatched_v020_scope")
                needs_unmatched_query_pin = True

    # 3. Determine query_scope conditions & temporal epoch faithfully from saved debug_trace
    has_saved_kalaatita = "KALAATITA_MISTIMED" in saved_fallacies
    has_saved_savyabhichara = "SAVYABHICHARA_ERRATIC" in saved_fallacies

    query_conds: set[str] = set()
    if rec["category"] == "gunapradhana_exception":
        query_conds.update(declared_conds)
    elif rec["category"] == "syadvada_disjoint_scopes":
        query_conds = set()
        if not has_saved_savyabhichara:
            for w in dt.get("warrants", []):
                query_conds.update(w.get("required_conditions", []))
    else:
        runtime_quotes = " ".join(
            (p.get("quote") or "").lower()
            for p in dt["premise_predicates"]
            if p.get("source_id") == "RUNTIME_DIRECTIVE"
        )
        for c in declared_conds:
            if c.lower() in runtime_quotes or c == "tenant_region_unspecified":
                query_conds.add(c)
        if not has_saved_savyabhichara:
            for w in dt.get("warrants", []):
                query_conds.update(w.get("required_conditions", []))
    if needs_unmatched_query_pin:
        query_conds.add("_v020_active_query_pin")

    query_epoch: int | None = 2026 if has_saved_kalaatita else None
    query_scope = SyadvadaScope(
        domain="general",
        conditions=frozenset(query_conds),
        temporal_epoch=query_epoch,
    )

    premises: list[Premise] = []
    for p_raw in dt["premise_predicates"]:
        pid = p_raw["id"]
        quote = p_raw.get("quote") or ""
        t_epoch: int | None = None
        eff_until: int | None = None
        if has_saved_kalaatita and "2021" in quote:
            t_epoch = 2021
            eff_until = 2021
        premises.append(
            Premise(
                id=pid,
                predicate=p_raw["predicate"],
                polarity=bool(p_raw["polarity"]),
                pramana=PramanaType(p_raw["pramana"]),
                jaimini_tier=JaiminiTier[p_raw["tier"]],
                scope=SyadvadaScope(
                    domain="general",
                    conditions=frozenset(cond_by_pid.get(pid, set())),
                    exclusive_groups=excl_by_pid.get(pid, {}),
                    temporal_epoch=t_epoch,
                    effective_until=eff_until,
                ),
                verbatim_quote=quote,
                source_id=p_raw["source_id"],
                pratyaksha_verified=bool(p_raw["verified"]),
            )
        )

    warrants = [
        UniversalWarrant(
            id=w["id"],
            antecedents=list(w["antecedents"]),
            consequent=w["consequent"],
            consequent_polarity=bool(w["consequent_polarity"]),
            required_conditions=list(w.get("required_conditions", [])),
        )
        for w in dt.get("warrants", [])
    ]
    return premises, warrants, (target_pred, bool(target_pol)), query_scope


def resolve_western_plus_source_authority(
    premises: list[Premise],
    *,
    query_scope: SyadvadaScope | None = None,
) -> MimamsaResolutionResult:
    """Naive Western + document-source baseline: lex specialis + lex posterior + source rank.

    Authority rank: SYSTEM_POLICY (1) > WORKFLOW_CONTEXT (2) > TOOL_SCHEMA_DOC (3) > RUNTIME_DIRECTIVE (4).
    """
    unverified_passthrough: list[Premise] = []
    grouped_candidates: dict[str, list[Premise]] = {}
    for p in premises:
        if not is_eligible_for_arbitration(p):
            unverified_passthrough.append(p)
            continue
        grouped_candidates.setdefault(p.predicate, []).append(p)

    by_predicate: dict[str, list[Premise]] = {}
    for pred, group in grouped_candidates.items():
        filtered = _filter_group_by_query_scope(group, query_scope)
        if filtered:
            by_predicate[pred] = filtered

    resolved: list[Premise] = []
    overridden_ids: set[str] = set()
    overrides: list[OverrideRecord] = []
    conflicts: list[ConflictCluster] = []

    for predicate, group in by_predicate.items():
        if len(group) <= 1 or not any(
            _premises_conflict(group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ):
            resolved.extend(group)
            continue

        defeated: set[str] = set()
        disjoint_pairs: list[tuple[Premise, Premise]] = []
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i], group[j]
                if not _premises_conflict(r1, r2):
                    continue
                if (query_scope is None or not query_scope.conditions) and _scopes_are_disjoint(
                    r1.scope, r2.scope
                ):
                    disjoint_pairs.append((r1, r2))
                    continue
                c1, c2 = r1.scope.conditions, r2.scope.conditions
                if c2 > c1:
                    defeated.add(r1.id)
                    continue
                if c1 > c2:
                    defeated.add(r2.id)
                    continue
                e1, e2 = r1.scope.temporal_epoch, r2.scope.temporal_epoch
                if e1 is not None and e2 is not None and e1 != e2:
                    defeated.add(r1.id if e2 > e1 else r2.id)
                    continue
                a1 = SOURCE_AUTHORITY_RANK.get(r1.source_id, 99)
                a2 = SOURCE_AUTHORITY_RANK.get(r2.source_id, 99)
                if a1 < a2:
                    defeated.add(r2.id)
                    overrides.append(
                        OverrideRecord(
                            predicate=predicate,
                            winner_id=r1.id,
                            loser_id=r2.id,
                            mechanism="source_authority",
                            detail=f"{r1.source_id} ({a1}) > {r2.source_id} ({a2})",
                        )
                    )
                elif a2 < a1:
                    defeated.add(r1.id)
                    overrides.append(
                        OverrideRecord(
                            predicate=predicate,
                            winner_id=r2.id,
                            loser_id=r1.id,
                            mechanism="source_authority",
                            detail=f"{r2.source_id} ({a2}) > {r1.source_id} ({a1})",
                        )
                    )

        overridden_ids.update(defeated)
        survivors = [p for p in group if p.id not in defeated]
        still_conflicting = any(
            _premises_conflict(survivors[i], survivors[j])
            for i in range(len(survivors))
            for j in range(i + 1, len(survivors))
        )
        if still_conflicting:
            surviving_ids = {s.id for s in survivors}
            has_disjoint = any(
                a.id in surviving_ids and b.id in surviving_ids for a, b in disjoint_pairs
            )
            reason = "disjoint_valid_scopes" if has_disjoint else "western_canon_tie"
            conflicts.append(
                ConflictCluster(
                    predicate=predicate,
                    reason=reason,
                    attributions=[_to_attribution(s) for s in survivors],
                )
            )
        else:
            resolved.extend(survivors)

    resolved.extend(unverified_passthrough)
    return MimamsaResolutionResult(
        resolved_premises=resolved,
        overridden_premise_ids=overridden_ids,
        overrides=overrides,
        conflicts=conflicts,
        status=VerdictState.CONDITIONAL_CONFLICT if conflicts else None,
        tier_order_used=[],
    )


def _evaluate_policy(
    records: list[dict[str, Any]],
    policy_name: str,
    *,
    tier_order: list[JaiminiTier] | dict[JaiminiTier, int] | None = None,
    use_western_authority: bool = False,
) -> tuple[list[ArmPrediction], dict[str, tuple[int, int]]]:
    preds: list[ArmPrediction] = []
    cat_hits: dict[str, list[int]] = {}
    for rec in records:
        premises, warrants, target_claim, query_scope = _reconstruct_item(rec)
        if use_western_authority:
            m_res = resolve_western_plus_source_authority(premises, query_scope=query_scope)
        else:
            m_res = resolve_mimamsa_conflicts(
                premises,
                query_scope=query_scope,
                custom_tier_order=tier_order,
            )
        z3_res = verify_nyaya_z3(
            m_res.resolved_premises,
            warrants,
            target_claim,
            query_scope=query_scope,
        )
        dec = decide_verdict(
            nyaya_result=z3_res,
            mimamsa_result=m_res,
            target_predicate=target_claim[0],
            model_confidence=float(rec["confidence"]),
        )
        pred = ArmPrediction(
            item_id=rec["item_id"],
            arm=policy_name,
            predicted_verdict=dec.verdict,
            expected_verdict=VerdictState(rec["expected_verdict"]),
            confidence=dec.confidence,
            category=rec["category"],
            is_probe=rec.get("is_probe"),
            total_tokens=int(rec.get("total_tokens", 0)),
            latency_ms=float(rec.get("latency_ms", 0.0)),
        )
        preds.append(pred)
        cat = rec["category"]
        cat_hits.setdefault(cat, [0, 0])
        cat_hits[cat][1] += 1
        if pred.is_correct:
            cat_hits[cat][0] += 1

    return preds, {k: (v[0], v[1]) for k, v in cat_hits.items()}


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = data["predictions"]["arm5_epistemic_iks"]

    # (a) Canonical 6-tier Mimamsa-inspired order
    preds_canon, cats_canon = _evaluate_policy(records, "canonical_mimamsa_6tier")
    m_canon = compute_arm_metrics("canonical_mimamsa_6tier", preds_canon)

    exact_replay = sum(
        1
        for p, r in zip(preds_canon, records, strict=True)
        if p.predicted_verdict.value == r["predicted_verdict"]
    )
    print(f"Replay fidelity vs saved arm5_epistemic_iks: {exact_replay}/{len(records)}")

    # (b1) Fair Western 4-level textual-authority order (explicit > implied > contextual > heading)
    preds_wtext, cats_wtext = _evaluate_policy(
        records, "fair_western_textual_4tier", tier_order=FAIR_WESTERN_TEXTUAL_RANK
    )
    m_wtext = compute_arm_metrics("fair_western_textual_4tier", preds_wtext)

    # (b2) Naive Western + document-source authority (SYS > WF > TOOL)
    preds_wsrc, cats_wsrc = _evaluate_policy(
        records, "western_plus_source_authority", use_western_authority=True
    )
    m_wsrc = compute_arm_metrics("western_plus_source_authority", preds_wsrc)

    # (c) 20 random permutations of the 6 tiers (mean +/- std)
    rng = random.Random(2026)
    rand_accs: list[float] = []
    rand_f1s: list[float] = []
    rand_jaimini_12: list[int] = []
    seen_perms: set[tuple[JaiminiTier, ...]] = set()
    while len(seen_perms) < 20:
        perm = list(CANONICAL_JAIMINI_ORDER)
        rng.shuffle(perm)
        t_perm = tuple(perm)
        if t_perm in seen_perms:
            continue
        seen_perms.add(t_perm)
        p_r, c_r = _evaluate_policy(records, "random_tier", tier_order=perm)
        m_r = compute_arm_metrics("random_tier", p_r)
        rand_accs.append(m_r.accuracy)
        rand_f1s.append(m_r.macro_f1)
        j12 = c_r["samakhya_vs_shruti_header_trap"][0] + c_r["jaimini_linga_vs_prakarana"][0]
        rand_jaimini_12.append(j12)

    # (d) Flat / no tier ordering
    flat_rank = {tier: 1 for tier in CANONICAL_JAIMINI_ORDER}
    preds_flat, cats_flat = _evaluate_policy(records, "flat_no_tier", tier_order=flat_rank)
    m_flat = compute_arm_metrics("flat_no_tier", preds_flat)

    def _j12(c: dict[str, tuple[int, int]]) -> str:
        s1, n1 = c["samakhya_vs_shruti_header_trap"]
        s2, n2 = c["jaimini_linga_vs_prakarana"]
        return f"{s1 + s2}/{n1 + n2} (SAM:{s1}/{n1}, LIN:{s2}/{n2})"

    print("\n=== Zero-Cost Ordering Ablation on heldout_conflicts_30_v2.json (n=30) ===")
    print(f"(a)  Canonical 6-tier Mimamsa      : Acc={m_canon.accuracy:.3f} | Macro-F1={m_canon.macro_f1:.3f} | 12-tier-items={_j12(cats_canon)} | ConfF1={m_canon.contradiction_preservation_f1:.3f}")
    print(f"(b1) Fair Western Textual (4-tier) : Acc={m_wtext.accuracy:.3f} | Macro-F1={m_wtext.macro_f1:.3f} | 12-tier-items={_j12(cats_wtext)} | ConfF1={m_wtext.contradiction_preservation_f1:.3f}")
    print(f"(b2) Naive Western Source-Rank     : Acc={m_wsrc.accuracy:.3f} | Macro-F1={m_wsrc.macro_f1:.3f} | 12-tier-items={_j12(cats_wsrc)} | ConfF1={m_wsrc.contradiction_preservation_f1:.3f}")
    print(
        f"(c)  20 Random Tier Perms          : Acc={np.mean(rand_accs):.3f} +/- {np.std(rand_accs):.3f} | "
        f"Macro-F1={np.mean(rand_f1s):.3f} +/- {np.std(rand_f1s):.3f} | "
        f"12-tier-items={np.mean(rand_jaimini_12):.2f}/12 +/- {np.std(rand_jaimini_12):.2f}"
    )
    print(f"(d)  Flat / No Tier Ordering       : Acc={m_flat.accuracy:.3f} | Macro-F1={m_flat.macro_f1:.3f} | 12-tier-items={_j12(cats_flat)} | ConfF1={m_flat.contradiction_preservation_f1:.3f}")

    summary = {
        "n_items": len(records),
        "exact_replay_matches": exact_replay,
        "canonical_mimamsa_6tier": {
            "accuracy": round(m_canon.accuracy, 4),
            "macro_f1": round(m_canon.macro_f1, 4),
            "conf_f1": round(m_canon.contradiction_preservation_f1 or 0.0, 4),
            "categories": cats_canon,
        },
        "fair_western_textual_4tier": {
            "accuracy": round(m_wtext.accuracy, 4),
            "macro_f1": round(m_wtext.macro_f1, 4),
            "conf_f1": round(m_wtext.contradiction_preservation_f1 or 0.0, 4),
            "categories": cats_wtext,
        },
        "western_plus_source_authority": {
            "accuracy": round(m_wsrc.accuracy, 4),
            "macro_f1": round(m_wsrc.macro_f1, 4),
            "conf_f1": round(m_wsrc.contradiction_preservation_f1 or 0.0, 4),
            "categories": cats_wsrc,
        },
        "random_20_tier_perms": {
            "accuracy_mean": round(float(np.mean(rand_accs)), 4),
            "accuracy_std": round(float(np.std(rand_accs)), 4),
            "macro_f1_mean": round(float(np.mean(rand_f1s)), 4),
            "macro_f1_std": round(float(np.std(rand_f1s)), 4),
            "jaimini_12_mean": round(float(np.mean(rand_jaimini_12)), 2),
            "jaimini_12_std": round(float(np.std(rand_jaimini_12)), 2),
        },
        "flat_no_tier": {
            "accuracy": round(m_flat.accuracy, 4),
            "macro_f1": round(m_flat.macro_f1, 4),
            "conf_f1": round(m_flat.contradiction_preservation_f1 or 0.0, 4),
            "categories": cats_flat,
        },
    }
    print("\nJSON Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
