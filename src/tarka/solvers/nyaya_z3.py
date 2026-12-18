"""Navya-Nyaya Z3 SMT verifier for Vyapti warrants, Tarka counterfactuals, and Hetvabhasa fallacies.

Deterministically compiles grounded premises and universal warrants into Z3
constraints and tests:
  a) SADHYASAMA_UNPROVED: Antecedent relies on an unverified PRATYAKSHA_DIRECT
     premise or ungrounded assumption.
  b) PRAKARANASAMA_CIRCULAR: Target predicate appears in its own warrant
     antecedent dependency cycle.
  c) VIRUDDHA_CONTRADICTORY: Grounded premises + active warrants entail Not(target).
  d) SAVYABHICHARA_ERRATIC: Antecedent AND Not(target) is satisfiable under the
     premise/counterexample set (correlation mistaken for universal rule).
  e) KALAATITA_MISTIMED: Warrant relies on a premise whose temporal_epoch is
     superseded/expired relative to target query scope.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import z3

from tarka.schemas.epistemic import (
    DiagnosticMetadata,
    HetvabhasaFlag,
    PramanaType,
    Premise,
    SyadvadaScope,
    UniversalWarrant,
)

_Z3_LOCK = threading.Lock()

DIAGNOSTIC_REGISTRY: dict[HetvabhasaFlag, DiagnosticMetadata] = {
    HetvabhasaFlag.SADHYASAMA_UNPROVED: DiagnosticMetadata(
        flag=HetvabhasaFlag.SADHYASAMA_UNPROVED,
        classical_inspiration="Nyaya Sutras 1.2.8 (Sadhyasama / Asiddha: unestablished reason)",
        operational_definition=(
            "Premise lacks an explicit pratyaksha_verified=True source-span receipt or a "
            "reachable warrant antecedent is unentailed by the grounded Z3 KB."
        ),
        approximation_level="direct_operational",
    ),
    HetvabhasaFlag.VIRUDDHA_CONTRADICTORY: DiagnosticMetadata(
        flag=HetvabhasaFlag.VIRUDDHA_CONTRADICTORY,
        classical_inspiration="Nyaya Sutras 1.2.6 (Viruddha: reason contradicting thesis)",
        operational_definition="Grounded Z3 KB + active warrants entail Not(target) (UNSAT(KB ^ target)).",
        approximation_level="direct_operational",
    ),
    HetvabhasaFlag.SAVYABHICHARA_ERRATIC: DiagnosticMetadata(
        flag=HetvabhasaFlag.SAVYABHICHARA_ERRATIC,
        classical_inspiration="Nyaya Sutras 1.2.5 (Savyabhicara: erratic/non-invariable reason + Upadhi)",
        operational_definition=(
            "Supplied warrant is falsified by a counterexample observation, gated by an unmet "
            "required condition, or exhibits affirming-the-consequent where (KB ^ evidence ^ Not(target)) is Z3-SAT."
        ),
        approximation_level="direct_operational",
    ),
    HetvabhasaFlag.PRAKARANASAMA_CIRCULAR: DiagnosticMetadata(
        flag=HetvabhasaFlag.PRAKARANASAMA_CIRCULAR,
        classical_inspiration=(
            "Nyaya Sutras 1.2.7 (Prakaranasama / Satpratipaksa: counterbalanced rival reasons)"
        ),
        operational_definition=(
            "Acyclic-first cyclic warrant dependency check targeting circular reasoning chains "
            "when grounded premises plus acyclic warrants fail to decide target."
        ),
        approximation_level="structural_approximation",
    ),
    HetvabhasaFlag.KALAATITA_MISTIMED: DiagnosticMetadata(
        flag=HetvabhasaFlag.KALAATITA_MISTIMED,
        classical_inspiration="Nyaya Sutras 1.2.9 (Kalatita / Badhita: mistimed or sublated reason)",
        operational_definition=(
            "Premise is explicitly expired (effective_until < query_epoch), explicitly revoked "
            "(revoked=True), anachronistically future-dated (temporal_epoch > query_epoch), or "
            "explicitly named in an active premise's supersedes_premise_ids."
        ),
        approximation_level="structural_approximation",
    ),
}


def parse_literal(token: str) -> tuple[str, bool]:
    """Parse a literal string into (predicate_name, polarity).

    Supports negation prefixes: '~P', '!P', 'not:P', 'NOT:P', 'NOT_P', 'not_P'.
    """
    stripped = token.strip()
    if stripped.startswith(("~", "!")):
        return stripped[1:].strip(), False
    low = stripped.lower()
    if low.startswith("not:"):
        return stripped[4:].strip(), False
    if low.startswith("not_") and len(stripped) > 4:
        return stripped[4:].strip(), False
    return stripped, True


def _z3_lit(sym_table: dict[str, z3.BoolRef], predicate: str, polarity: bool) -> z3.BoolRef:
    if predicate not in sym_table:
        sym_table[predicate] = z3.Bool(predicate)
    var = sym_table[predicate]
    return var if polarity else z3.Not(var)


def _is_premise_grounded(premise: Premise) -> bool:
    """Determine if a premise is grounded via an explicit span-verification receipt.

    Fail-closed: BOTH `PRATYAKSHA_DIRECT` and `SHABDA_AXIOM` premises MUST carry an
    explicit `pratyaksha_verified is True` receipt (e.g. from `verify_premises_pratyaksha`).
    A non-empty `verbatim_quote` with `pratyaksha_verified is None` is NOT trusted.
    """
    if premise.pramana in {PramanaType.PRATYAKSHA_DIRECT, PramanaType.SHABDA_AXIOM}:
        return premise.pratyaksha_verified is True
    # ANUMANA_INFERRED and UPAMANA_ANALOGY are not self-grounding axioms
    return False


def _detect_circular_warrants(
    warrants: list[UniversalWarrant],
    target_pred: str,
) -> tuple[set[str], list[str]]:
    """Detect warrant dependency cycles reachable backward from `target_pred`.

    Returns (circular_warrant_ids, cycle_descriptions).
    """
    # Map consequent -> list of warrants deriving it
    by_consequent: dict[str, list[UniversalWarrant]] = {}
    for w in warrants:
        by_consequent.setdefault(w.consequent, []).append(w)

    circular_ids: set[str] = set()
    descriptions: list[str] = []

    def dfs(node: str, path_nodes: list[str], path_warrants: list[str]) -> None:
        for w in by_consequent.get(node, []):
            for ant_tok in w.antecedents:
                ant_pred, _ = parse_literal(ant_tok)
                if ant_pred == target_pred or ant_pred in path_nodes:
                    cycle_start = path_nodes.index(ant_pred)
                    cycle_chain = path_nodes[cycle_start:] + [ant_pred]
                    circular_ids.add(w.id)
                    circular_ids.update(path_warrants[cycle_start:])
                    descriptions.append(
                        f"Circular warrant dependency: {' <- '.join(cycle_chain)} (warrant '{w.id}')"
                    )
                else:
                    dfs(ant_pred, path_nodes + [ant_pred], path_warrants + [w.id])

    dfs(target_pred, [target_pred], [])
    return circular_ids, descriptions


def _collect_reachable_warrants(
    warrants: list[UniversalWarrant],
    target_pred: str,
) -> list[UniversalWarrant]:
    """Return all warrants on any backward derivation chain from `target_pred`."""
    by_consequent: dict[str, list[UniversalWarrant]] = {}
    for w in warrants:
        by_consequent.setdefault(w.consequent, []).append(w)

    visited_preds: set[str] = set()
    collected: list[UniversalWarrant] = []
    seen_w_ids: set[str] = set()
    stack = [target_pred]

    while stack:
        cur = stack.pop()
        if cur in visited_preds:
            continue
        visited_preds.add(cur)
        for w in by_consequent.get(cur, []):
            if w.id not in seen_w_ids:
                seen_w_ids.add(w.id)
                collected.append(w)
            for ant_tok in w.antecedents:
                ant_pred, _ = parse_literal(ant_tok)
                if ant_pred not in visited_preds:
                    stack.append(ant_pred)

    return collected


def _observation_falsifies_warrant(
    warrant: UniversalWarrant,
    observation: dict[str, bool],
) -> bool:
    """Return True if an observation makes all antecedents True and consequent False."""
    if warrant.consequent not in observation:
        return False
    if observation[warrant.consequent] == warrant.consequent_polarity:
        return False
    for ant_tok in warrant.antecedents:
        ant_pred, ant_pol = parse_literal(ant_tok)
        if ant_pred not in observation:
            return False
        if observation[ant_pred] != ant_pol:
            return False
    return True


def _extract_model_dict(model: z3.ModelRef, sym_table: dict[str, z3.BoolRef]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for name, var in sym_table.items():
        val = model.eval(var, model_completion=True)
        out[name] = z3.is_true(val)
    return out


@dataclass(frozen=True)
class NyayaZ3Result:
    """Deterministic Z3 verification outcome and Hetvabhasa fallacy diagnostics."""

    target_predicate: str
    target_polarity: bool
    entails_target: bool
    entails_negation: bool
    tarka_counterfactual_refuted: bool
    kb_consistent: bool
    hetvabhasa_flags: list[HetvabhasaFlag] = field(default_factory=list)
    fallacy_details: dict[HetvabhasaFlag, list[str]] = field(default_factory=dict)
    diagnostic_metadata: list[DiagnosticMetadata] = field(default_factory=list)
    used_premise_ids: list[str] = field(default_factory=list)
    used_warrant_ids: list[str] = field(default_factory=list)
    z3_model_counterexample: dict[str, bool] | None = None


def verify_nyaya_z3(
    premises: list[Premise],
    warrants: list[UniversalWarrant],
    target_claim: tuple[str, bool],
    *,
    query_scope: SyadvadaScope | None = None,
    counterexample_observations: list[dict[str, bool]] | None = None,
) -> NyayaZ3Result:
    """Compile premises and universal warrants to Z3 and run all 5 Hetvabhasa checks.

    Thread-safe: serializes access to Z3's global C++ context via `_Z3_LOCK`.
    """
    with _Z3_LOCK:
        return _verify_nyaya_z3_unlocked(
            premises,
            warrants,
            target_claim,
            query_scope=query_scope,
            counterexample_observations=counterexample_observations,
        )


def _verify_nyaya_z3_unlocked(
    premises: list[Premise],
    warrants: list[UniversalWarrant],
    target_claim: tuple[str, bool],
    *,
    query_scope: SyadvadaScope | None = None,
    counterexample_observations: list[dict[str, bool]] | None = None,
) -> NyayaZ3Result:
    """Compile premises and universal warrants to Z3 and run all 5 Hetvabhasa checks.

    Args:
        premises: Extracted (and ideally Pratyaksha-checked & Mimamsa-resolved) premises.
        warrants: Candidate Vyapti universal warrants.
        target_claim: Tuple of (target_predicate, target_polarity).
        query_scope: Active query scope (conditions + temporal_epoch).
        counterexample_observations: Optional empirical observations testing warrant universality.

    Returns:
        NyayaZ3Result with entailment verdicts, Tarka counterfactual result,
        detected Hetvabhasa flags, and counterexample witness model if SAT.
    """
    target_pred, target_pol = target_claim
    active_conditions = query_scope.conditions if query_scope is not None else frozenset()
    query_epoch = query_scope.temporal_epoch if query_scope is not None else None
    observations = counterexample_observations or []

    fallacy_details: dict[HetvabhasaFlag, list[str]] = {}

    def add_flag(flag: HetvabhasaFlag, detail: str) -> None:
        fallacy_details.setdefault(flag, []).append(detail)

    # ------------------------------------------------------------------
    # 1. Partition premises: grounded vs ungrounded / unverified Pratyaksha
    # ------------------------------------------------------------------
    grounded_candidates: list[Premise] = []
    ungrounded_premises: list[Premise] = []

    for p in premises:
        if _is_premise_grounded(p):
            grounded_candidates.append(p)
        else:
            ungrounded_premises.append(p)
            if p.pramana in {PramanaType.PRATYAKSHA_DIRECT, PramanaType.SHABDA_AXIOM}:
                add_flag(
                    HetvabhasaFlag.SADHYASAMA_UNPROVED,
                    f"Unverified {p.pramana.value} premise '{p.id}' on '{p.predicate}'",
                )

    # ------------------------------------------------------------------
    # 2. Temporal validity check (KALAATITA_MISTIMED)
    #    Explicit expiry, explicit revocation, future anachronism, or
    #    explicit `supersedes_premise_ids` ONLY (NO implicit timestamp supersession).
    # ------------------------------------------------------------------
    explicitly_superseded_ids: set[str] = set()
    for p in grounded_candidates:
        if p.scope.revoked:
            continue
        if (
            p.scope.effective_until is not None
            and query_epoch is not None
            and p.scope.effective_until < query_epoch
        ):
            continue
        if (
            p.scope.temporal_epoch is not None
            and query_epoch is not None
            and p.scope.temporal_epoch > query_epoch
        ):
            continue
        explicitly_superseded_ids.update(p.supersedes_premise_ids)
        explicitly_superseded_ids.update(p.scope.supersedes_premise_ids)

    active_premises: list[Premise] = []
    mistimed_premises: list[Premise] = []
    mistimed_preds: set[str] = set()

    for p in grounded_candidates:
        ep = p.scope.temporal_epoch
        eff_until = p.scope.effective_until
        is_mistimed = False
        reason = ""
        if p.scope.revoked:
            is_mistimed = True
            reason = f"Premise '{p.id}' ({p.predicate}) has been explicitly revoked"
        elif eff_until is not None and query_epoch is not None and eff_until < query_epoch:
            is_mistimed = True
            reason = (
                f"Premise '{p.id}' ({p.predicate}) expired at effective_until={eff_until} "
                f"< query temporal_epoch={query_epoch}"
            )
        elif ep is not None and query_epoch is not None and ep > query_epoch:
            is_mistimed = True
            reason = (
                f"Premise '{p.id}' ({p.predicate}) has future temporal_epoch={ep} "
                f"> query temporal_epoch={query_epoch}"
            )
        elif p.id in explicitly_superseded_ids:
            is_mistimed = True
            reason = (
                f"Premise '{p.id}' ({p.predicate}) is explicitly superseded via "
                f"supersedes_premise_ids"
            )

        if is_mistimed:
            mistimed_premises.append(p)
            mistimed_preds.add(p.predicate)
            # Only flag KALAATITA if the mistimed premise is relevant to target or a warrant
            warrant_ant_preds = {
                parse_literal(tok)[0] for w in warrants for tok in w.antecedents
            }
            if p.predicate == target_pred or p.predicate in warrant_ant_preds:
                add_flag(HetvabhasaFlag.KALAATITA_MISTIMED, reason)
        else:
            active_premises.append(p)

    # ------------------------------------------------------------------
    # 3. Circular dependency detection (acyclic-first: strip cycles before Z3,
    #    and only emit PRAKARANASAMA_CIRCULAR if grounded premises + acyclic
    #    warrants cannot already prove target or Not(target))
    # ------------------------------------------------------------------
    circular_warrant_ids, circular_descs = _detect_circular_warrants(warrants, target_pred)

    # ------------------------------------------------------------------
    # 4. Warrant universality / Upadhi condition check (SAVYABHICHARA_ERRATIC)
    # ------------------------------------------------------------------
    active_warrants: list[UniversalWarrant] = []
    excluded_erratic_warrants: list[UniversalWarrant] = []

    for w in warrants:
        if w.id in circular_warrant_ids:
            continue

        # Check explicit counterexample observations
        falsified = False
        for obs in observations:
            if _observation_falsifies_warrant(w, obs):
                falsified = True
                excluded_erratic_warrants.append(w)
                add_flag(
                    HetvabhasaFlag.SAVYABHICHARA_ERRATIC,
                    f"Warrant '{w.id}' ({w.antecedents} => {w.consequent}={w.consequent_polarity}) "
                    f"falsified by counterexample observation {obs}",
                )
                break
        if falsified:
            continue

        # Check Upadhi (required conditions not satisfied by query_scope)
        missing_conds = set(w.required_conditions) - set(active_conditions)
        if missing_conds:
            excluded_erratic_warrants.append(w)
            add_flag(
                HetvabhasaFlag.SAVYABHICHARA_ERRATIC,
                f"Warrant '{w.id}' requires unmet scope condition(s): {sorted(missing_conds)}",
            )
            continue

        active_warrants.append(w)

    # ------------------------------------------------------------------
    # 5. Compile active grounded premises & active warrants to Z3 SMT
    # ------------------------------------------------------------------
    sym_table: dict[str, z3.BoolRef] = {}
    solver = z3.Solver()

    for p in active_premises:
        solver.add(_z3_lit(sym_table, p.predicate, p.polarity))

    for w in active_warrants:
        cons_expr = _z3_lit(sym_table, w.consequent, w.consequent_polarity)
        if w.antecedents:
            ant_exprs = [
                _z3_lit(sym_table, *parse_literal(tok)) for tok in w.antecedents
            ]
            solver.add(z3.Implies(z3.And(*ant_exprs), cons_expr))
        else:
            solver.add(cons_expr)

    target_expr = _z3_lit(sym_table, target_pred, target_pol)
    neg_target_expr = z3.Not(target_expr)

    kb_consistent = solver.check() == z3.sat
    entails_target = False
    entails_negation = False
    tarka_counterfactual_refuted = False
    z3_model_counterexample: dict[str, bool] | None = None

    if kb_consistent:
        # Tarka counterfactual test: assert Not(target) against KB
        solver.push()
        solver.add(neg_target_expr)
        if solver.check() == z3.unsat:
            entails_target = True
            tarka_counterfactual_refuted = True
        else:
            z3_model_counterexample = _extract_model_dict(solver.model(), sym_table)
        solver.pop()

        # Viruddha test: assert target against KB (UNSAT => KB entails Not(target))
        solver.push()
        solver.add(target_expr)
        if solver.check() == z3.unsat:
            entails_negation = True
            add_flag(
                HetvabhasaFlag.VIRUDDHA_CONTRADICTORY,
                f"Grounded premises + warrants entail Not({target_pred}={target_pol})",
            )
        solver.pop()

    # ------------------------------------------------------------------
    # 6. Post-Z3 structural checks for PRAKARANASAMA, SAVYABHICHARA & SADHYASAMA
    # ------------------------------------------------------------------
    if kb_consistent and not entails_target and not entails_negation:
        # Acyclic-first PRAKARANASAMA_CIRCULAR: only flag circular warrants when
        # grounded premises + acyclic warrants failed to prove target or Not(target).
        for desc in circular_descs:
            add_flag(HetvabhasaFlag.PRAKARANASAMA_CIRCULAR, desc)
        # Check affirming-the-consequent / erratic hetu:
        # An active premise matches a warrant's consequent whose antecedent involves target_pred,
        # OR an active premise + warrant leaves Antecedent AND Not(target) satisfiable.
        active_pred_map = {(p.predicate, p.polarity) for p in active_premises}
        for w in active_warrants:
            ant_parsed = [parse_literal(tok) for tok in w.antecedents]
            ant_preds = {pred for pred, _ in ant_parsed}
            if (w.consequent, w.consequent_polarity) in active_pred_map and target_pred in ant_preds:
                # Verify via Z3 that observed consequent AND Not(target) is indeed SAT
                solver.push()
                solver.add(_z3_lit(sym_table, w.consequent, w.consequent_polarity))
                solver.add(neg_target_expr)
                if solver.check() == z3.sat:
                    z3_model_counterexample = _extract_model_dict(solver.model(), sym_table)
                    add_flag(
                        HetvabhasaFlag.SAVYABHICHARA_ERRATIC,
                        f"Erratic hetu (affirming consequent): '{w.consequent}' holds and "
                        f"({w.consequent} AND Not({target_pred}={target_pol})) is SAT in Z3",
                    )
                solver.pop()

        # Check unproved antecedents on warrants aiming to prove target
        reachable_warrants = _collect_reachable_warrants(active_warrants, target_pred)
        ungrounded_preds = {p.predicate for p in ungrounded_premises}

        for w in reachable_warrants:
            for ant_tok in w.antecedents:
                ant_pred, ant_pol = parse_literal(ant_tok)
                if ant_pred in mistimed_preds:
                    # Already diagnosed as KALAATITA_MISTIMED
                    continue
                ant_expr = _z3_lit(sym_table, ant_pred, ant_pol)
                solver.push()
                solver.add(z3.Not(ant_expr))
                ant_is_unproved = solver.check() == z3.sat
                solver.pop()
                if ant_is_unproved:
                    if ant_pred in ungrounded_preds:
                        add_flag(
                            HetvabhasaFlag.SADHYASAMA_UNPROVED,
                            f"Antecedent '{ant_pred}' in warrant '{w.id}' relies on ungrounded "
                            f"assumption (not verified PRATYAKSHA_DIRECT or SHABDA_AXIOM)",
                        )
                    else:
                        add_flag(
                            HetvabhasaFlag.SADHYASAMA_UNPROVED,
                            f"Antecedent '{ant_pred}={ant_pol}' in warrant '{w.id}' is unproved "
                            f"by grounded premises",
                        )

        # Also check if target itself was asserted ONLY via an ungrounded premise
        if any(p.predicate == target_pred and p.polarity == target_pol for p in ungrounded_premises):
            add_flag(
                HetvabhasaFlag.SADHYASAMA_UNPROVED,
                f"Target '{target_pred}={target_pol}' relies solely on an ungrounded premise",
            )

    # Preserve canonical HetvabhasaFlag enum ordering for deterministic outputs
    ordered_flags = [f for f in HetvabhasaFlag if f in fallacy_details]
    diag_meta = [DIAGNOSTIC_REGISTRY[f] for f in ordered_flags]

    return NyayaZ3Result(
        target_predicate=target_pred,
        target_polarity=target_pol,
        entails_target=entails_target,
        entails_negation=entails_negation,
        tarka_counterfactual_refuted=tarka_counterfactual_refuted,
        kb_consistent=kb_consistent,
        hetvabhasa_flags=ordered_flags,
        fallacy_details=fallacy_details,
        diagnostic_metadata=diag_meta,
        used_premise_ids=[p.id for p in active_premises],
        used_warrant_ids=[w.id for w in active_warrants],
        z3_model_counterexample=z3_model_counterexample,
    )
