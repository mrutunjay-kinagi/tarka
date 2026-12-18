"""Comprehensive unit tests for Navya-Nyaya Z3 solver and epistemic abstention gate."""

from __future__ import annotations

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
from tarka.solvers.nyaya_z3 import verify_nyaya_z3


def _grounded_premise(
    pid: str,
    predicate: str,
    polarity: bool = True,
    *,
    pramana: PramanaType = PramanaType.PRATYAKSHA_DIRECT,
    temporal_epoch: int | None = None,
    effective_until: int | None = None,
    revoked: bool = False,
    supersedes_premise_ids: list[str] | None = None,
    conditions: frozenset[str] = frozenset(),
    pratyaksha_verified: bool | None = True,
    verbatim_quote: str | None = "verified span",
) -> Premise:
    return Premise(
        id=pid,
        predicate=predicate,
        polarity=polarity,
        pramana=pramana,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(
            domain="logic",
            conditions=conditions,
            temporal_epoch=temporal_epoch,
            effective_until=effective_until,
            revoked=revoked,
            supersedes_premise_ids=list(supersedes_premise_ids or []),
        ),
        verbatim_quote=verbatim_quote,
        source_id="src1",
        pratyaksha_verified=pratyaksha_verified,
        supersedes_premise_ids=list(supersedes_premise_ids or []),
    )


def test_valid_deduction_and_tarka_counterfactual_supported() -> None:
    premises = [_grounded_premise("p1", "smoke", True)]
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["smoke"],
            consequent="fire",
            consequent_polarity=True,
            drshtanta_example="hearth",
        )
    ]
    res = verify_nyaya_z3(premises, warrants, ("fire", True))
    assert res.kb_consistent is True
    assert res.entails_target is True
    assert res.tarka_counterfactual_refuted is True
    assert res.entails_negation is False
    assert res.hetvabhasa_flags == []

    decision = decide_verdict(nyaya_result=res, model_confidence=0.98, confidence_threshold=0.95)
    assert decision.verdict == VerdictState.SUPPORTED
    assert decision.abstained is False


def test_transitive_closure_and_negated_antecedents() -> None:
    premises = [
        _grounded_premise("p1", "A", True, pramana=PramanaType.SHABDA_AXIOM),
        _grounded_premise("p2", "blocked", False, pramana=PramanaType.SHABDA_AXIOM),
    ]
    warrants = [
        UniversalWarrant(id="w1", antecedents=["A", "~blocked"], consequent="B", consequent_polarity=True),
        UniversalWarrant(id="w2", antecedents=["B"], consequent="C", consequent_polarity=True),
        UniversalWarrant(id="w3", antecedents=["C"], consequent="D", consequent_polarity=True),
    ]
    res = verify_nyaya_z3(premises, warrants, ("D", True))
    assert res.entails_target is True
    assert res.hetvabhasa_flags == []
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.SUPPORTED


def test_sadhyasama_unproved_unverified_pratyaksha() -> None:
    premises = [
        _grounded_premise(
            "p1",
            "smoke",
            True,
            pramana=PramanaType.PRATYAKSHA_DIRECT,
            pratyaksha_verified=False,
            verbatim_quote="hallucinated quote",
        )
    ]
    warrants = [
        UniversalWarrant(id="w1", antecedents=["smoke"], consequent="fire", consequent_polarity=True)
    ]
    res = verify_nyaya_z3(premises, warrants, ("fire", True))
    assert res.entails_target is False
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in res.hetvabhasa_flags

    decision = decide_verdict(nyaya_result=res, model_confidence=0.99)
    assert decision.verdict == VerdictState.INSUFFICIENT_ABSTAIN
    assert decision.abstained is True


def test_sadhyasama_unproved_ungrounded_anumana_assumption() -> None:
    premises = [
        _grounded_premise(
            "p1",
            "unverified_assumption",
            True,
            pramana=PramanaType.ANUMANA_INFERRED,
            pratyaksha_verified=None,
            verbatim_quote=None,
        )
    ]
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["unverified_assumption"],
            consequent="conclusion",
            consequent_polarity=True,
        )
    ]
    res = verify_nyaya_z3(premises, warrants, ("conclusion", True))
    assert res.entails_target is False
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in res.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.INSUFFICIENT_ABSTAIN


def test_prakaranasama_circular_direct_and_multihop() -> None:
    # Direct self-loop: fire => fire
    res_direct = verify_nyaya_z3(
        [],
        [UniversalWarrant(id="w_self", antecedents=["fire"], consequent="fire", consequent_polarity=True)],
        ("fire", True),
    )
    assert HetvabhasaFlag.PRAKARANASAMA_CIRCULAR in res_direct.hetvabhasa_flags
    assert res_direct.entails_target is False
    assert decide_verdict(nyaya_result=res_direct).verdict == VerdictState.INSUFFICIENT_ABSTAIN

    # Multi-hop cycle: A -> B -> C -> A
    warrants_cycle = [
        UniversalWarrant(id="w1", antecedents=["B"], consequent="A", consequent_polarity=True),
        UniversalWarrant(id="w2", antecedents=["C"], consequent="B", consequent_polarity=True),
        UniversalWarrant(id="w3", antecedents=["A"], consequent="C", consequent_polarity=True),
    ]
    res_cycle = verify_nyaya_z3([], warrants_cycle, ("A", True))
    assert HetvabhasaFlag.PRAKARANASAMA_CIRCULAR in res_cycle.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res_cycle).verdict == VerdictState.INSUFFICIENT_ABSTAIN


def test_viruddha_contradictory_yields_refuted() -> None:
    premises = [_grounded_premise("p1", "subzero_ice", True)]
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["subzero_ice"],
            consequent="boiling_water",
            consequent_polarity=False,
        )
    ]
    res = verify_nyaya_z3(premises, warrants, ("boiling_water", True))
    assert res.entails_target is False
    assert res.entails_negation is True
    assert res.hetvabhasa_flags == [HetvabhasaFlag.VIRUDDHA_CONTRADICTORY]

    decision = decide_verdict(nyaya_result=res, model_confidence=0.96, confidence_threshold=0.95)
    assert decision.verdict == VerdictState.REFUTED
    assert decision.abstained is False


def test_savyabhichara_erratic_affirming_consequent() -> None:
    # rain -> wet_ground; observe wet_ground; attempt to infer rain (wet_ground AND ~rain is SAT)
    premises = [_grounded_premise("p1", "wet_ground", True)]
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["rain"],
            consequent="wet_ground",
            consequent_polarity=True,
        )
    ]
    res = verify_nyaya_z3(premises, warrants, ("rain", True))
    assert res.entails_target is False
    assert HetvabhasaFlag.SAVYABHICHARA_ERRATIC in res.hetvabhasa_flags
    assert res.z3_model_counterexample is not None
    assert res.z3_model_counterexample["wet_ground"] is True
    assert res.z3_model_counterexample["rain"] is False
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.INSUFFICIENT_ABSTAIN


def test_savyabhichara_erratic_counterexample_and_upadhi() -> None:
    # Counterexample falsifies universal warrant: has_wings -> can_fly (penguin counterexample)
    premises = [_grounded_premise("p1", "has_wings", True)]
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["has_wings"],
            consequent="can_fly",
            consequent_polarity=True,
        )
    ]
    res_ce = verify_nyaya_z3(
        premises,
        warrants,
        ("can_fly", True),
        counterexample_observations=[{"has_wings": True, "can_fly": False}],
    )
    assert res_ce.entails_target is False
    assert HetvabhasaFlag.SAVYABHICHARA_ERRATIC in res_ce.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res_ce).verdict == VerdictState.INSUFFICIENT_ABSTAIN

    # Unmet required condition (Upadhi)
    warrant_cond = [
        UniversalWarrant(
            id="w_upadhi",
            antecedents=["smoke"],
            consequent="fire",
            consequent_polarity=True,
            required_conditions=["combustion_source"],
        )
    ]
    res_upadhi = verify_nyaya_z3(
        [_grounded_premise("p_smoke", "smoke", True)],
        warrant_cond,
        ("fire", True),
        query_scope=SyadvadaScope(domain="physics", conditions=frozenset()),
    )
    assert res_upadhi.entails_target is False
    assert HetvabhasaFlag.SAVYABHICHARA_ERRATIC in res_upadhi.hetvabhasa_flags


def test_kalaatita_mistimed_expired_revoked_and_standing_policy() -> None:
    warrants = [
        UniversalWarrant(
            id="w1",
            antecedents=["legacy_token_valid"],
            consequent="allow_login",
            consequent_polarity=True,
        )
    ]
    # 1. Explicit effective_until < query_epoch -> KALAATITA_MISTIMED
    p_expired = _grounded_premise(
        "p_old",
        "legacy_token_valid",
        True,
        temporal_epoch=2020,
        effective_until=2020,
    )
    res = verify_nyaya_z3(
        [p_expired],
        warrants,
        ("allow_login", True),
        query_scope=SyadvadaScope(domain="security", temporal_epoch=2026),
    )
    assert res.entails_target is False
    assert HetvabhasaFlag.KALAATITA_MISTIMED in res.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.INSUFFICIENT_ABSTAIN

    # 2. Explicitly revoked premise -> KALAATITA_MISTIMED
    p_revoked = _grounded_premise(
        "p_rev", "legacy_token_valid", True, temporal_epoch=2025, revoked=True
    )
    res_rev = verify_nyaya_z3(
        [p_revoked],
        warrants,
        ("allow_login", True),
        query_scope=SyadvadaScope(domain="security", temporal_epoch=2026),
    )
    assert res_rev.entails_target is False
    assert HetvabhasaFlag.KALAATITA_MISTIMED in res_rev.hetvabhasa_flags

    # 3. Standing older policy (temporal_epoch=2023, effective_until=None, revoked=False)
    #    is NOT expired merely because 2023 < 2026!
    p_standing = _grounded_premise("p_2023", "legacy_token_valid", True, temporal_epoch=2023)
    res_standing = verify_nyaya_z3(
        [p_standing],
        warrants,
        ("allow_login", True),
        query_scope=SyadvadaScope(domain="security", temporal_epoch=2026),
    )
    assert res_standing.entails_target is True
    assert HetvabhasaFlag.KALAATITA_MISTIMED not in res_standing.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res_standing).verdict == VerdictState.SUPPORTED

    # 4. Newer timestamp alone WITHOUT supersedes_premise_ids must NOT implicitly invalidate older policy
    p_newer_unlinked = _grounded_premise(
        "p_2026_other", "legacy_token_valid", True, temporal_epoch=2026
    )
    res_coexist = verify_nyaya_z3(
        [p_standing, p_newer_unlinked],
        warrants,
        ("allow_login", True),
        query_scope=SyadvadaScope(domain="security", temporal_epoch=2026),
    )
    assert res_coexist.entails_target is True
    assert HetvabhasaFlag.KALAATITA_MISTIMED not in res_coexist.hetvabhasa_flags

    # 5. Explicit supersedes_premise_ids DOES trigger KALAATITA_MISTIMED on superseded premise
    p_superseder = _grounded_premise(
        "p_2026_rev",
        "modern_policy_notice",
        True,
        temporal_epoch=2026,
        supersedes_premise_ids=["p_2023"],
    )
    res_sup = verify_nyaya_z3(
        [p_standing, p_superseder],
        warrants,
        ("allow_login", True),
        query_scope=SyadvadaScope(domain="security", temporal_epoch=2026),
    )
    assert res_sup.entails_target is False
    assert HetvabhasaFlag.KALAATITA_MISTIMED in res_sup.hetvabhasa_flags
    assert any(
        d.flag == HetvabhasaFlag.KALAATITA_MISTIMED
        and d.approximation_level == "structural_approximation"
        for d in res_sup.diagnostic_metadata
    )


def test_fail_closed_grounding_rejects_unverified_none_even_with_quote() -> None:
    """Premise with pratyaksha_verified=None and non-empty quote MUST fail closed."""
    p_unchecked = _grounded_premise(
        "p_unchecked",
        "smoke",
        True,
        pramana=PramanaType.PRATYAKSHA_DIRECT,
        pratyaksha_verified=None,
        verbatim_quote="Dense smoke rises from the hill.",
    )
    res = verify_nyaya_z3(
        [p_unchecked],
        [UniversalWarrant(id="w1", antecedents=["smoke"], consequent="fire", consequent_polarity=True)],
        ("fire", True),
    )
    assert res.entails_target is False
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in res.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.INSUFFICIENT_ABSTAIN


def test_abstention_confidence_threshold_gate() -> None:
    premises = [_grounded_premise("p1", "smoke", True)]
    warrants = [
        UniversalWarrant(id="w1", antecedents=["smoke"], consequent="fire", consequent_polarity=True)
    ]
    res = verify_nyaya_z3(premises, warrants, ("fire", True))
    assert res.entails_target is True

    decision = decide_verdict(nyaya_result=res, model_confidence=0.80, confidence_threshold=0.95)
    assert decision.verdict == VerdictState.INSUFFICIENT_ABSTAIN
    assert decision.abstained is True


def test_unquoted_shabda_axiom_escape_hatch_is_blocked() -> None:
    premises = [
        _grounded_premise(
            "p_smuggled",
            "student_scored_above_90",
            True,
            pramana=PramanaType.SHABDA_AXIOM,
            pratyaksha_verified=False,
            verbatim_quote=None,
        )
    ]
    res = verify_nyaya_z3(premises, [], ("student_scored_above_90", True))
    assert res.entails_target is False
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in res.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.INSUFFICIENT_ABSTAIN


def test_acyclic_first_prakaranasama_ignores_redundant_self_loop_when_grounded() -> None:
    # Grounded premise directly proves target; redundant P -> P warrant should NOT block proof
    premises = [_grounded_premise("p1", "authorized", True)]
    warrants = [
        UniversalWarrant(
            id="w_redundant",
            antecedents=["authorized"],
            consequent="authorized",
            consequent_polarity=True,
        )
    ]
    res = verify_nyaya_z3(premises, warrants, ("authorized", True))
    assert res.entails_target is True
    assert res.tarka_counterfactual_refuted is True
    assert HetvabhasaFlag.PRAKARANASAMA_CIRCULAR not in res.hetvabhasa_flags
    assert decide_verdict(nyaya_result=res).verdict == VerdictState.SUPPORTED
