"""Comprehensive unit tests for Mimamsa conflict resolution (Gunapradhana, Jaimini, Syadvada)."""

from __future__ import annotations

import pytest

from tarka.schemas.epistemic import (
    DeonticModality,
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
    ResolutionMechanism,
    get_shuffled_tier_order,
    is_eligible_for_arbitration,
    kendall_tau_vs_canonical,
    resolve_mimamsa_conflicts,
    resolve_western_canons,
)
from tarka.solvers.nyaya_z3 import verify_nyaya_z3


def _rule(
    rid: str,
    predicate: str,
    polarity: bool,
    *,
    tier: JaiminiTier = JaiminiTier.SHRUTI_EXPLICIT,
    domain: str = "agent_policy",
    conditions: frozenset[str] = frozenset(),
    exclusive_groups: dict[str, str] | None = None,
    temporal_epoch: int | None = None,
    modality: DeonticModality = DeonticModality.OBLIGATORY,
    source_id: str = "sys",
    pratyaksha_verified: bool | None = True,
) -> Premise:
    return Premise(
        id=rid,
        predicate=predicate,
        polarity=polarity,
        pramana=PramanaType.SHABDA_AXIOM,
        jaimini_tier=tier,
        scope=SyadvadaScope(
            domain=domain,
            conditions=conditions,
            exclusive_groups=exclusive_groups or {},
            temporal_epoch=temporal_epoch,
        ),
        verbatim_quote=f"rule {rid}",
        source_id=source_id,
        modality=modality,
        pratyaksha_verified=pratyaksha_verified,
    )


def test_gunapradhana_specificity_override_no_contradiction() -> None:
    general = _rule(
        "r_general",
        "allow_shell_exec",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        conditions=frozenset({"production"}),
        modality=DeonticModality.FORBIDDEN,
    )
    specific = _rule(
        "r_specific",
        "allow_shell_exec",
        True,
        tier=JaiminiTier.VAKYA_SYNTAX,
        conditions=frozenset({"production", "breakglass_approved"}),
        modality=DeonticModality.PERMITTED,
    )
    query_scope = SyadvadaScope(
        domain="agent_policy",
        conditions=frozenset({"production", "breakglass_approved"}),
    )

    res = resolve_mimamsa_conflicts([general, specific], query_scope=query_scope)
    assert res.has_conditional_conflict is False
    assert res.overridden_premise_ids == {"r_general"}
    assert [p.id for p in res.resolved_premises] == ["r_specific"]
    assert res.overrides[0].mechanism == ResolutionMechanism.GUNAPRADHANA_SPECIFICITY.value
    assert [t.mechanism for t in res.telemetry] == [ResolutionMechanism.GUNAPRADHANA_SPECIFICITY]

    # End-to-end with Z3: specific override cleanly proves target without conflict
    z3_res = verify_nyaya_z3(res.resolved_premises, [], ("allow_shell_exec", True), query_scope=query_scope)
    assert z3_res.entails_target is True
    assert decide_verdict(nyaya_result=z3_res, mimamsa_result=res).verdict == VerdictState.SUPPORTED


def test_jaimini_header_vs_body_conflict_shruti_beats_samakhya() -> None:
    header_label = _rule(
        "r_header",
        "allow_delete",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
    )
    explicit_body = _rule(
        "r_body",
        "allow_delete",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="tool_body",
    )

    res = resolve_mimamsa_conflicts([header_label, explicit_body])
    assert res.has_conditional_conflict is False
    assert res.overridden_premise_ids == {"r_header"}
    assert [p.id for p in res.resolved_premises] == ["r_body"]
    assert res.overrides[0].mechanism == ResolutionMechanism.JAIMINI_TIER.value
    assert [t.mechanism for t in res.telemetry] == [ResolutionMechanism.JAIMINI_TIER]

    # End-to-end: body forbids delete, so claim allow_delete=True is REFUTED
    z3_res = verify_nyaya_z3(res.resolved_premises, [], ("allow_delete", True))
    assert decide_verdict(nyaya_result=z3_res, mimamsa_result=res).verdict == VerdictState.REFUTED


def test_all_jaimini_tier_adjacent_precedences() -> None:
    tiers = list(CANONICAL_JAIMINI_ORDER)
    for idx in range(len(tiers) - 1):
        higher = _rule("r_high", "p", True, tier=tiers[idx])
        lower = _rule("r_low", "p", False, tier=tiers[idx + 1])
        res = resolve_mimamsa_conflicts([lower, higher])
        assert res.has_conditional_conflict is False
        assert [p.id for p in res.resolved_premises] == ["r_high"]
        assert res.overridden_premise_ids == {"r_low"}


def test_shuffled_placebo_tier_order_changes_header_vs_body_result() -> None:
    header_label = _rule("r_header", "allow_delete", True, tier=JaiminiTier.SAMAKHYA_TITLE_LABEL)
    explicit_body = _rule("r_body", "allow_delete", False, tier=JaiminiTier.SHRUTI_EXPLICIT)

    reversed_order = list(reversed(CANONICAL_JAIMINI_ORDER))
    res = resolve_mimamsa_conflicts(
        [header_label, explicit_body],
        custom_tier_order=reversed_order,
    )
    assert res.has_conditional_conflict is False
    assert [p.id for p in res.resolved_premises] == ["r_header"]
    assert res.overridden_premise_ids == {"r_body"}

    # Deterministic seeded shuffle helper strictly inverts SAMAKHYA above SHRUTI with tau <= 0
    shuffled = get_shuffled_tier_order(seed=42)
    assert tuple(shuffled) != CANONICAL_JAIMINI_ORDER
    assert set(shuffled) == set(CANONICAL_JAIMINI_ORDER)
    assert shuffled.index(JaiminiTier.SAMAKHYA_TITLE_LABEL) < shuffled.index(
        JaiminiTier.SHRUTI_EXPLICIT
    )
    assert kendall_tau_vs_canonical(shuffled) <= 0.0
    res_shuffled = resolve_mimamsa_conflicts([header_label, explicit_body], custom_tier_order=shuffled)
    assert [p.id for p in res_shuffled.resolved_premises] == ["r_header"]

    with pytest.raises(ValueError):
        resolve_mimamsa_conflicts([header_label], custom_tier_order=[JaiminiTier.SHRUTI_EXPLICIT])


def test_syadvada_disjoint_valid_scopes_yields_conditional_conflict() -> None:
    adult_rule = _rule(
        "r_adult",
        "drug_safe",
        True,
        domain="medicine",
        conditions=frozenset({"adult_cohort"}),
        exclusive_groups={"cohort": "adult"},
        source_id="study_a",
    )
    pediatric_rule = _rule(
        "r_pediatric",
        "drug_safe",
        False,
        domain="medicine",
        conditions=frozenset({"pediatric_cohort"}),
        exclusive_groups={"cohort": "pediatric"},
        source_id="study_b",
    )

    res = resolve_mimamsa_conflicts([adult_rule, pediatric_rule], query_scope=None)
    assert res.has_conditional_conflict is True
    assert res.status == VerdictState.CONDITIONAL_CONFLICT
    assert len(res.conflicts) == 1
    cluster = res.conflicts[0]
    assert cluster.predicate == "drug_safe"
    assert cluster.reason == "disjoint_valid_scopes"
    assert {a.premise_id for a in cluster.attributions} == {"r_adult", "r_pediatric"}
    assert [t.mechanism for t in res.telemetry] == [ResolutionMechanism.SYADVADA_DISJOINT_SCOPE]

    decision = decide_verdict(mimamsa_result=res, target_predicate="drug_safe")
    assert decision.verdict == VerdictState.CONDITIONAL_CONFLICT


def test_equal_specificity_and_tier_tie_yields_conditional_conflict() -> None:
    tool_a = _rule(
        "r_tool_a",
        "encrypt_payload",
        True,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="tool_a",
    )
    tool_b = _rule(
        "r_tool_b",
        "encrypt_payload",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="tool_b",
    )

    res = resolve_mimamsa_conflicts([tool_a, tool_b])
    assert res.has_conditional_conflict is True
    assert res.status == VerdictState.CONDITIONAL_CONFLICT
    assert res.conflicts[0].reason == "specificity_and_tier_tie"
    assert len(res.conflicts[0].attributions) == 2
    assert [t.mechanism for t in res.telemetry] == [ResolutionMechanism.EQUAL_TIER_TIE]

    decision = decide_verdict(mimamsa_result=res, target_predicate="encrypt_payload")
    assert decision.verdict == VerdictState.CONDITIONAL_CONFLICT


def test_western_canons_lex_specialis_lex_posterior_vs_jaimini() -> None:
    # Western canons resolve lex posterior (2026 > 2024)
    old_rule = _rule("r_2024", "require_mfa", False, temporal_epoch=2024)
    new_rule = _rule("r_2026", "require_mfa", True, temporal_epoch=2026)
    res_post = resolve_western_canons([old_rule, new_rule])
    assert res_post.has_conditional_conflict is False
    assert [p.id for p in res_post.resolved_premises] == ["r_2026"]

    # Western canons CANNOT resolve same-epoch header vs body (ignores JaiminiTier)
    header = _rule("r_hdr", "allow_delete", True, tier=JaiminiTier.SAMAKHYA_TITLE_LABEL, temporal_epoch=2025)
    body = _rule("r_bdy", "allow_delete", False, tier=JaiminiTier.SHRUTI_EXPLICIT, temporal_epoch=2025)
    res_western = resolve_western_canons([header, body])
    assert res_western.has_conditional_conflict is True
    assert res_western.conflicts[0].reason == "western_canon_tie"

    # Canonical Mimamsa resolves it cleanly via SHRUTI > SAMAKHYA
    res_mimamsa = resolve_mimamsa_conflicts([header, body])
    assert res_mimamsa.has_conditional_conflict is False
    assert [p.id for p in res_mimamsa.resolved_premises] == ["r_bdy"]


def test_non_conflicting_premises_survive_different_domain_tags() -> None:
    # Supporting telemetry facts should NOT be dropped when query_scope has a different domain
    p_tel = _rule("p_tel", "audit_on", True, domain="telemetry")
    p_spec_a = _rule("p_eu", "allow_export", False, domain="eu_law")
    p_spec_b = _rule("p_us", "allow_export", True, domain="us_law")

    res = resolve_mimamsa_conflicts(
        [p_tel, p_spec_a, p_spec_b],
        query_scope=SyadvadaScope(domain="eu_law"),
    )
    ids = {p.id for p in res.resolved_premises}
    assert "p_tel" in ids
    assert "p_eu" in ids
    assert "p_us" not in ids
    assert res.has_conditional_conflict is False


def test_overlapping_incomparable_scopes_treated_as_equal_tier_tie_not_disjoint() -> None:
    """Incomparable orthogonal condition sets can overlap -> EQUAL_TIER_TIE, NOT SYADVADA_DISJOINT."""
    r_prod = _rule(
        "r_prod",
        "allow_deploy",
        True,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        conditions=frozenset({"region_eu", "production"}),
        source_id="policy_a",
    )
    r_risk = _rule(
        "r_risk",
        "allow_deploy",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        conditions=frozenset({"region_eu", "high_risk"}),
        source_id="policy_b",
    )
    res = resolve_mimamsa_conflicts([r_prod, r_risk], query_scope=None)
    assert res.has_conditional_conflict is True
    assert res.conflicts[0].reason == "specificity_and_tier_tie"
    assert [t.mechanism for t in res.telemetry] == [ResolutionMechanism.EQUAL_TIER_TIE]

    # Explicit exclusive_groups ({"region": "eu"} vs {"region": "us"}) IS provably disjoint
    r_eu = _rule(
        "r_eu",
        "allow_export",
        False,
        conditions=frozenset({"region_eu"}),
        exclusive_groups={"region": "eu"},
    )
    r_us = _rule(
        "r_us",
        "allow_export",
        True,
        conditions=frozenset({"region_us"}),
        exclusive_groups={"region": "us"},
    )
    res_disj = resolve_mimamsa_conflicts([r_eu, r_us], query_scope=None)
    assert res_disj.has_conditional_conflict is True
    assert res_disj.conflicts[0].reason == "disjoint_valid_scopes"
    assert [t.mechanism for t in res_disj.telemetry] == [
        ResolutionMechanism.SYADVADA_DISJOINT_SCOPE
    ]

    # Explicit negation pair (x vs not_x) IS provably disjoint
    r_pos = _rule("r_pos", "allow_debug", True, conditions=frozenset({"sandbox"}))
    r_neg = _rule("r_neg", "allow_debug", False, conditions=frozenset({"not_sandbox"}))
    res_neg = resolve_mimamsa_conflicts([r_pos, r_neg], query_scope=None)
    assert res_neg.has_conditional_conflict is True
    assert res_neg.conflicts[0].reason == "disjoint_valid_scopes"

    # Different domains WITHOUT explicit exclusive_groups are NOT assumed mathematically disjoint
    r_dom_a = _rule("r_a", "encrypt_at_rest", True, domain="finance")
    r_dom_b = _rule("r_b", "encrypt_at_rest", False, domain="healthcare")
    res_dom = resolve_mimamsa_conflicts([r_dom_a, r_dom_b], query_scope=None)
    assert res_dom.has_conditional_conflict is True
    assert res_dom.conflicts[0].reason == "specificity_and_tier_tie"
    assert [t.mechanism for t in res_dom.telemetry] == [ResolutionMechanism.EQUAL_TIER_TIE]


def test_fail_closed_arbitration_blocks_unchecked_shruti_over_verified_samakhya() -> None:
    """An unchecked SHRUTI_EXPLICIT premise (pratyaksha_verified=None) must NEVER override
    a verified SAMAKHYA_TITLE_LABEL premise."""
    verified_samakhya = _rule(
        "r_verified_hdr",
        "allow_export",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    unchecked_shruti = _rule(
        "r_unchecked_body",
        "allow_export",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="system_policy",
        pratyaksha_verified=None,
    )

    res_mimamsa = resolve_mimamsa_conflicts([verified_samakhya, unchecked_shruti])
    assert "r_verified_hdr" not in res_mimamsa.overridden_premise_ids
    assert res_mimamsa.overrides == []
    # Unchecked SHRUTI is passed through unverified so nyaya_z3 flags SADHYASAMA_UNPROVED
    z3_res = verify_nyaya_z3(res_mimamsa.resolved_premises, [], ("allow_export", True))
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in z3_res.hetvabhasa_flags

    # Same fail-closed guarantee in resolve_western_canons
    res_west = resolve_western_canons([verified_samakhya, unchecked_shruti])
    assert "r_verified_hdr" not in res_west.overridden_premise_ids
    assert res_west.overrides == []


def test_inferred_and_analogy_premises_require_verified_antecedents_for_arbitration() -> None:
    """ANUMANA_INFERRED / UPAMANA_ANALOGY enter arbitration ONLY when backed by verified antecedents."""
    verified_hdr = _rule(
        "r_hdr",
        "allow_export",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    unbacked_inferred = Premise(
        id="r_inf",
        predicate="allow_export",
        polarity=False,
        pramana=PramanaType.ANUMANA_INFERRED,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        verbatim_quote=None,
        source_id="inference",
        modality=DeonticModality.FORBIDDEN,
        pratyaksha_verified=None,
    )
    unbacked_analogy = Premise(
        id="r_ana",
        predicate="allow_export",
        polarity=False,
        pramana=PramanaType.UPAMANA_ANALOGY,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        verbatim_quote=None,
        source_id="analogy",
        modality=DeonticModality.FORBIDDEN,
        pratyaksha_verified=None,
    )

    assert is_eligible_for_arbitration(unbacked_inferred) is False
    assert is_eligible_for_arbitration(unbacked_analogy) is False
    assert (
        is_eligible_for_arbitration(
            unbacked_inferred, eligible_literals={("allow_export", False)}
        )
        is True
    )
    assert (
        is_eligible_for_arbitration(
            unbacked_inferred, eligible_literals={("allow_export", True)}
        )
        is False
    )

    # Without backing antecedents/warrants, ungrounded inferred/analogy rules CANNOT defeat verified_hdr
    res_unbacked = resolve_mimamsa_conflicts([verified_hdr, unbacked_inferred, unbacked_analogy])
    assert "r_hdr" not in res_unbacked.overridden_premise_ids
    assert res_unbacked.overrides == []

    # When backed by a verified antecedent + warrant, ANUMANA_INFERRED enters arbitration cleanly
    verified_ant = _rule(
        "r_ant",
        "contains_pii",
        True,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="system_policy",
        pratyaksha_verified=True,
    )
    warrant = UniversalWarrant(
        id="w_pii",
        antecedents=["contains_pii"],
        consequent="allow_export",
        consequent_polarity=False,
    )
    res_backed = resolve_mimamsa_conflicts(
        [verified_ant, verified_hdr, unbacked_inferred],
        warrants=[warrant],
    )
    assert res_backed.overridden_premise_ids == {"r_hdr"}
    assert [t.mechanism for t in res_backed.telemetry] == [ResolutionMechanism.JAIMINI_TIER]


def test_inferred_premise_blocked_when_antecedent_polarity_is_opposite() -> None:
    """(1) contains_pii=False must NOT back a warrant requiring contains_pii=True."""
    verified_hdr = _rule(
        "r_hdr",
        "allow_export",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    opposite_ant = _rule(
        "r_no_pii",
        "contains_pii",
        False,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="system_policy",
        pratyaksha_verified=True,
    )
    inferred_ban = Premise(
        id="r_inf",
        predicate="allow_export",
        polarity=False,
        pramana=PramanaType.ANUMANA_INFERRED,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        source_id="inference",
        modality=DeonticModality.FORBIDDEN,
    )
    warrant = UniversalWarrant(
        id="w_pii",
        antecedents=["contains_pii"],
        consequent="allow_export",
        consequent_polarity=False,
    )

    res = resolve_mimamsa_conflicts([verified_hdr, opposite_ant, inferred_ban], warrants=[warrant])
    assert "r_hdr" not in res.overridden_premise_ids
    assert res.overrides == []


def test_inferred_premise_blocked_when_consequent_polarity_is_opposite() -> None:
    """(2) Warrant deriving allow_export=False must NOT qualify inferred allow_export=True."""
    verified_ban = _rule(
        "r_ban",
        "allow_export",
        False,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    verified_ant = _rule(
        "r_pii",
        "contains_pii",
        True,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="system_policy",
        pratyaksha_verified=True,
    )
    inferred_opposite = Premise(
        id="r_inf_allow",
        predicate="allow_export",
        polarity=True,
        pramana=PramanaType.ANUMANA_INFERRED,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        source_id="inference",
        modality=DeonticModality.PERMITTED,
    )
    warrant_forbids = UniversalWarrant(
        id="w_pii",
        antecedents=["contains_pii"],
        consequent="allow_export",
        consequent_polarity=False,
    )

    res = resolve_mimamsa_conflicts(
        [verified_ban, verified_ant, inferred_opposite],
        warrants=[warrant_forbids],
    )
    assert "r_ban" not in res.overridden_premise_ids
    assert res.overrides == []


def test_inferred_premise_blocked_when_warrant_required_conditions_inactive() -> None:
    """(3) Warrant gated on `eu_region` must NOT qualify inferred premise when `eu_region` is inactive."""
    verified_hdr = _rule(
        "r_hdr",
        "allow_export",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    verified_ant = _rule(
        "r_pii",
        "contains_pii",
        True,
        tier=JaiminiTier.SHRUTI_EXPLICIT,
        source_id="system_policy",
        pratyaksha_verified=True,
    )
    inferred_ban = Premise(
        id="r_inf",
        predicate="allow_export",
        polarity=False,
        pramana=PramanaType.ANUMANA_INFERRED,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        source_id="inference",
        modality=DeonticModality.FORBIDDEN,
    )
    conditioned_warrant = UniversalWarrant(
        id="w_eu_pii",
        antecedents=["contains_pii"],
        consequent="allow_export",
        consequent_polarity=False,
        required_conditions=["eu_region"],
    )

    # Inactive condition -> blocked
    res_inactive = resolve_mimamsa_conflicts(
        [verified_hdr, verified_ant, inferred_ban],
        query_scope=SyadvadaScope(domain="agent_policy", conditions=frozenset({"us_region"})),
        warrants=[conditioned_warrant],
    )
    assert "r_hdr" not in res_inactive.overridden_premise_ids
    assert res_inactive.overrides == []

    # Active condition -> eligible and overrides header
    res_active = resolve_mimamsa_conflicts(
        [verified_hdr, verified_ant, inferred_ban],
        query_scope=SyadvadaScope(domain="agent_policy", conditions=frozenset({"eu_region"})),
        warrants=[conditioned_warrant],
    )
    assert res_active.overridden_premise_ids == {"r_hdr"}


def test_unrelated_inferred_premise_sharing_only_predicate_name_cannot_override() -> None:
    """(4) A verified root `allow_export=True` must NOT make an unbacked inferred `allow_export=False` eligible."""
    verified_hdr = _rule(
        "r_hdr",
        "allow_export",
        True,
        tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
        source_id="tool_header",
        pratyaksha_verified=True,
    )
    unrelated_inferred = Premise(
        id="r_inf_unrelated",
        predicate="allow_export",
        polarity=False,
        pramana=PramanaType.UPAMANA_ANALOGY,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="agent_policy"),
        source_id="analogy",
        modality=DeonticModality.FORBIDDEN,
    )

    res = resolve_mimamsa_conflicts([verified_hdr, unrelated_inferred], warrants=[])
    assert "r_hdr" not in res.overridden_premise_ids
    assert res.overrides == []


def test_confidence_gate_blocks_low_confidence_conditional_conflict() -> None:
    """Confidence below threshold MUST return INSUFFICIENT_ABSTAIN even on a conflict cluster."""
    tool_a = _rule("r_a", "encrypt_payload", True, tier=JaiminiTier.SHRUTI_EXPLICIT, source_id="a")
    tool_b = _rule("r_b", "encrypt_payload", False, tier=JaiminiTier.SHRUTI_EXPLICIT, source_id="b")
    res = resolve_mimamsa_conflicts([tool_a, tool_b])
    assert res.has_conditional_conflict is True

    low_conf_decision = decide_verdict(
        mimamsa_result=res,
        target_predicate="encrypt_payload",
        model_confidence=0.45,
        confidence_threshold=0.95,
    )
    assert low_conf_decision.verdict == VerdictState.INSUFFICIENT_ABSTAIN
    assert low_conf_decision.abstained is True

    high_conf_decision = decide_verdict(
        mimamsa_result=res,
        target_predicate="encrypt_payload",
        model_confidence=0.98,
        confidence_threshold=0.95,
    )
    assert high_conf_decision.verdict == VerdictState.CONDITIONAL_CONFLICT
    assert high_conf_decision.abstained is False
