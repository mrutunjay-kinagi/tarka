"""Unit tests for strict Pydantic v2 epistemic schemas and Pratyaksha verifier."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tarka.arms.runners import canonicalize_stage1_extraction
from tarka.extractors.pratyaksha_check import (
    verify_premises_pratyaksha,
    verify_quote_in_source,
)
from tarka.schemas.epistemic import (
    CoTVerdictOutput,
    DeonticModality,
    EpistemicExtraction,
    GenericGraphOutput,
    HetvabhasaFlag,
    JaiminiTier,
    LiteralRef,
    PramanaType,
    Premise,
    Stage1EpistemicExtraction,
    SyadvadaScope,
    TypedWarrant,
    UniversalWarrant,
    VerdictState,
)


def test_jaimini_tier_numeric_precedence() -> None:
    assert int(JaiminiTier.SHRUTI_EXPLICIT) == 1
    assert int(JaiminiTier.LINGA_IMPLICATION) == 2
    assert int(JaiminiTier.VAKYA_SYNTAX) == 3
    assert int(JaiminiTier.PRAKARANA_CONTEXT) == 4
    assert int(JaiminiTier.STHANA_POSITION) == 5
    assert int(JaiminiTier.SAMAKHYA_TITLE_LABEL) == 6
    assert JaiminiTier.SHRUTI_EXPLICIT < JaiminiTier.SAMAKHYA_TITLE_LABEL


def test_strict_schema_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        SyadvadaScope(domain="science", conditions=frozenset({"adult"}), unexpected=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        CoTVerdictOutput(
            reasoning="ok",
            verdict=VerdictState.SUPPORTED,
            confidence=1.5,  # out of bounds
        )


def test_epistemic_extraction_json_roundtrip() -> None:
    extraction = EpistemicExtraction(
        target_predicate="fire_present",
        target_polarity=True,
        query_scope=SyadvadaScope(
            domain="physics",
            conditions=frozenset({"hill", "dry_air"}),
            temporal_epoch=2025,
            authority_rank=1,
        ),
        premises=[
            Premise(
                id="p1",
                predicate="smoke_present",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="physics", conditions=frozenset({"hill"})),
                verbatim_quote="There is smoke on the hill.",
                source_id="doc1",
                modality=DeonticModality.FACTUAL_CLAIM,
            )
        ],
        warrants=[
            UniversalWarrant(
                id="w1",
                antecedents=["smoke_present"],
                consequent="fire_present",
                consequent_polarity=True,
                required_conditions=["hill"],
                drshtanta_example="kitchen hearth",
            )
        ],
        model_confidence=0.96,
    )
    raw_json = extraction.model_dump_json()
    restored = EpistemicExtraction.model_validate_json(raw_json)
    assert restored == extraction
    assert restored.query_scope.conditions == frozenset({"hill", "dry_air"})


def test_generic_graph_schema_strictness() -> None:
    parsed = GenericGraphOutput.model_validate(
        {
            "evidence_items": [
                {
                    "claim_text": "Aspirin reduces fever",
                    "stance": "supporting",
                    "source_id": "abs1",
                    "quote": "Aspirin significantly reduced fever.",
                }
            ],
            "verdict": "SUPPORTED",
            "confidence": 0.9,
        }
    )
    assert parsed.verdict == VerdictState.SUPPORTED


def test_pratyaksha_check_exact_normalized_and_hallucinated() -> None:
    sources = {
        "doc1": "Section 4: The API MUST reject unauthenticated requests with HTTP 401.",
    }
    ok_exact, mode_exact = verify_quote_in_source(
        "The API MUST reject unauthenticated requests", sources["doc1"]
    )
    assert ok_exact is True
    assert mode_exact == "exact"

    ok_norm, mode_norm = verify_quote_in_source(
        "the api   must reject unauthenticated requests with http 401", sources["doc1"]
    )
    assert ok_norm is True
    assert mode_norm in {"normalized_ws", "normalized_tokens"}

    ok_bad, mode_bad = verify_quote_in_source(
        "The API allows anonymous admin writes by default", sources["doc1"]
    )
    assert ok_bad is False
    assert mode_bad == "mismatch"


def test_verify_premises_pratyaksha_flags_and_downgrades() -> None:
    sources = {
        "s1": "Clinical trial showed no reduction in mortality at 28 days.",
        "system": "Baseline rule: all clinical claims require primary trial evidence.",
    }
    p_valid = Premise(
        id="p1",
        predicate="mortality_reduced",
        polarity=False,
        pramana=PramanaType.PRATYAKSHA_DIRECT,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="medicine"),
        verbatim_quote="no reduction in mortality at 28 days",
        source_id="s1",
    )
    p_hallucinated = Premise(
        id="p2",
        predicate="survival_doubled",
        polarity=True,
        pramana=PramanaType.PRATYAKSHA_DIRECT,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="medicine"),
        verbatim_quote="patients doubled their survival rate",
        source_id="s1",
    )
    p_axiom_verified = Premise(
        id="p3",
        predicate="baseline_rule",
        polarity=True,
        pramana=PramanaType.SHABDA_AXIOM,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="medicine"),
        verbatim_quote="all clinical claims require primary trial evidence",
        source_id="system",
    )
    p_axiom_unquoted = Premise(
        id="p4",
        predicate="smuggled_claim",
        polarity=True,
        pramana=PramanaType.SHABDA_AXIOM,
        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
        scope=SyadvadaScope(domain="medicine"),
        verbatim_quote=None,
        source_id="system",
    )

    report = verify_premises_pratyaksha(
        [p_valid, p_hallucinated, p_axiom_verified, p_axiom_unquoted],
        sources,
        downgrade_unverified=True,
    )
    assert report.all_verified is False
    assert report.failed_premise_ids == ["p2", "p4"]
    assert HetvabhasaFlag.SADHYASAMA_UNPROVED in report.flags

    by_id = {p.id: p for p in report.verified_premises}
    assert by_id["p1"].pratyaksha_verified is True
    assert by_id["p1"].pramana == PramanaType.PRATYAKSHA_DIRECT
    assert by_id["p2"].pratyaksha_verified is False
    assert by_id["p2"].pramana == PramanaType.ANUMANA_INFERRED
    assert by_id["p3"].pratyaksha_verified is True
    assert by_id["p3"].pramana == PramanaType.SHABDA_AXIOM
    assert by_id["p4"].pratyaksha_verified is False
    assert by_id["p4"].pramana == PramanaType.ANUMANA_INFERRED


def test_stage1_symbol_table_canonicalization_and_condition_filtering() -> None:
    raw = Stage1EpistemicExtraction(
        declared_predicates=["audit_logging_active", "signing_key_rotated", "grant_access"],
        declared_conditions=["production"],
        target_predicate="Grant Access",
        query_scope=SyadvadaScope(domain="api", conditions=frozenset({"Production"})),
        premises=[
            Premise(
                id="p1",
                predicate="audit logging active",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="telemetry", conditions=frozenset()),
                verbatim_quote="audit logging is active",
                source_id="telemetry",
            ),
            Premise(
                id="p2",
                predicate="signing_key_rotated",
                polarity=False,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="telemetry", conditions=frozenset()),
                verbatim_quote="signing key was not rotated",
                source_id="telemetry",
            ),
        ],
        warrants=[
            TypedWarrant(
                id="w1",
                antecedents=[
                    LiteralRef(predicate="audit_logging_active", polarity=True),
                    LiteralRef(predicate="NOT_signing_key_rotated", polarity=True),
                ],
                consequent=LiteralRef(predicate="grant_access", polarity=True),
                required_conditions=["production", "modus tollens valid"],
            )
        ],
    )
    ext, audit = canonicalize_stage1_extraction(raw)
    assert ext.target_predicate == "grant_access"
    assert ext.target_polarity is True
    assert ext.query_scope.conditions == frozenset({"production"})
    assert ext.premises[0].predicate == "audit_logging_active"
    assert ext.warrants[0].antecedents == ["audit_logging_active", "~signing_key_rotated"]
    assert ext.warrants[0].required_conditions == ["production"]
    assert audit.dropped_undeclared_conditions == ["modus tollens valid"]

    # Stage1 schema deliberately omits target_polarity so LLM cannot emit target_polarity=False
    assert "target_polarity" not in Stage1EpistemicExtraction.model_json_schema()["properties"]
