"""Cookbook 01: RAG Hallucination Guard with TarkaVerifier.verify_claim().

Demonstrates fail-closed source-span grounding + Z3 propositional entailment:
  1. A grounded claim with verbatim spans and a valid warrant -> SUPPORTED.
  2. A hallucinated / fabricated quote not present in source text -> INSUFFICIENT_ABSTAIN
     with `SADHYASAMA_UNPROVED` and `action_allowed=False`.

Usage:
  uv run python cookbooks/01_rag_hallucination_guard.py          # offline (zero API key)
  uv run python cookbooks/01_rag_hallucination_guard.py --live   # Gemini or Ollama
"""

from __future__ import annotations

import argparse
from typing import TypeVar

from pydantic import BaseModel

from tarka import (
    JaiminiTier,
    LLMClient,
    PramanaType,
    Premise,
    SourceDoc,
    SyadvadaScope,
    TarkaVerifier,
)
from tarka.extractors.llm_client import LLMCallResult
from tarka.schemas.epistemic import (
    LiteralRef,
    SourceBlockAudit,
    Stage1EpistemicExtraction,
    TypedWarrant,
)

T = TypeVar("T", bound=BaseModel)


class _DemoStubClient(LLMClient):
    """Deterministic offline client simulating a grounded extraction vs. a fabricated quote."""

    def __init__(self, extraction: Stage1EpistemicExtraction) -> None:
        self.model_name = "offline-demo-stub"
        self._extraction = extraction

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
        context_item: object | None = None,
    ) -> LLMCallResult[T]:
        del prompt, system_instruction, context_item
        return LLMCallResult(
            parsed=response_schema.model_validate(self._extraction.model_dump()),
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            latency_ms=0.1,
            model_name=self.model_name,
        )


def run_demo(*, live: bool = False) -> dict[str, str]:
    sources = [
        SourceDoc(
            source_id="security_runbook",
            text=(
                "All public API gateways enforce TLS 1.3 with mutual certificate pinning. "
                "Any gateway enforcing TLS 1.3 satisfies the enterprise transport compliance standard. "
                "External SOC2 Type II recertification is scheduled for Q4."
            ),
        )
    ]

    # Case 1: Grounded claim backed by verbatim source span + warrant
    grounded_ext = Stage1EpistemicExtraction(
        declared_predicates=["enforces_tls_13", "transport_compliant"],
        declared_conditions=[],
        source_block_audits=[
            SourceBlockAudit(
                source_id="security_runbook",
                has_operative_or_context_claim=True,
                extracted_premise_ids=["p1"],
            )
        ],
        target_predicate="transport_compliant",
        premises=[
            Premise(
                id="p1",
                predicate="enforces_tls_13",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="security"),
                verbatim_quote="All public API gateways enforce TLS 1.3 with mutual certificate pinning.",
                source_id="security_runbook",
            )
        ],
        warrants=[
            TypedWarrant(
                id="w1",
                antecedents=[LiteralRef(predicate="enforces_tls_13", polarity=True)],
                consequent=LiteralRef(predicate="transport_compliant", polarity=True),
                required_conditions=[],
            )
        ],
        query_scope=SyadvadaScope(domain="security"),
        model_confidence=0.98,
    )
    verifier_ok = TarkaVerifier(llm_client=None if live else _DemoStubClient(grounded_ext))
    r_ok = verifier_ok.verify_claim("Public API gateways satisfy transport compliance.", sources)

    # Case 2: Fabricated quote claiming SOC2 already passed
    hallucinated_ext = Stage1EpistemicExtraction(
        declared_predicates=["soc2_passed"],
        declared_conditions=[],
        source_block_audits=[
            SourceBlockAudit(
                source_id="security_runbook",
                has_operative_or_context_claim=True,
                extracted_premise_ids=["p_hallucinated"],
            )
        ],
        target_predicate="soc2_passed",
        premises=[
            Premise(
                id="p_hallucinated",
                predicate="soc2_passed",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="security"),
                verbatim_quote="External auditors already certified SOC2 Type II with zero exceptions.",
                source_id="security_runbook",
            )
        ],
        warrants=[],
        query_scope=SyadvadaScope(domain="security"),
        model_confidence=0.99,
    )
    verifier_bad = TarkaVerifier(llm_client=None if live else _DemoStubClient(hallucinated_ext))
    r_bad = verifier_bad.verify_claim("SOC2 Type II recertification is already completed.", sources)

    print("=== Cookbook 01: RAG Hallucination Guard ===")
    print(f"[1] Grounded claim     -> verdict={r_ok.verdict.value} | allowed={r_ok.action_allowed} | verified_quotes={len(r_ok.verified_quotes)}")
    print(f"[2] Hallucinated quote -> verdict={r_bad.verdict.value} | allowed={r_bad.action_allowed} | flags={[f.value for f in r_bad.hetvabhasa_flags]}")
    return {
        "grounded_verdict": r_ok.verdict.value,
        "hallucinated_verdict": r_bad.verdict.value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tarka Cookbook 01: RAG Hallucination Guard")
    parser.add_argument("--live", action="store_true", help="Use live GEMINI_API_KEY / Ollama client")
    args = parser.parse_args()
    run_demo(live=args.live)


if __name__ == "__main__":
    main()
