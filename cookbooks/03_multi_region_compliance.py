"""Cookbook 03: Multi-Region Compliance with TarkaVerifier.evaluate_perspectives().

Demonstrates Jaina Syadvada-inspired contextual scope qualification using explicit
`exclusive_groups` (`{"jurisdiction": "eu"}` vs. `{"jurisdiction": "us"}`) so
jurisdiction-specific conflicts are preserved as `CONDITIONAL_CONFLICT` with
per-source attributions rather than collapsed into a single unsafe yes/no answer.

Usage:
  uv run python cookbooks/03_multi_region_compliance.py          # offline (zero API key)
  uv run python cookbooks/03_multi_region_compliance.py --live   # Gemini or Ollama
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
from tarka.schemas.epistemic import SourceBlockAudit, Stage1EpistemicExtraction

T = TypeVar("T", bound=BaseModel)


class _ComplianceStubClient(LLMClient):
    """Offline stub returning explicitly scoped EU and US regulatory premises."""

    def __init__(self, extraction: Stage1EpistemicExtraction) -> None:
        self.model_name = "offline-compliance-stub"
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


def run_demo(*, live: bool = False) -> dict[str, object]:
    sources = [
        SourceDoc(
            source_id="eu_gdpr",
            text="Under EU GDPR, retaining raw user clickstream logs for 7 years is prohibited.",
        ),
        SourceDoc(
            source_id="us_sec_17a4",
            text="Under US SEC Rule 17a-4, retaining raw broker trade logs for 7 years is mandatory.",
        ),
    ]

    stub_ext = Stage1EpistemicExtraction(
        declared_predicates=["retain_raw_logs_7y"],
        declared_conditions=["region_eu", "region_us"],
        source_block_audits=[
            SourceBlockAudit(
                source_id="eu_gdpr",
                has_operative_or_context_claim=True,
                extracted_premise_ids=["p_eu"],
            ),
            SourceBlockAudit(
                source_id="us_sec_17a4",
                has_operative_or_context_claim=True,
                extracted_premise_ids=["p_us"],
            ),
        ],
        target_predicate="retain_raw_logs_7y",
        premises=[
            Premise(
                id="p_eu",
                predicate="retain_raw_logs_7y",
                polarity=False,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(
                    domain="compliance",
                    conditions=frozenset({"region_eu"}),
                    exclusive_groups={"jurisdiction": "eu"},
                ),
                verbatim_quote="Under EU GDPR, retaining raw user clickstream logs for 7 years is prohibited.",
                source_id="eu_gdpr",
            ),
            Premise(
                id="p_us",
                predicate="retain_raw_logs_7y",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(
                    domain="compliance",
                    conditions=frozenset({"region_us"}),
                    exclusive_groups={"jurisdiction": "us"},
                ),
                verbatim_quote="Under US SEC Rule 17a-4, retaining raw broker trade logs for 7 years is mandatory.",
                source_id="us_sec_17a4",
            ),
        ],
        warrants=[],
        query_scope=SyadvadaScope(domain="compliance"),
        model_confidence=0.97,
    )

    verifier = TarkaVerifier(llm_client=None if live else _ComplianceStubClient(stub_ext))
    report = verifier.evaluate_perspectives("retain raw logs for 7 years", sources)

    print("=== Cookbook 03: Multi-Region Compliance ===")
    print(
        f"Verdict={report.verdict.value} | conflict_preserved={report.conflict_preserved} | "
        f"mechanism={report.mimamsa_resolution_mechanism} | perspectives={len(report.perspectives)}"
    )
    for p in report.perspectives:
        print(f"  - [{p.source_id}] polarity={p.polarity} conditions={p.conditions}")
    return {
        "verdict": report.verdict.value,
        "conflict_preserved": report.conflict_preserved,
        "n_perspectives": len(report.perspectives),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tarka Cookbook 03: Multi-Region Compliance")
    parser.add_argument("--live", action="store_true", help="Use live GEMINI_API_KEY / Ollama client")
    args = parser.parse_args()
    run_demo(live=args.live)


if __name__ == "__main__":
    main()
