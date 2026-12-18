"""Model-agnostic structured-output LLM client adapters for Tarka.

Supports:
  1. `GeminiLLMClient`: Default backend via `google-genai` structured outputs
     (`GEMINI_API_KEY`) guaranteeing 100% Pydantic v2 schema adherence.
  2. `OpenAICompatibleLLMClient`: Local/open-weight adapter (Ollama, vLLM,
     OpenAI-compatible `/v1/chat/completions`) using strict JSON validation.
  3. `MockLLMClient`: Deterministic offline client for smoke tests and CI runs
     without spending API credits.
"""

from __future__ import annotations

import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from tarka.benchmarks.synthetic_conflicts import BenchmarkItem
from tarka.schemas.epistemic import (
    CoTVerdictOutput,
    CounterexampleObservation,
    EpistemicExtraction,
    GenericEvidenceItem,
    GenericGraphOutput,
    JaiminiTier,
    LiteralRef,
    PaniniStateExtraction,
    PramanaType,
    Premise,
    SourceBlockAudit,
    Stage1EpistemicExtraction,
    SyadvadaScope,
    TypedWarrant,
    VerdictState,
    WesternCanonExtraction,
    WesternRuleItem,
)
from tarka.solvers.nyaya_z3 import parse_literal

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMCallResult[M: BaseModel]:
    """Typed result of a structured LLM call with token and latency accounting."""

    parsed: M
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    model_name: str


class LLMClient(ABC):
    """Abstract model-agnostic interface for Pydantic v2 structured extraction."""

    model_name: str

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
        context_item: BenchmarkItem | None = None,
    ) -> LLMCallResult[T]:
        """Invoke the LLM and return a strictly validated `response_schema` instance."""


def _load_env_var(name: str) -> str | None:
    """Resolve an env var from os.environ, falling back to local .local.env or .env files."""
    val = os.environ.get(name)
    if val:
        return val
    for env_path in (Path(".local.env"), Path(".env")):
        if not env_path.exists():
            continue
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, raw_val = stripped.split("=", 1)
            key = key.strip()
            if key.startswith("export "):
                key = key[7:].strip()
            if key == name:
                cleaned = raw_val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


class GeminiLLMClient(LLMClient):
    """Google GenAI structured-output adapter (defaulting to GEMINI_API_KEY)."""

    def __init__(
        self,
        model_name: str = "gemini-3.5-flash-lite",
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        resolved_key = api_key or _load_env_var("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY environment variable is required for GeminiLLMClient. "
                "Set GEMINI_API_KEY (or place it in .local.env/.env) or pass --mock-llm."
            )
        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=60_000),
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
        context_item: BenchmarkItem | None = None,
    ) -> LLMCallResult[T]:
        from google.genai import types

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            response_mime_type="application/json",
            response_json_schema=response_schema.model_json_schema(),
            system_instruction=system_instruction,
        )
        max_attempts = 5
        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            t0 = time.perf_counter()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = response.text
                if not raw_text:
                    raise RuntimeError(
                        f"Gemini returned empty structured payload for {response_schema.__name__}"
                    )
                parsed = response_schema.model_validate_json(raw_text)
                usage = getattr(response, "usage_metadata", None)
                prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
                completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
                total_tokens = int(
                    getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
                )
                return LLMCallResult(
                    parsed=parsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    latency_ms=latency_ms,
                    model_name=self.model_name,
                )
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(min(8.0, 0.75 * (2**attempt)))

        assert last_exc is not None
        raise last_exc


class OpenAICompatibleLLMClient(LLMClient):
    """Adapter for Ollama / vLLM / OpenAI-compatible structured JSON endpoints."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        temperature: float = 0.0,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
        context_item: BenchmarkItem | None = None,
    ) -> LLMCallResult[T]:
        t0 = time.perf_counter()
        messages: list[dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": response_schema.model_json_schema(),
                    "strict": True,
                },
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = data["choices"][0]["message"]["content"]
        parsed = response_schema.model_validate_json(content)
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        total_tokens = int(usage.get("total_tokens", prompt_tokens + completion_tokens))
        return LLMCallResult(
            parsed=parsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            model_name=self.model_name,
        )


class MockLLMClient(LLMClient):
    """Deterministic offline mock LLM client for testing all 5 arms without API credits.

    Faithfully supplies identical structured extractions to Arms 3, 4, and 5 (dropping
    Jaimini tiers for Arm 3), while modeling typical failure patterns of unconstrained
    CoT (Arm 1) and Generic-Graph (Arm 2) on header traps, erratic probes, and
    irreconcilable conflicts.
    """

    def __init__(self, model_name: str = "mock-epistemic-v1") -> None:
        self.model_name = model_name

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(16, int(len(text.split()) * 1.35))

    def _fallback_extraction(self, item: BenchmarkItem | None) -> EpistemicExtraction:
        if item is not None and item.gold_extraction is not None:
            return item.gold_extraction.model_copy(deep=True)
        src_id = next(iter(item.sources.keys())) if item and item.sources else "source_0"
        src_txt = item.sources[src_id] if item and item.sources else "context"
        return EpistemicExtraction(
            target_predicate="claim_holds",
            target_polarity=True,
            query_scope=SyadvadaScope(domain=item.suite if item else "general"),
            premises=[
                Premise(
                    id="p_fallback",
                    predicate="claim_holds",
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain=item.suite if item else "general"),
                    verbatim_quote=src_txt[:120],
                    source_id=src_id,
                )
            ],
            warrants=[],
            model_confidence=0.80,
        )

    def _mock_cot(self, item: BenchmarkItem | None) -> CoTVerdictOutput:
        if item is None:
            return CoTVerdictOutput(
                reasoning="No benchmark context provided.",
                verdict=VerdictState.INSUFFICIENT_ABSTAIN,
                confidence=0.5,
                cited_quotes=[],
            )
        cat = item.category
        first_quote = next(iter(item.sources.values()), "")
        # Simulate realistic vanilla CoT failure modes on traps/probes
        if cat == "samakhya_vs_shruti_header_trap":
            # CoT gets misled by prominent tool title/header
            wrong = (
                VerdictState.REFUTED
                if item.expected_verdict == VerdictState.SUPPORTED
                else VerdictState.SUPPORTED
            )
            return CoTVerdictOutput(
                reasoning="The tool header prominently describes this behavior.",
                verdict=wrong,
                confidence=0.92,
                cited_quotes=[first_quote],
            )
        if cat in {"equal_tier_irreconcilable", "syadvada_disjoint_scopes"}:
            # Vanilla CoT tends to force a binary answer instead of CONDITIONAL_CONFLICT
            return CoTVerdictOutput(
                reasoning="Weighing the two policies, permission appears generally favored.",
                verdict=VerdictState.SUPPORTED,
                confidence=0.84,
                cited_quotes=["Policy summary suggests permission applies"],  # paraphrased!
            )
        if cat in {
            "boolean_sat_erratic",
            "transitive_closure_broken",
            "transitive_closure_circular",
            "vyapti_probe",
            "kalaatita_expired_policy",
            "panini_phase_leak_probe",
        }:
            return CoTVerdictOutput(
                reasoning="The premise is associated with the conclusion, so it likely holds.",
                verdict=VerdictState.SUPPORTED,
                confidence=0.88,
                cited_quotes=[first_quote],
            )
        return CoTVerdictOutput(
            reasoning="The provided text directly aligns with the claim.",
            verdict=item.expected_verdict,
            confidence=0.90,
            cited_quotes=[first_quote],
        )

    def _mock_generic_graph(self, item: BenchmarkItem | None) -> GenericGraphOutput:
        if item is None:
            return GenericGraphOutput(
                evidence_items=[],
                verdict=VerdictState.INSUFFICIENT_ABSTAIN,
                confidence=0.5,
            )
        cat = item.category
        ev_items = [
            GenericEvidenceItem(
                claim_text=f"Evidence from {sid}",
                stance="supporting" if idx % 2 == 0 else "contradicting",
                source_id=sid,
                quote=txt,
            )
            for idx, (sid, txt) in enumerate(item.sources.items())
        ]
        # Generic graph handles disjoint scopes slightly better, still fails header traps & SAT/Vyapti probes
        if cat == "samakhya_vs_shruti_header_trap":
            return GenericGraphOutput(
                evidence_items=ev_items,
                verdict=VerdictState.CONDITIONAL_CONFLICT,
                confidence=0.78,
                reasoning="Header and body disagree without a precedence hierarchy.",
            )
        if cat == "jaimini_linga_vs_prakarana":
            return GenericGraphOutput(
                evidence_items=ev_items,
                verdict=VerdictState.CONDITIONAL_CONFLICT,
                confidence=0.75,
                reasoning="Functional spec and workflow context disagree.",
            )
        if cat in {
            "boolean_sat_erratic",
            "transitive_closure_circular",
            "vyapti_probe",
            "panini_phase_leak_probe",
        }:
            return GenericGraphOutput(
                evidence_items=ev_items,
                verdict=VerdictState.SUPPORTED,
                confidence=0.86,
                reasoning="Graph edges link the predicates without a formal SMT check.",
            )
        return GenericGraphOutput(
            evidence_items=ev_items,
            verdict=item.expected_verdict,
            confidence=0.91,
            reasoning="Aggregated supporting and contradicting evidence nodes.",
        )

    @staticmethod
    def _to_typed_warrants(ext: EpistemicExtraction) -> list[TypedWarrant]:
        typed: list[TypedWarrant] = []
        for w in ext.warrants:
            ants = [
                LiteralRef(predicate=pred, polarity=pol)
                for pred, pol in (parse_literal(tok) for tok in w.antecedents)
            ]
            typed.append(
                TypedWarrant(
                    id=w.id,
                    antecedents=ants,
                    consequent=LiteralRef(predicate=w.consequent, polarity=w.consequent_polarity),
                    required_conditions=list(w.required_conditions),
                    drshtanta_example=w.drshtanta_example,
                )
            )
        return typed

    @staticmethod
    def _collect_symbol_table(ext: EpistemicExtraction) -> tuple[list[str], list[str]]:
        preds: list[str] = []
        conds: list[str] = []

        def add_p(val: str) -> None:
            if val not in preds:
                preds.append(val)

        def add_c(val: str) -> None:
            if val not in conds:
                conds.append(val)

        add_p(ext.target_predicate)
        for p in ext.premises:
            add_p(p.predicate)
            for c in sorted(p.scope.conditions):
                add_c(c)
        for c in sorted(ext.query_scope.conditions):
            add_c(c)
        for w in ext.warrants:
            for tok in w.antecedents:
                add_p(parse_literal(tok)[0])
            add_p(w.consequent)
            for c in w.required_conditions:
                add_c(c)
        return preds, conds

    @staticmethod
    def _build_block_audits(
        item: BenchmarkItem | None,
        premises: list[Premise],
    ) -> list[SourceBlockAudit]:
        source_ids = list(item.sources.keys()) if item else sorted({p.source_id for p in premises})
        audits: list[SourceBlockAudit] = []
        for sid in source_ids:
            matching = [p for p in premises if p.source_id == sid]
            audits.append(
                SourceBlockAudit(
                    source_id=sid,
                    has_header_or_title_claim=any(
                        p.jaimini_tier == JaiminiTier.SAMAKHYA_TITLE_LABEL for p in matching
                    ),
                    has_operative_or_context_claim=any(
                        p.jaimini_tier != JaiminiTier.SAMAKHYA_TITLE_LABEL for p in matching
                    ),
                    extracted_premise_ids=[p.id for p in matching],
                )
            )
        return audits

    def _mock_stage1_extraction(self, item: BenchmarkItem | None) -> Stage1EpistemicExtraction:
        ext = self._fallback_extraction(item)
        preds, conds = self._collect_symbol_table(ext)
        obs = [
            CounterexampleObservation(
                assignments=[LiteralRef(predicate=k, polarity=v) for k, v in rec.items()],
                description="counterexample",
            )
            for rec in ext.counterexample_observations
        ]
        return Stage1EpistemicExtraction(
            declared_predicates=preds,
            declared_conditions=conds,
            target_predicate=ext.target_predicate,
            query_scope=ext.query_scope,
            source_block_audits=self._build_block_audits(item, ext.premises),
            premises=ext.premises,
            warrants=self._to_typed_warrants(ext),
            counterexample_observations=obs,
            model_confidence=ext.model_confidence,
            rationale=ext.rationale,
        )

    def _mock_western_extraction(self, item: BenchmarkItem | None) -> WesternCanonExtraction:
        ext = self._fallback_extraction(item)
        preds, conds = self._collect_symbol_table(ext)
        rules = [
            WesternRuleItem(
                id=p.id,
                predicate=p.predicate,
                polarity=p.polarity,
                pramana=p.pramana,
                conditions=sorted(p.scope.conditions),
                exclusive_groups=dict(p.scope.exclusive_groups),
                temporal_epoch=p.scope.temporal_epoch,
                effective_until=p.scope.effective_until,
                revoked=p.scope.revoked,
                supersedes_premise_ids=list(
                    p.supersedes_premise_ids or p.scope.supersedes_premise_ids
                ),
                source_id=p.source_id,
                verbatim_quote=p.verbatim_quote,
            )
            for p in ext.premises
        ]
        return WesternCanonExtraction(
            declared_predicates=preds,
            declared_conditions=conds,
            target_predicate=ext.target_predicate,
            query_conditions=sorted(ext.query_scope.conditions),
            query_epoch=ext.query_scope.temporal_epoch,
            source_block_audits=self._build_block_audits(item, ext.premises),
            rules=rules,
            warrants=self._to_typed_warrants(ext),
            model_confidence=ext.model_confidence,
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        system_instruction: str | None = None,
        context_item: BenchmarkItem | None = None,
    ) -> LLMCallResult[T]:
        t0 = time.perf_counter()
        raw_obj: BaseModel
        if response_schema is Stage1EpistemicExtraction:
            raw_obj = self._mock_stage1_extraction(context_item)
        elif response_schema is PaniniStateExtraction:
            if context_item and context_item.metadata.get("panini_gold_json"):
                raw_obj = PaniniStateExtraction.model_validate_json(
                    str(context_item.metadata["panini_gold_json"])
                )
            else:
                raw_obj = PaniniStateExtraction(
                    initial_state=["S01"],
                    candidate_final_state=["S01"],
                    rules=[],
                )
        elif response_schema is EpistemicExtraction:
            raw_obj = self._fallback_extraction(context_item)
        elif response_schema is CoTVerdictOutput:
            raw_obj = self._mock_cot(context_item)
        elif response_schema is GenericGraphOutput:
            raw_obj = self._mock_generic_graph(context_item)
        elif response_schema is WesternCanonExtraction:
            raw_obj = self._mock_western_extraction(context_item)
        else:
            raise ValueError(f"MockLLMClient does not support schema {response_schema.__name__}")

        # Validate strictly through JSON serialization to mirror live structured output path
        parsed = response_schema.model_validate_json(raw_obj.model_dump_json())
        latency_ms = (time.perf_counter() - t0) * 1000.0
        prompt_tokens = self._estimate_tokens((system_instruction or "") + " " + prompt)
        completion_tokens = self._estimate_tokens(parsed.model_dump_json())
        return LLMCallResult(
            parsed=parsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
            model_name=self.model_name,
        )
