"""Tarka: Zero-training neuro-symbolic verification and normative conflict resolution.

Inspired by four classical Indian formalisms:
  - Navya-Nyaya (fail-closed source-span grounding, Z3 propositional entailment,
    Tarka counterfactuals, and 5 Hetvabhasa-inspired operational diagnostics)
  - Purva Mimamsa (Gunapradhana specificity + Jaimini 6-tier textual precedence)
  - Jaina Syadvada (contextual scope qualification) + four-state (T, F) evidence dispositions
  - Paninian grammar (two-phase rewrite conformance with one-way asiddha masking)
"""

from tarka.extractors.llm_client import (
    GeminiLLMClient,
    LLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
)
from tarka.schemas.epistemic import (
    DeonticModality,
    DiagnosticMetadata,
    HetvabhasaFlag,
    JaiminiTier,
    PaniniPhase,
    PaniniRuleSpec,
    PaniniTraceStep,
    PramanaType,
    Premise,
    SyadvadaScope,
    UniversalWarrant,
    VerdictState,
)
from tarka.sdk import (
    ArbitrationReceipt,
    InstructionBlock,
    PerspectiveAttribution,
    PerspectiveReport,
    SourceDoc,
    StateVerificationReceipt,
    TarkaVerifier,
    VerificationReceipt,
    VerifiedQuote,
)

__version__ = "0.3.2"

__all__ = [
    "ArbitrationReceipt",
    "DeonticModality",
    "DiagnosticMetadata",
    "GeminiLLMClient",
    "HetvabhasaFlag",
    "InstructionBlock",
    "JaiminiTier",
    "LLMClient",
    "MockLLMClient",
    "OpenAICompatibleLLMClient",
    "PaniniPhase",
    "PaniniRuleSpec",
    "PaniniTraceStep",
    "PerspectiveAttribution",
    "PerspectiveReport",
    "PramanaType",
    "Premise",
    "SourceDoc",
    "StateVerificationReceipt",
    "SyadvadaScope",
    "TarkaVerifier",
    "UniversalWarrant",
    "VerdictState",
    "VerificationReceipt",
    "VerifiedQuote",
    "__version__",
]
