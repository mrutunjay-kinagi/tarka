"""Tarka: Zero-training neuro-symbolic verification and normative conflict resolution.

Grounded in four classical Indian formalisms:
  - Navya-Nyaya (Pratyaksha/Shabda grounding, Vyapti, Tarka, 5 Hetvabhasa in Z3)
  - Purva Mimamsa (Gunapradhana specificity + Jaimini 6-tier precedence)
  - Jaina Syadvada / Catuskoti (4-state contextual & paraconsistent abstention)
  - Panini's Ashtadhyayi (two-pass Sapadasaptadhyayi -> Tripadi asiddha state machine)
"""

from tarka.extractors.llm_client import (
    GeminiLLMClient,
    LLMClient,
    MockLLMClient,
    OpenAICompatibleLLMClient,
)
from tarka.schemas.epistemic import (
    DeonticModality,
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

__version__ = "0.2.0"

__all__ = [
    "ArbitrationReceipt",
    "DeonticModality",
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
