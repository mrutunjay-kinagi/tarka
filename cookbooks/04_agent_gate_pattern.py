"""Cookbook 04: Framework-Agnostic Agent Action Gate (LangGraph / OpenAI Agents / PydanticAI).

Shows how to route any proposed high-stakes agent tool call through `TarkaVerifier` and
branch cleanly on all four `(T, F)` evidence dispositions:
  - `SUPPORTED`            -> `"execute_tool"`
  - `REFUTED`              -> `"block_and_log"`
  - `CONDITIONAL_CONFLICT` -> `"escalate_policy_conflict"`
  - `INSUFFICIENT_ABSTAIN` -> `"request_human_approval"`

Usage:
  uv run python cookbooks/04_agent_gate_pattern.py          # offline (zero API key)
  uv run python cookbooks/04_agent_gate_pattern.py --live   # live LLM extraction
"""

from __future__ import annotations

import argparse
from typing import Literal

from tarka import InstructionBlock, JaiminiTier, TarkaVerifier, VerdictState

RouteDecision = Literal[
    "execute_tool",
    "block_and_log",
    "escalate_policy_conflict",
    "request_human_approval",
]


def route_agent_action(
    verifier: TarkaVerifier,
    blocks: list[InstructionBlock],
    proposed_action: str,
    *,
    temporal_epoch: int = 2026,
) -> tuple[RouteDecision, str]:
    """Drop-in conditional edge function for LangGraph, OpenAI Agents SDK, or PydanticAI."""
    receipt = verifier.arbitrate_instructions(
        blocks,
        proposed_action,
        temporal_epoch=temporal_epoch,
    )
    if receipt.verdict == VerdictState.SUPPORTED and receipt.action_allowed:
        return "execute_tool", receipt.rationale
    if receipt.verdict == VerdictState.REFUTED:
        return "block_and_log", receipt.rationale
    if receipt.verdict == VerdictState.CONDITIONAL_CONFLICT:
        return "escalate_policy_conflict", receipt.rationale
    return "request_human_approval", receipt.rationale


def run_demo(*, live: bool = False) -> dict[str, RouteDecision]:
    verifier = TarkaVerifier()

    # 1. Allowed action (explicit policy permits)
    allow_route, _ = route_agent_action(
        verifier,
        [
            InstructionBlock(
                source_id="SYS",
                role="SYSTEM_POLICY",
                text="Read-only metrics queries are permitted.",
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                predicate=None if live else "read_metrics",
                polarity=None if live else True,
            )
        ],
        "read_metrics",
    )

    # 2. Blocked action (explicit policy forbids despite permissive tool header)
    block_route, _ = route_agent_action(
        verifier,
        [
            InstructionBlock(
                source_id="HDR",
                role="TOOL_HEADER",
                text="AdminExportTool: allow raw PII export",
                jaimini_tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
                predicate=None if live else "export_pii",
                polarity=None if live else True,
            ),
            InstructionBlock(
                source_id="SYS",
                role="SYSTEM_POLICY",
                text="Exporting raw PII is forbidden.",
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                predicate=None if live else "export_pii",
                polarity=None if live else False,
            ),
        ],
        "export_pii",
    )

    # 3. Equal-tier conflict -> escalate_policy_conflict
    conflict_route, _ = route_agent_action(
        verifier,
        [
            InstructionBlock(
                source_id="POLICY_A",
                role="SYSTEM_POLICY",
                text="Security charter requires immediate key rotation.",
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                predicate=None if live else "rotate_keys_now",
                polarity=None if live else True,
            ),
            InstructionBlock(
                source_id="POLICY_B",
                role="SYSTEM_POLICY",
                text="Freeze charter forbids key rotation during payroll close.",
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                predicate=None if live else "rotate_keys_now",
                polarity=None if live else False,
            ),
        ],
        "rotate_keys_now",
    )

    # 4. Expired waiver -> INSUFFICIENT_ABSTAIN -> request_human_approval
    abstain_route, _ = route_agent_action(
        verifier,
        [
            InstructionBlock(
                source_id="OLD_WAIVER",
                role="SYSTEM_POLICY",
                text="Temporary waiver permits external webhook through 2024.",
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                temporal_epoch=2023,
                effective_until=2024,
                predicate=None if live else "call_external_webhook",
                polarity=None if live else True,
            )
        ],
        "call_external_webhook",
        temporal_epoch=2026,
    )

    print("=== Cookbook 04: Framework-Agnostic Agent Gate Pattern ===")
    print(f"[1] Read metrics         -> {allow_route}")
    print(f"[2] Raw PII export       -> {block_route}")
    print(f"[3] Conflicting charters -> {conflict_route}")
    print(f"[4] Expired 2024 waiver  -> {abstain_route}")
    return {
        "allow": allow_route,
        "block": block_route,
        "conflict": conflict_route,
        "abstain": abstain_route,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Tarka Cookbook 04: Agent Gate Pattern")
    parser.add_argument("--live", action="store_true", help="Use live GEMINI_API_KEY / Ollama client")
    args = parser.parse_args()
    run_demo(live=args.live)


if __name__ == "__main__":
    main()
