"""MCP stdio verification and arbitration service (`tarka-mcp`).

Any MCP-compatible AI agent (Claude Desktop, Cursor, Antigravity CLI, LangGraph)
can attach to `tarka-mcp` over stdio as a neuro-symbolic verification and
normative policy-arbitration service.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from tarka.schemas.epistemic import PaniniRuleSpec
from tarka.sdk import (
    ArbitrationReceipt,
    InstructionBlock,
    PerspectiveReport,
    SourceDoc,
    StateVerificationReceipt,
    TarkaVerifier,
    VerificationReceipt,
)


def create_mcp_server(verifier: TarkaVerifier | None = None) -> MCPServer:
    """Create and configure the Tarka MCP server with all four strongly-typed tools."""
    engine = verifier or TarkaVerifier()
    server = MCPServer(
        name="tarka",
        instructions=(
            "Tarka MCP-based verification and arbitration service: fail-closed source-span "
            "grounding, Z3 propositional entailment with operational diagnostics inspired by "
            "Hetvabhasa classifications, Mimamsa-inspired 6-tier precedence, Jaina Syadvada "
            "contextual scope qualification with a four-state (T, F) evidence-disposition model, "
            "and Paninian-inspired two-phase rewrite conformance verification."
        ),
    )

    @server.tool()
    async def verify_claim(
        claim: str,
        sources: list[SourceDoc],
        confidence_threshold: float = 0.95,
    ) -> VerificationReceipt:
        """Verify a factual or logical claim against source documents via Z3 entailment.

        Enforces fail-closed source-span grounding, compiles verified premises and
        supplied conditional warrants into Z3 propositional entailment, runs Tarka
        counterfactual refutation, and reports operational diagnostics inspired by
        Hetvabhasa classifications in a four-state (T, F) evidence-disposition receipt.
        """
        return await engine.averify_claim(
            claim=claim,
            sources=sources,
            confidence_threshold=confidence_threshold,
        )

    @server.tool()
    async def arbitrate_instructions(
        blocks: list[InstructionBlock],
        proposed_action: str,
        active_conditions: list[str] | None = None,
        temporal_epoch: int | None = None,
        confidence_threshold: float = 0.95,
    ) -> ArbitrationReceipt:
        """Arbitrate conflicting agent instruction blocks via Mimamsa Gunapradhana & Jaimini 6-tier.

        Applies Gunapradhana specificity overrides (narrower condition supersets override
        general rules) and Jaimini's 6-tier precedence (SHRUTI_EXPLICIT body clauses beat
        SAMAKHYA_TITLE_LABEL headers/titles). Blocks with `role` in `QUERY_PROMPT` or
        `RUNTIME_DIRECTIVE` default to `is_normative=False` so runtime queries never cause
        false equal-tier collisions.
        """
        return await engine.aarbitrate_instructions(
            blocks=blocks,
            proposed_action=proposed_action,
            active_conditions=active_conditions,
            temporal_epoch=temporal_epoch,
            confidence_threshold=confidence_threshold,
        )

    @server.tool()
    async def evaluate_perspectives(
        topic: str,
        sources: list[SourceDoc],
        confidence_threshold: float = 0.95,
    ) -> PerspectiveReport:
        """Evaluate competing scoped perspectives under a four-state (T, F) evidence-disposition model.

        Uses Jaina Syadvada-inspired contextual scope qualification to preserve explicitly
        disjoint scopes or irreconcilable equal-tier conflicts as `CONDITIONAL_CONFLICT`
        with explicit per-source scope attributions instead of forcing binary consensus.
        """
        return await engine.aevaluate_perspectives(
            topic=topic,
            sources=sources,
            confidence_threshold=confidence_threshold,
        )

    @server.tool()
    async def verify_state_transition(
        initial_state: str,
        candidate_final_state: str,
        rule_specs: list[PaniniRuleSpec],
    ) -> StateVerificationReceipt:
        """Verify a multi-step symbolic state transition via Paninian two-pass asiddha semantics.

        Deterministically executes Pass 1 (`PHASE_1`, Sapadasaptadhyayi longest-LHS
        specificity) followed strictly by Pass 2 (`PHASE_2_LINEAR`, ascending `order_index`
        with one-way asiddha masking) and flags phase-leak or ordering violations.
        """
        return await engine.averify_state_transition(
            initial_state=initial_state,
            candidate_final_state=candidate_final_state,
            rule_specs=rule_specs,
        )

    return server


mcp_server = create_mcp_server()


def main() -> None:
    """Entrypoint for `tarka-mcp` stdio MCP server."""
    mcp_server.run(transport="stdio")


if __name__ == "__main__":
    main()
