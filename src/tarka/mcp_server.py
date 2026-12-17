"""MCP stdio tool server (`tarka-mcp`) exposing all four Tarka verification pillars.

Any MCP-compatible AI agent (Claude Desktop, Cursor, Antigravity CLI, LangGraph)
can attach to `tarka-mcp` over stdio as a live neuro-symbolic verification and
normative policy-arbitration firewall.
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
            "Tarka neuro-symbolic verification and normative conflict-arbitration firewall "
            "(Navya-Nyaya Z3, Mimamsa 6-tier precedence, Jaina Syadvada/Catuskoti, and "
            "Panini two-pass state-machine verification)."
        ),
    )

    @server.tool()
    async def verify_claim(
        claim: str,
        sources: list[SourceDoc],
        confidence_threshold: float = 0.95,
    ) -> VerificationReceipt:
        """Verify a factual or logical claim against source documents via Navya-Nyaya + Z3.

        Enforces verbatim Pratyaksha/Shabda span grounding, compiles grounded premises and
        universal warrants (Vyapti) into Z3, runs Tarka counterfactual refutation, and
        checks all 5 Hetvabhasa fallacies before returning a 4-state receipt.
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
        """Evaluate competing scoped perspectives via Jaina Syadvada / Catuskoti 4-state logic.

        Preserves genuine disjoint-scope or irreconcilable equal-tier conflicts as
        `CONDITIONAL_CONFLICT` with explicit per-source scope attributions instead of
        hallucinating false binary consensus.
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
