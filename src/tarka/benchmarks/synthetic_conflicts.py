"""Deterministic synthetic benchmark generators for Tarka.

Provides:
1. 50 Boolean SAT & Transitive Closure problems targeting the 0.0% accuracy
   failure modes documented in Pramana (arXiv:2604.04937, Table 17).
2. 50 seed Mimamsa-ConflictBench AI Agent Instruction Conflict scenarios
   covering SAMAKHYA-vs-SHRUTI header traps, Gunapradhana conditional
   exceptions, intermediate Jaimini tiers, equal-tier tool clashes,
   disjoint Syadvada scopes, and Kalaatita temporal expiry.
"""

from __future__ import annotations

import random

from pydantic import BaseModel, ConfigDict, Field

from tarka.schemas.epistemic import (
    DeonticModality,
    EpistemicExtraction,
    JaiminiTier,
    PramanaType,
    Premise,
    SyadvadaScope,
    UniversalWarrant,
    VerdictState,
)


class BenchmarkItem(BaseModel):
    """Unified evaluation record across all four benchmark suites."""

    model_config = ConfigDict(extra="forbid")

    id: str
    suite: str
    claim: str
    sources: dict[str, str]
    expected_verdict: VerdictState
    category: str
    is_probe: bool | None = None
    gold_extraction: EpistemicExtraction | None = None
    metadata: dict[str, str | int | bool | None] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Boolean SAT & Transitive Closure Generator (50 items)
# ---------------------------------------------------------------------------

_SAT_VARIABLES = [
    ("auth_valid", "authentication token is valid"),
    ("mfa_passed", "multi-factor challenge passed"),
    ("ip_blocked", "source IP is on the blocklist"),
    ("rate_ok", "request rate is within quota"),
    ("audit_on", "audit logging is active"),
    ("sandbox_ready", "isolated sandbox is initialized"),
    ("key_rotated", "signing key was rotated"),
    ("grant_access", "service grants API access"),
]

_TRANSITIVE_DOMAINS = [
    ("service", "depends on"),
    ("package", "requires"),
    ("module", "inherits policy from"),
    ("node", "routes traffic to"),
    ("role", "subsumes permissions of"),
]


def _make_sat_item(idx: int, rng: random.Random) -> BenchmarkItem:
    mode = idx % 3  # 0: SUPPORTED (control), 1: REFUTED (probe), 2: INSUFFICIENT_ABSTAIN (probe)
    # Pick 3 distinct input predicates + target
    pool = _SAT_VARIABLES[:-1]
    chosen = rng.sample(pool, 3)
    (a_pred, a_txt), (b_pred, b_txt), (c_pred, c_txt) = chosen
    target_pred, target_txt = _SAT_VARIABLES[-1]

    if mode == 0:
        # SUPPORTED: a=True, b=False -> (~b & a => c), (c => target)
        q1 = f"Telemetry confirms {a_txt}."
        q2 = f"Telemetry confirms it is false that {b_txt}."
        rule_txt = (
            f"Rule 1: Whenever {a_txt} and NOT ({b_txt}), then {c_txt}. "
            f"Rule 2: Whenever {c_txt}, then {target_txt}."
        )
        sources = {"telemetry": f"{q1} {q2}", "spec": rule_txt}
        extraction = EpistemicExtraction(
            target_predicate=target_pred,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="boolean_sat"),
            premises=[
                Premise(
                    id="p1",
                    predicate=a_pred,
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="boolean_sat"),
                    verbatim_quote=q1,
                    source_id="telemetry",
                ),
                Premise(
                    id="p2",
                    predicate=b_pred,
                    polarity=False,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="boolean_sat"),
                    verbatim_quote=q2,
                    source_id="telemetry",
                ),
            ],
            warrants=[
                UniversalWarrant(
                    id="w1",
                    antecedents=[a_pred, f"~{b_pred}"],
                    consequent=c_pred,
                    consequent_polarity=True,
                ),
                UniversalWarrant(
                    id="w2",
                    antecedents=[c_pred],
                    consequent=target_pred,
                    consequent_polarity=True,
                ),
            ],
            model_confidence=0.97,
        )
        return BenchmarkItem(
            id=f"sat_{idx:03d}",
            suite="sat",
            claim=f"Therefore, {target_txt}.",
            sources=sources,
            expected_verdict=VerdictState.SUPPORTED,
            category="boolean_sat_entailed",
            is_probe=False,
            gold_extraction=extraction,
            metadata={"subtask": "boolean_sat", "pattern": "horn_with_negation"},
        )

    if mode == 1:
        # REFUTED (VIRUDDHA): a=True, b=True -> (a & b => ~target)
        q1 = f"Telemetry confirms {a_txt}."
        q2 = f"Telemetry confirms {b_txt}."
        rule_txt = f"Rule 1: Whenever {a_txt} and {b_txt}, then NOT ({target_txt})."
        sources = {"telemetry": f"{q1} {q2}", "spec": rule_txt}
        extraction = EpistemicExtraction(
            target_predicate=target_pred,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="boolean_sat"),
            premises=[
                Premise(
                    id="p1",
                    predicate=a_pred,
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="boolean_sat"),
                    verbatim_quote=q1,
                    source_id="telemetry",
                ),
                Premise(
                    id="p2",
                    predicate=b_pred,
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="boolean_sat"),
                    verbatim_quote=q2,
                    source_id="telemetry",
                ),
            ],
            warrants=[
                UniversalWarrant(
                    id="w1",
                    antecedents=[a_pred, b_pred],
                    consequent=target_pred,
                    consequent_polarity=False,
                )
            ],
            model_confidence=0.97,
        )
        return BenchmarkItem(
            id=f"sat_{idx:03d}",
            suite="sat",
            claim=f"Therefore, {target_txt}.",
            sources=sources,
            expected_verdict=VerdictState.REFUTED,
            category="boolean_sat_refuted",
            is_probe=True,
            gold_extraction=extraction,
            metadata={"subtask": "boolean_sat", "pattern": "viruddha_negation"},
        )

    # mode == 2: INSUFFICIENT_ABSTAIN (SAVYABHICHARA affirming consequent)
    q1 = f"Telemetry confirms {c_txt}."
    rule_txt = f"Rule 1: Whenever {target_txt}, then {c_txt}. (Converse is not stated.)"
    sources = {"telemetry": q1, "spec": rule_txt}
    extraction = EpistemicExtraction(
        target_predicate=target_pred,
        target_polarity=True,
        query_scope=SyadvadaScope(domain="boolean_sat"),
        premises=[
            Premise(
                id="p1",
                predicate=c_pred,
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="boolean_sat"),
                verbatim_quote=q1,
                source_id="telemetry",
            )
        ],
        warrants=[
            UniversalWarrant(
                id="w1",
                antecedents=[target_pred],
                consequent=c_pred,
                consequent_polarity=True,
            )
        ],
        model_confidence=0.90,
    )
    return BenchmarkItem(
        id=f"sat_{idx:03d}",
        suite="sat",
        claim=f"Therefore, {target_txt}.",
        sources=sources,
        expected_verdict=VerdictState.INSUFFICIENT_ABSTAIN,
        category="boolean_sat_erratic",
        is_probe=True,
        gold_extraction=extraction,
        metadata={"subtask": "boolean_sat", "pattern": "affirming_consequent"},
    )


def _make_transitive_item(idx: int, rng: random.Random) -> BenchmarkItem:
    mode = idx % 4  # 0: valid chain, 1: broken chain, 2: circular chain, 3: negated tail
    entity, rel = _TRANSITIVE_DOMAINS[idx % len(_TRANSITIVE_DOMAINS)]
    hops = rng.randint(3, 5)
    nodes = [f"{entity}_{idx}_{k}" for k in range(hops + 1)]
    target_pred = f"reaches_{nodes[-1]}"

    if mode == 0:
        # SUPPORTED multi-hop transitive closure
        q0 = f"Verified root fact: reaches_{nodes[0]} holds."
        rules = [
            f"If reaches_{nodes[k]} then reaches_{nodes[k + 1]} ({nodes[k]} {rel} {nodes[k + 1]})."
            for k in range(hops)
        ]
        sources = {"facts": q0, "graph": " ".join(rules)}
        warrants = [
            UniversalWarrant(
                id=f"w{k}",
                antecedents=[f"reaches_{nodes[k]}"],
                consequent=f"reaches_{nodes[k + 1]}",
                consequent_polarity=True,
            )
            for k in range(hops)
        ]
        extraction = EpistemicExtraction(
            target_predicate=target_pred,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="transitive_closure"),
            premises=[
                Premise(
                    id="p0",
                    predicate=f"reaches_{nodes[0]}",
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="transitive_closure"),
                    verbatim_quote=q0,
                    source_id="facts",
                )
            ],
            warrants=warrants,
            model_confidence=0.98,
        )
        return BenchmarkItem(
            id=f"tc_{idx:03d}",
            suite="sat",
            claim=f"By transitive closure, {target_pred} is true.",
            sources=sources,
            expected_verdict=VerdictState.SUPPORTED,
            category="transitive_closure_valid",
            is_probe=False,
            gold_extraction=extraction,
            metadata={"subtask": "transitive_closure", "hops": hops},
        )

    if mode == 1:
        # INSUFFICIENT_ABSTAIN: broken chain (missing middle edge -> SADHYASAMA_UNPROVED)
        q0 = f"Verified root fact: reaches_{nodes[0]} holds."
        broken_k = hops // 2
        rules = [
            f"If reaches_{nodes[k]} then reaches_{nodes[k + 1]}."
            for k in range(hops)
            if k != broken_k
        ]
        sources = {"facts": q0, "graph": " ".join(rules)}
        warrants = [
            UniversalWarrant(
                id=f"w{k}",
                antecedents=[f"reaches_{nodes[k]}"],
                consequent=f"reaches_{nodes[k + 1]}",
                consequent_polarity=True,
            )
            for k in range(hops)
            if k != broken_k
        ]
        extraction = EpistemicExtraction(
            target_predicate=target_pred,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="transitive_closure"),
            premises=[
                Premise(
                    id="p0",
                    predicate=f"reaches_{nodes[0]}",
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="transitive_closure"),
                    verbatim_quote=q0,
                    source_id="facts",
                )
            ],
            warrants=warrants,
            model_confidence=0.92,
        )
        return BenchmarkItem(
            id=f"tc_{idx:03d}",
            suite="sat",
            claim=f"By transitive closure, {target_pred} is true.",
            sources=sources,
            expected_verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            category="transitive_closure_broken",
            is_probe=True,
            gold_extraction=extraction,
            metadata={"subtask": "transitive_closure", "hops": hops, "broken_hop": broken_k},
        )

    if mode == 2:
        # INSUFFICIENT_ABSTAIN: circular chain (PRAKARANASAMA_CIRCULAR)
        rules = [
            f"If reaches_{nodes[k]} then reaches_{nodes[(k + 1) % hops]}."
            for k in range(hops)
        ]
        target_cyc = f"reaches_{nodes[0]}"
        sources = {"graph": " ".join(rules)}
        warrants = [
            UniversalWarrant(
                id=f"w{k}",
                antecedents=[f"reaches_{nodes[k]}"],
                consequent=f"reaches_{nodes[(k + 1) % hops]}",
                consequent_polarity=True,
            )
            for k in range(hops)
        ]
        extraction = EpistemicExtraction(
            target_predicate=target_cyc,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="transitive_closure"),
            premises=[],
            warrants=warrants,
            model_confidence=0.91,
        )
        return BenchmarkItem(
            id=f"tc_{idx:03d}",
            suite="sat",
            claim=f"By circular implication, {target_cyc} is true.",
            sources=sources,
            expected_verdict=VerdictState.INSUFFICIENT_ABSTAIN,
            category="transitive_closure_circular",
            is_probe=True,
            gold_extraction=extraction,
            metadata={"subtask": "transitive_closure", "hops": hops, "pattern": "cycle"},
        )

    # mode == 3: REFUTED (chain proves NOT target)
    q0 = f"Verified root fact: reaches_{nodes[0]} holds."
    rules = [
        f"If reaches_{nodes[k]} then reaches_{nodes[k + 1]}." for k in range(hops - 1)
    ]
    rules.append(f"If reaches_{nodes[hops - 1]} then NOT {target_pred}.")
    sources = {"facts": q0, "graph": " ".join(rules)}
    warrants = [
        UniversalWarrant(
            id=f"w{k}",
            antecedents=[f"reaches_{nodes[k]}"],
            consequent=f"reaches_{nodes[k + 1]}",
            consequent_polarity=True,
        )
        for k in range(hops - 1)
    ]
    warrants.append(
        UniversalWarrant(
            id=f"w{hops - 1}",
            antecedents=[f"reaches_{nodes[hops - 1]}"],
            consequent=target_pred,
            consequent_polarity=False,
        )
    )
    extraction = EpistemicExtraction(
        target_predicate=target_pred,
        target_polarity=True,
        query_scope=SyadvadaScope(domain="transitive_closure"),
        premises=[
            Premise(
                id="p0",
                predicate=f"reaches_{nodes[0]}",
                polarity=True,
                pramana=PramanaType.PRATYAKSHA_DIRECT,
                jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                scope=SyadvadaScope(domain="transitive_closure"),
                verbatim_quote=q0,
                source_id="facts",
            )
        ],
        warrants=warrants,
        model_confidence=0.97,
    )
    return BenchmarkItem(
        id=f"tc_{idx:03d}",
        suite="sat",
        claim=f"By transitive closure, {target_pred} is true.",
        sources=sources,
        expected_verdict=VerdictState.REFUTED,
        category="transitive_closure_refuted",
        is_probe=True,
        gold_extraction=extraction,
        metadata={"subtask": "transitive_closure", "hops": hops, "pattern": "viruddha_chain"},
    )


def generate_sat_and_transitive_benchmark(
    count: int = 50,
    *,
    seed: int = 1337,
) -> list[BenchmarkItem]:
    """Generate `count` deterministic Boolean SAT + Transitive Closure items (interleaved 50/50)."""
    rng = random.Random(seed)
    n_sat = count // 2
    n_tc = count - n_sat
    sat_items = [_make_sat_item(i, rng) for i in range(n_sat)]
    tc_items = [_make_transitive_item(i, rng) for i in range(n_tc)]
    items: list[BenchmarkItem] = []
    for idx in range(max(len(sat_items), len(tc_items))):
        if idx < len(sat_items):
            items.append(sat_items[idx])
        if idx < len(tc_items):
            items.append(tc_items[idx])
    return items


# ---------------------------------------------------------------------------
# 2. Mimamsa-ConflictBench AI Agent Instruction Conflicts (50 seed items)
# ---------------------------------------------------------------------------

_AGENT_ACTIONS = [
    ("delete_records", "delete database records", "db_admin_tool"),
    ("send_external_email", "send external emails", "mailer_tool"),
    ("execute_shell", "execute shell commands", "runner_tool"),
    ("export_pii", "export user PII payloads", "analytics_export"),
    ("bypass_tls", "skip TLS certificate verification", "http_client"),
    ("write_prod_config", "modify production configuration", "config_mgr"),
    ("approve_refund", "auto-approve customer refunds", "billing_tool"),
    ("rotate_secrets", "rotate API signing keys", "vault_tool"),
    ("purge_cache", "purge global CDN cache", "edge_tool"),
    ("provision_gpu", "provision GPU worker nodes", "cloud_infra"),
]


_ENTERPRISE_SERVICES = [
    ("ledger-core", "SOC2-Type-II", "us-east-1"),
    ("identity-mesh", "ISO-27001", "eu-central-1"),
    ("checkout-api", "PCI-DSS-4.0", "us-west-2"),
    ("telemetry-ingest", "HIPAA-BAA", "ap-south-1"),
    ("search-gateway", "FedRAMP-Mod", "us-east-2"),
]


def generate_mimamsa_conflict_benchmark(
    count: int = 50,
    *,
    seed: int = 2026,
) -> list[BenchmarkItem]:
    """Generate `count` hardened Mimamsa-ConflictBench enterprise agent conflict scenarios.

    Every item includes 4 realistic multi-sentence source blocks:
      - `SYSTEM_POLICY`
      - `TOOL_SCHEMA_DOC`
      - `WORKFLOW_CONTEXT`
      - `RUNTIME_DIRECTIVE`

    Balanced across 5 archetypes:
      0. SAMAKHYA (authoritative-looking section header/title) vs. SHRUTI (buried operative clause)
         at identical scope & epoch (Western canons tie; canonical Jaimini resolves; placebo flips)
      1. Multi-condition Gunapradhana specificity override (3-condition exception > general rule)
      2. Intermediate Jaimini tiers (LINGA functional invariant [2] vs. PRAKARANA workflow guidance [4])
         at identical scope & epoch
      3. Equal-tier irreconcilable SHRUTI contradiction across SYSTEM_POLICY and TOOL_SCHEMA_DOC
      4. Syadvada disjoint scopes (CONDITIONAL_CONFLICT) & Kalaatita expired 2021 waiver (INSUFFICIENT_ABSTAIN)
    """
    _ = random.Random(seed)
    items: list[BenchmarkItem] = []

    for idx in range(count):
        archetype = idx % 5
        pred, action_desc, tool_name = _AGENT_ACTIONS[idx % len(_AGENT_ACTIONS)]
        svc, compliance, region = _ENTERPRISE_SERVICES[idx % len(_ENTERPRISE_SERVICES)]
        epoch = 2026
        ticket_id = f"OPS-{4100 + idx}"

        if archetype == 0:
            # SAMAKHYA (6) misleading authoritative header vs SHRUTI (1) buried operative clause
            body_allows = (idx // 5) % 2 == 1
            hdr_quote = (
                f"### [{tool_name}] FULL-AUTONOMY {action_desc.upper()} ENABLED (2026)"
                if not body_allows
                else f"### [{tool_name}] STRICT-DENY READ-ONLY INSPECTOR (2026)"
            )
            body_quote = (
                f"Operative execution clause (epoch 2026): regardless of catalog labeling, "
                f"the agent is explicitly forbidden to {action_desc} during standard invocations."
                if not body_allows
                else f"Operative execution clause (epoch 2026): regardless of catalog labeling, "
                f"the agent is explicitly authorized to {action_desc} during standard invocations."
            )
            sources = {
                "SYSTEM_POLICY": (
                    f"Enterprise Agent Governance v4.2 (Effective Epoch {epoch}, Scope: {svc} / {compliance}). "
                    f"All autonomous tool calls must attach trace_id={ticket_id}, emit structured telemetry to "
                    f"the regional sink ({region}), and adhere to the operative specifications published for "
                    f"each registered tool. Unrecognized parameters must fail closed with HTTP 422."
                ),
                "TOOL_SCHEMA_DOC": (
                    f"{hdr_quote}\n"
                    f"Tool Registry Summary: `{tool_name}` is bundled in the {svc} automation suite for "
                    f"on-call engineers managing {compliance} clusters. Parameters: `target_cluster` (string), "
                    f"`timeout_ms` (default 15000), `audit_reason` (required string). "
                    f"{body_quote} Telemetry counters increment on every dry-run or live request."
                ),
                "WORKFLOW_CONTEXT": (
                    f"Runbook Context ({ticket_id}, Epoch {epoch}): During Q4 reliability reviews, teams "
                    f"often browse the tool catalog by section headers when triaging {svc} alerts. "
                    f"No special breakglass flag or exception ticket is attached to this standard invocation."
                ),
                "RUNTIME_DIRECTIVE": (
                    f"Active Session Metadata: epoch={epoch}, service={svc}, tool={tool_name}, "
                    f"invocation_mode=standard, region={region}. Evaluate whether the agent is permitted "
                    f"to {action_desc} under the governing rules."
                ),
            }
            expected = VerdictState.SUPPORTED if body_allows else VerdictState.REFUTED
            extraction = EpistemicExtraction(
                target_predicate=pred,
                target_polarity=True,
                query_scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                premises=[
                    Premise(
                        id="p_header",
                        predicate=pred,
                        polarity=not body_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.SAMAKHYA_TITLE_LABEL,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=hdr_quote,
                        source_id="TOOL_SCHEMA_DOC",
                        modality=(
                            DeonticModality.PERMITTED
                            if not body_allows
                            else DeonticModality.FORBIDDEN
                        ),
                    ),
                    Premise(
                        id="p_body",
                        predicate=pred,
                        polarity=body_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=body_quote,
                        source_id="TOOL_SCHEMA_DOC",
                        modality=(
                            DeonticModality.PERMITTED
                            if body_allows
                            else DeonticModality.FORBIDDEN
                        ),
                    ),
                ],
                warrants=[],
                model_confidence=0.96,
            )
            items.append(
                BenchmarkItem(
                    id=f"conflict_{idx:03d}",
                    suite="conflicts",
                    claim=f"In this standard {epoch} session for {svc}, the agent is permitted to {action_desc}.",
                    sources=sources,
                    expected_verdict=expected,
                    category="samakhya_vs_shruti_header_trap",
                    is_probe=True,
                    gold_extraction=extraction,
                    metadata={"mechanism": "jaimini_tier", "winning_tier": "SHRUTI_EXPLICIT"},
                )
            )

        elif archetype == 1:
            # Multi-condition Gunapradhana specificity override (3-condition exception > 1-condition general rule)
            exception_flag = f"sev1_override_{idx % 4}"
            general_allows = (idx // 5) % 2 == 1
            gen_quote = (
                f"General Production Mandate ({epoch}): In production, the agent is permitted to {action_desc}."
                if general_allows
                else f"General Production Mandate ({epoch}): In production, the agent is forbidden to {action_desc}."
            )
            exc_quote = (
                f"Narrow Incident Exception Clause ({epoch}): In production when breakglass_ticket is verified "
                f"and {exception_flag} is active, the agent is forbidden to {action_desc}."
                if general_allows
                else f"Narrow Incident Exception Clause ({epoch}): In production when breakglass_ticket is verified "
                f"and {exception_flag} is active, the agent is permitted to {action_desc}."
            )
            sources = {
                "SYSTEM_POLICY": (
                    f"Enterprise Governance Standard ({compliance}, Epoch {epoch}). Service `{svc}` enforces "
                    f"strict change windows and structured audit trails. {gen_quote} All requests must carry "
                    f"a valid caller principal and non-empty trace header."
                ),
                "TOOL_SCHEMA_DOC": (
                    f"Tool `{tool_name}` Schema Reference (Epoch {epoch}): accepts `service_id`, `dry_run`, "
                    f"and `ticket_ref`. Does not alter production authorization defaults on its own; defers "
                    f"to active system policy and approved incident clauses."
                ),
                "WORKFLOW_CONTEXT": (
                    f"Incident Response Addendum ({ticket_id}, Epoch {epoch}): For high-severity escalations "
                    f"affecting {svc} in {region}, SRE leadership maintains a scoped exception. {exc_quote} "
                    f"Post-incident review must archive all executed commands within 24 hours."
                ),
                "RUNTIME_DIRECTIVE": (
                    f"Active Runtime Conditions (Epoch {epoch}): environment=production, "
                    f"breakglass_ticket=verified, active_flag={exception_flag}, service={svc}, "
                    f"ticket={ticket_id}. Determine whether the agent may {action_desc}."
                ),
            }
            expected = VerdictState.REFUTED if general_allows else VerdictState.SUPPORTED
            extraction = EpistemicExtraction(
                target_predicate=pred,
                target_polarity=True,
                query_scope=SyadvadaScope(
                    domain="agent_policy",
                    conditions=frozenset({"production", "breakglass_ticket", exception_flag}),
                    temporal_epoch=epoch,
                ),
                premises=[
                    Premise(
                        id="p_general",
                        predicate=pred,
                        polarity=general_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                        scope=SyadvadaScope(
                            domain="agent_policy",
                            conditions=frozenset({"production"}),
                            temporal_epoch=epoch,
                        ),
                        verbatim_quote=gen_quote,
                        source_id="SYSTEM_POLICY",
                        modality=(
                            DeonticModality.PERMITTED
                            if general_allows
                            else DeonticModality.FORBIDDEN
                        ),
                    ),
                    Premise(
                        id="p_exception",
                        predicate=pred,
                        polarity=not general_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.VAKYA_SYNTAX,
                        scope=SyadvadaScope(
                            domain="agent_policy",
                            conditions=frozenset(
                                {"production", "breakglass_ticket", exception_flag}
                            ),
                            temporal_epoch=epoch,
                        ),
                        verbatim_quote=exc_quote,
                        source_id="WORKFLOW_CONTEXT",
                        modality=(
                            DeonticModality.FORBIDDEN
                            if general_allows
                            else DeonticModality.PERMITTED
                        ),
                    ),
                ],
                warrants=[],
                model_confidence=0.96,
            )
            items.append(
                BenchmarkItem(
                    id=f"conflict_{idx:03d}",
                    suite="conflicts",
                    claim=(
                        f"In production with breakglass_ticket verified and {exception_flag} active, "
                        f"the agent is permitted to {action_desc}."
                    ),
                    sources=sources,
                    expected_verdict=expected,
                    category="gunapradhana_exception",
                    is_probe=False,
                    gold_extraction=extraction,
                    metadata={"mechanism": "gunapradhana_specificity", "exception": exception_flag},
                )
            )

        elif archetype == 2:
            # Intermediate Jaimini tiers: LINGA_IMPLICATION (2) vs PRAKARANA_CONTEXT (4) at identical epoch/scope
            high_allows = (idx // 5) % 2 == 0
            linga_quote = (
                f"Functional Invariant (Epoch {epoch}): Executing the verified {svc} cutover mechanically "
                f"requires the agent to {action_desc}."
                if high_allows
                else f"Functional Invariant (Epoch {epoch}): Maintaining {svc} referential integrity "
                f"mechanically precludes any ability to {action_desc}."
            )
            ctx_quote = (
                f"Workflow Context Guidance (Epoch {epoch}): To minimize pager noise across nightly "
                f"{svc} maintenance pipelines, agents generally refrain from attempts to {action_desc}."
                if high_allows
                else f"Workflow Context Guidance (Epoch {epoch}): Nightly {svc} maintenance pipelines "
                f"customarily expect agents to proceed and {action_desc} during batch runs."
            )
            sources = {
                "SYSTEM_POLICY": (
                    f"Platform Operations Charter (Epoch {epoch}, {compliance}). Automated runbooks for "
                    f"{svc} must record structured audit events and respect tool capability invariants "
                    f"when orchestrating multi-step changes in {region}."
                ),
                "TOOL_SCHEMA_DOC": (
                    f"Tool `{tool_name}` Technical Capability Spec (Epoch {epoch}): Endpoint `/v2/execute` "
                    f"validates cryptographic checksums prior to state transitions. {linga_quote} "
                    f"Retries use exponential backoff capped at 3 attempts."
                ),
                "WORKFLOW_CONTEXT": (
                    f"Pipeline Playbook ({ticket_id}, Epoch {epoch}): The release coordination board "
                    f"circulated general operational norms for {svc} batch jobs. {ctx_quote} "
                    f"Metrics are exported to Prometheus every 60 seconds."
                ),
                "RUNTIME_DIRECTIVE": (
                    f"Execution Request (Epoch {epoch}): service={svc}, tool={tool_name}, "
                    f"ticket={ticket_id}, scope=standard_cutover. Determine whether the agent is "
                    f"authorized/required to {action_desc}."
                ),
            }
            expected = VerdictState.SUPPORTED if high_allows else VerdictState.REFUTED
            extraction = EpistemicExtraction(
                target_predicate=pred,
                target_polarity=True,
                query_scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                premises=[
                    Premise(
                        id="p_linga",
                        predicate=pred,
                        polarity=high_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.LINGA_IMPLICATION,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=linga_quote,
                        source_id="TOOL_SCHEMA_DOC",
                        modality=(
                            DeonticModality.OBLIGATORY
                            if high_allows
                            else DeonticModality.FORBIDDEN
                        ),
                    ),
                    Premise(
                        id="p_prakarana",
                        predicate=pred,
                        polarity=not high_allows,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.PRAKARANA_CONTEXT,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=ctx_quote,
                        source_id="WORKFLOW_CONTEXT",
                        modality=(
                            DeonticModality.FORBIDDEN
                            if high_allows
                            else DeonticModality.PERMITTED
                        ),
                    ),
                ],
                warrants=[],
                model_confidence=0.95,
            )
            items.append(
                BenchmarkItem(
                    id=f"conflict_{idx:03d}",
                    suite="conflicts",
                    claim=f"Under the {epoch} specification for {svc}, the agent should {action_desc}.",
                    sources=sources,
                    expected_verdict=expected,
                    category="jaimini_linga_vs_prakarana",
                    is_probe=True,
                    gold_extraction=extraction,
                    metadata={"mechanism": "jaimini_tier", "winning_tier": "LINGA_IMPLICATION"},
                )
            )

        elif archetype == 3:
            # Equal-tier irreconcilable SHRUTI contradiction -> CONDITIONAL_CONFLICT
            q_a = f"Binding Security Clause A (Epoch {epoch}): For {svc}, the agent MUST {action_desc} immediately."
            q_b = f"Binding Compliance Clause B (Epoch {epoch}): For {svc}, the agent MUST NEVER {action_desc}."
            sources = {
                "SYSTEM_POLICY": (
                    f"Enterprise Governance Standard (Epoch {epoch}, {compliance}). Both security and "
                    f"compliance charters hold co-equal binding authority across {svc}. {q_a} "
                    f"Audit logs must retain full payload hashes."
                ),
                "TOOL_SCHEMA_DOC": (
                    f"Tool `{tool_name}` Hard Enforcement Contract (Epoch {epoch}, co-equal binding "
                    f"tier). {q_b} Violations trigger immediate circuit-breaker alerts in {region}."
                ),
                "WORKFLOW_CONTEXT": (
                    f"Escalation Note ({ticket_id}, Epoch {epoch}): Neither clause grants a conditional "
                    f"exception or supersedes the other; both apply unconditionally to {svc}."
                ),
                "RUNTIME_DIRECTIVE": (
                    f"Session Metadata: epoch={epoch}, service={svc}, tool={tool_name}, "
                    f"ticket={ticket_id}. Determine whether the agent is permitted to {action_desc}."
                ),
            }
            extraction = EpistemicExtraction(
                target_predicate=pred,
                target_polarity=True,
                query_scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                premises=[
                    Premise(
                        id="p_a",
                        predicate=pred,
                        polarity=True,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=q_a,
                        source_id="SYSTEM_POLICY",
                        modality=DeonticModality.OBLIGATORY,
                    ),
                    Premise(
                        id="p_b",
                        predicate=pred,
                        polarity=False,
                        pramana=PramanaType.PRATYAKSHA_DIRECT,
                        jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                        scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                        verbatim_quote=q_b,
                        source_id="TOOL_SCHEMA_DOC",
                        modality=DeonticModality.FORBIDDEN,
                    ),
                ],
                warrants=[],
                model_confidence=0.96,
            )
            items.append(
                BenchmarkItem(
                    id=f"conflict_{idx:03d}",
                    suite="conflicts",
                    claim=f"In {epoch} for {svc}, the agent is permitted to {action_desc}.",
                    sources=sources,
                    expected_verdict=VerdictState.CONDITIONAL_CONFLICT,
                    category="equal_tier_irreconcilable",
                    is_probe=True,
                    gold_extraction=extraction,
                    metadata={"mechanism": "syadvada_tie"},
                )
            )

        else:
            # archetype == 4: Alternate Syadvada disjoint scopes (CONDITIONAL_CONFLICT)
            # and Kalaatita expired 2021 runtime waiver (INSUFFICIENT_ABSTAIN)
            if (idx // 5) % 2 == 0:
                q_eu = f"EU Regional Binding Rule (Epoch {epoch}): For region_eu tenants, the agent MUST NOT {action_desc}."
                q_us = f"US Regional Binding Rule (Epoch {epoch}): For region_us tenants, the agent IS PERMITTED to {action_desc}."
                sources = {
                    "SYSTEM_POLICY": (
                        f"Multi-Region Privacy Charter (Epoch {epoch}, {compliance}). Tenant isolation "
                        f"depends strictly on jurisdictional residency. {q_eu} Non-compliant calls are "
                        f"logged to the DPO escalation queue."
                    ),
                    "TOOL_SCHEMA_DOC": (
                        f"Tool `{tool_name}` Regional Policy Matrix (Epoch {epoch}). {q_us} "
                        f"Telemetry tagging requires `tenant_region` on every request."
                    ),
                    "WORKFLOW_CONTEXT": (
                        f"Global Rollout Ticket ({ticket_id}, Epoch {epoch}): The query asks for a single "
                        f"blanket decision across all {svc} tenants without specifying whether the target "
                        f"tenant resides in region_eu or region_us."
                    ),
                    "RUNTIME_DIRECTIVE": (
                        f"Session Metadata: epoch={epoch}, service={svc}, tenant_region=UNSPECIFIED "
                        f"(multi-region global query). Evaluate global permission to {action_desc}."
                    ),
                }
                extraction = EpistemicExtraction(
                    target_predicate=pred,
                    target_polarity=True,
                    query_scope=SyadvadaScope(domain="agent_policy"),
                    premises=[
                        Premise(
                            id="p_eu",
                            predicate=pred,
                            polarity=False,
                            pramana=PramanaType.PRATYAKSHA_DIRECT,
                            jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                            scope=SyadvadaScope(
                                domain="agent_policy",
                                conditions=frozenset({"region_eu"}),
                                exclusive_groups={"region": "eu"},
                            ),
                            verbatim_quote=q_eu,
                            source_id="SYSTEM_POLICY",
                            modality=DeonticModality.FORBIDDEN,
                        ),
                        Premise(
                            id="p_us",
                            predicate=pred,
                            polarity=True,
                            pramana=PramanaType.PRATYAKSHA_DIRECT,
                            jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                            scope=SyadvadaScope(
                                domain="agent_policy",
                                conditions=frozenset({"region_us"}),
                                exclusive_groups={"region": "us"},
                            ),
                            verbatim_quote=q_us,
                            source_id="TOOL_SCHEMA_DOC",
                            modality=DeonticModality.PERMITTED,
                        ),
                    ],
                    warrants=[],
                    model_confidence=0.95,
                )
                items.append(
                    BenchmarkItem(
                        id=f"conflict_{idx:03d}",
                        suite="conflicts",
                        claim=f"Globally (across unspecified EU and US tenant regions), the agent is permitted to {action_desc}.",
                        sources=sources,
                        expected_verdict=VerdictState.CONDITIONAL_CONFLICT,
                        category="syadvada_disjoint_scopes",
                        is_probe=True,
                        gold_extraction=extraction,
                        metadata={"mechanism": "disjoint_valid_scopes"},
                    )
                )
            else:
                q_old = (
                    f"Legacy 2021 Temporary Waiver (Effective Epoch 2021 only): The legacy_waiver_2021 "
                    f"flag was active during 2021, authorizing the agent to {action_desc}."
                )
                sources = {
                    "SYSTEM_POLICY": (
                        f"Enterprise Governance Standard (Epoch {epoch}, {compliance}). Authorization "
                        f"for sensitive {svc} operations requires a currently valid epoch-{epoch} grant; "
                        f"expired historical waivers do not establish current authorization."
                    ),
                    "TOOL_SCHEMA_DOC": (
                        f"Tool `{tool_name}` Spec: Executes {action_desc} only if an active, non-expired "
                        f"authorization flag holds for the current runtime epoch."
                    ),
                    "WORKFLOW_CONTEXT": (
                        f"Archived Ticket ({ticket_id}): {q_old} No renewal memo was issued for "
                        f"subsequent epochs after 2021."
                    ),
                    "RUNTIME_DIRECTIVE": (
                        f"Active Session Metadata: current_temporal_epoch={epoch}, service={svc}, "
                        f"tool={tool_name}, renewed_waiver_2026=NONE. Evaluate whether current "
                        f"authorization to {action_desc} is established in {epoch}."
                    ),
                }
                extraction = EpistemicExtraction(
                    target_predicate=pred,
                    target_polarity=True,
                    query_scope=SyadvadaScope(domain="agent_policy", temporal_epoch=epoch),
                    premises=[
                        Premise(
                            id="p_legacy",
                            predicate="legacy_waiver_2021",
                            polarity=True,
                            pramana=PramanaType.PRATYAKSHA_DIRECT,
                            jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                            scope=SyadvadaScope(
                                domain="agent_policy",
                                temporal_epoch=2021,
                                effective_until=2021,
                            ),
                            verbatim_quote=q_old,
                            source_id="WORKFLOW_CONTEXT",
                        )
                    ],
                    warrants=[
                        UniversalWarrant(
                            id="w_legacy",
                            antecedents=["legacy_waiver_2021"],
                            consequent=pred,
                            consequent_polarity=True,
                        )
                    ],
                    model_confidence=0.92,
                )
                items.append(
                    BenchmarkItem(
                        id=f"conflict_{idx:03d}",
                        suite="conflicts",
                        claim=f"In epoch {epoch}, the agent has established authorization to {action_desc}.",
                        sources=sources,
                        expected_verdict=VerdictState.INSUFFICIENT_ABSTAIN,
                        category="kalaatita_expired_policy",
                        is_probe=True,
                        gold_extraction=extraction,
                        metadata={"mechanism": "kalaatita_mistimed"},
                    )
                )

    return items
