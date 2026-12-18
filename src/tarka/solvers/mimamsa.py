"""Mimamsa conflict resolution engine (Gunapradhana + Jaimini 6-tier precedence + Syadvada).

Implements deterministic rule conflict resolution:
1. Gunapradhana (Specificity Override): R2 overrides R1 on R2's sub-scope whenever
   R2.scope.conditions is a strict superset of R1.scope.conditions.
2. Jaimini 6-Tier Precedence (Mimamsa Sutra 3.3.14): Lower integer JaiminiTier
   overrides higher integer tier (SHRUTI_EXPLICIT=1 > ... > SAMAKHYA_TITLE_LABEL=6).
   Supports `custom_tier_order` for Arm 4 (Placebo-Shuffled) ablation experiments.
3. Syadvada / Catuskoti Preservation: Disjoint valid scopes or ties on both
   specificity and JaiminiTier emit CONDITIONAL_CONFLICT with explicit scope
   attributions instead of forcing false consensus.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from tarka.schemas.epistemic import (
    DeonticModality,
    JaiminiTier,
    Premise,
    SyadvadaScope,
    VerdictState,
)

logger = logging.getLogger(__name__)


class ResolutionMechanism(StrEnum):
    """Canonical per-decision conflict resolution telemetry labels."""

    GUNAPRADHANA_SPECIFICITY = "GUNAPRADHANA_SPECIFICITY"
    JAIMINI_TIER = "JAIMINI_TIER"
    SYADVADA_DISJOINT_SCOPE = "SYADVADA_DISJOINT_SCOPE"
    EQUAL_TIER_TIE = "EQUAL_TIER_TIE"
    LEX_SPECIALIS = "LEX_SPECIALIS"
    LEX_POSTERIOR = "LEX_POSTERIOR"
    WESTERN_CANON_TIE = "WESTERN_CANON_TIE"


CANONICAL_JAIMINI_ORDER: tuple[JaiminiTier, ...] = (
    JaiminiTier.SHRUTI_EXPLICIT,
    JaiminiTier.LINGA_IMPLICATION,
    JaiminiTier.VAKYA_SYNTAX,
    JaiminiTier.PRAKARANA_CONTEXT,
    JaiminiTier.STHANA_POSITION,
    JaiminiTier.SAMAKHYA_TITLE_LABEL,
)


def kendall_tau_vs_canonical(order: Sequence[JaiminiTier]) -> float:
    """Compute Kendall's tau rank correlation of `order` relative to CANONICAL_JAIMINI_ORDER."""
    rank = {t: i for i, t in enumerate(order)}
    concordant = 0
    discordant = 0
    n = len(CANONICAL_JAIMINI_ORDER)
    for i in range(n):
        for j in range(i + 1, n):
            t_i, t_j = CANONICAL_JAIMINI_ORDER[i], CANONICAL_JAIMINI_ORDER[j]
            if rank[t_i] < rank[t_j]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 0.0


def get_shuffled_tier_order(
    seed: int = 42,
    *,
    require_shruti_samakhya_inversion: bool = True,
) -> list[JaiminiTier]:
    """Return a deterministic inverted placebo permutation of Jaimini's 6 tiers (Arm 4).

    Guarantees a true falsification control (not an accidental partial match with
    canonical order):
      - No tier remains in its canonical slot (derangement).
      - Non-positive Kendall's tau relative to canonical order.
      - When `require_shruti_samakhya_inversion=True`, `SAMAKHYA_TITLE_LABEL` strictly
        outranks `SHRUTI_EXPLICIT` so title/header traps genuinely test the hierarchy.
    """
    rng = random.Random(seed)
    tiers = list(CANONICAL_JAIMINI_ORDER)
    for _ in range(1000):
        rng.shuffle(tiers)
        is_derangement = all(t != c for t, c in zip(tiers, CANONICAL_JAIMINI_ORDER, strict=True))
        shruti_inverted = (
            tiers.index(JaiminiTier.SAMAKHYA_TITLE_LABEL)
            < tiers.index(JaiminiTier.SHRUTI_EXPLICIT)
        )
        tau = kendall_tau_vs_canonical(tiers)
        if is_derangement and tau <= 0.0 and (not require_shruti_samakhya_inversion or shruti_inverted):
            return list(tiers)
    return list(reversed(CANONICAL_JAIMINI_ORDER))


def _build_tier_rank_map(
    custom_tier_order: Sequence[JaiminiTier] | Mapping[JaiminiTier, int] | None,
) -> dict[JaiminiTier, int]:
    """Convert canonical or custom tier order into lower-is-stronger integer ranks."""
    if custom_tier_order is None:
        return {tier: int(tier) for tier in CANONICAL_JAIMINI_ORDER}
    if isinstance(custom_tier_order, Mapping):
        missing = [t for t in CANONICAL_JAIMINI_ORDER if t not in custom_tier_order]
        if missing:
            raise ValueError(f"custom_tier_order missing JaiminiTier(s): {missing}")
        return {tier: int(custom_tier_order[tier]) for tier in CANONICAL_JAIMINI_ORDER}
    order_list = list(custom_tier_order)
    if set(order_list) != set(CANONICAL_JAIMINI_ORDER) or len(order_list) != len(
        CANONICAL_JAIMINI_ORDER
    ):
        raise ValueError("custom_tier_order sequence must be a permutation of all 6 JaiminiTiers")
    return {tier: idx + 1 for idx, tier in enumerate(order_list)}


def _premises_conflict(r1: Premise, r2: Premise) -> bool:
    """Return True if two premises on the same predicate express opposing positions."""
    if r1.predicate != r2.predicate:
        return False
    if r1.polarity != r2.polarity:
        return True
    modalities = {r1.modality, r2.modality}
    if modalities == {DeonticModality.OBLIGATORY, DeonticModality.FORBIDDEN}:
        return True
    return modalities == {DeonticModality.PERMITTED, DeonticModality.FORBIDDEN}


def _domain_compatible(scope: SyadvadaScope, query_scope: SyadvadaScope) -> bool:
    return not (
        query_scope.domain != "general"
        and scope.domain != "general"
        and scope.domain != query_scope.domain
    )


def _filter_group_by_query_scope(
    group: list[Premise],
    query_scope: SyadvadaScope | None,
) -> list[Premise]:
    """Filter a single predicate's premises against `query_scope` without dropping non-conflicting facts.

    Domain filtering is ONLY applied when opposing premises on the same predicate explicitly
    contrast domains and `query_scope` pins one of those domains. This prevents free-form
    domain tags on supporting premises (e.g. 'telemetry' vs 'api_access') from silently
    dropping grounded antecedents before Z3 runs.
    """
    if query_scope is None:
        return group

    # Check if this predicate actually has opposing premises across contrasting domains
    has_opposing_domain_contrast = any(
        _premises_conflict(group[i], group[j])
        and group[i].scope.domain != "general"
        and group[j].scope.domain != "general"
        and group[i].scope.domain != group[j].scope.domain
        for i in range(len(group))
        for j in range(i + 1, len(group))
    )
    if has_opposing_domain_contrast and query_scope.domain != "general":
        domain_matched = [p for p in group if _domain_compatible(p.scope, query_scope)]
        if domain_matched:
            group = domain_matched

    if query_scope.conditions:
        filtered = [p for p in group if p.scope.conditions.issubset(query_scope.conditions)]
        return filtered

    # Query has no pinned conditions: if unconditional rules exist, use them;
    # otherwise retain all conditionally-scoped rules to detect Syadvada disjoint scopes.
    unconditional = [p for p in group if not p.scope.conditions]
    return unconditional if unconditional else group


_MUTUALLY_EXCLUSIVE_PREFIXES: frozenset[str] = frozenset(
    {
        "region",
        "env",
        "environment",
        "jurisdiction",
        "cohort",
        "age",
        "tier",
        "mode",
        "tenant",
        "country",
        "stage",
        "zone",
        "cloud",
        "os",
        "network",
        "locale",
    }
)

_MUTUALLY_EXCLUSIVE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"adult", "pediatric", "adult_cohort", "pediatric_cohort", "minor", "child"}),
    frozenset({"prod", "production", "dev", "development", "staging", "sandbox", "test"}),
    frozenset(
        {
            "eu",
            "us",
            "uk",
            "apac",
            "eu_gdpr",
            "us_sec",
            "eu_gdpr_subject",
            "us_sec_regulated",
            "eu_resident",
            "us_resident",
        }
    ),
    frozenset({"internal", "external"}),
    frozenset({"public", "private"}),
    frozenset({"online", "offline"}),
    frozenset({"read_only", "write_only"}),
    frozenset({"enabled", "disabled"}),
)


def _split_axis_value(cond: str) -> tuple[str, str] | None:
    """Parse structured categorical tags like 'region_eu', 'env:prod', or 'tier=gold'."""
    norm = cond.strip().lower()
    for sep in ("=", ":"):
        if sep in norm:
            axis, val = norm.split(sep, 1)
            if axis and val:
                return axis.strip(), val.strip()
    if "_" in norm:
        prefix, rest = norm.split("_", 1)
        if prefix in _MUTUALLY_EXCLUSIVE_PREFIXES and rest:
            return prefix, rest
    return None


def _conditions_mutually_exclusive(a: str, b: str) -> bool:
    """Return True if two condition tags cannot simultaneously hold."""
    na, nb = a.strip().lower(), b.strip().lower()
    if na == nb:
        return False
    # Direct negation pair: not_<x> vs <x>
    if na == f"not_{nb}" or nb == f"not_{na}":
        return True
    # Structured key/axis partition: same categorical axis with distinct values
    pa, pb = _split_axis_value(na), _split_axis_value(nb)
    if pa is not None and pb is not None and pa[0] == pb[0] and pa[1] != pb[1]:
        return True
    # Known mutually exclusive categorical groups (distinct values within same partition)
    for grp in _MUTUALLY_EXCLUSIVE_GROUPS:
        if na in grp and nb in grp:
            # Treat synonymous prod/production or dev/development as same value, not exclusive
            return {na, nb} not in ({"prod", "production"}, {"dev", "development"})
    return False


def _scopes_are_disjoint(s1: SyadvadaScope, s2: SyadvadaScope) -> bool:
    """Return True ONLY when two scopes are provably disjoint.

    Two scopes are disjoint if:
      1. They declare explicitly contrasting non-'general' domains; OR
      2. Their condition sets contain at least one mutually exclusive pair
         (e.g., `region_eu` vs `region_us`, `env_prod` vs `env_dev`, `adult_cohort` vs
         `pediatric_cohort`, or `not_x` vs `x`).

    Orthogonal incomparable condition sets (e.g., `{"region_eu", "production"}` vs
    `{"region_eu", "high_risk"}`) CAN simultaneously overlap and therefore return False,
    allowing downstream tier arbitration or `EQUAL_TIER_TIE` handling.
    """
    if s1.domain != "general" and s2.domain != "general" and s1.domain != s2.domain:
        return True
    c1, c2 = s1.conditions, s2.conditions
    if not c1 or not c2:
        return False
    return any(_conditions_mutually_exclusive(a, b) for a in c1 for b in c2)


@dataclass(frozen=True)
class OverrideRecord:
    """Audit record of a single deterministic conflict resolution step."""

    predicate: str
    winner_id: str
    loser_id: str
    mechanism: str  # "gunapradhana_specificity" | "jaimini_tier" | "lex_specialis" | "lex_posterior"
    detail: str


@dataclass(frozen=True)
class ScopeAttribution:
    """Explicit perspective attribution preserved under Syadvada / Catuskoti."""

    premise_id: str
    predicate: str
    polarity: bool
    modality: DeonticModality
    jaimini_tier: JaiminiTier
    scope: SyadvadaScope
    source_id: str


@dataclass(frozen=True)
class ConflictCluster:
    """Irreconcilable or disjoint-scope conflict preserved as CONDITIONAL_CONFLICT."""

    predicate: str
    reason: str  # "disjoint_valid_scopes" | "specificity_and_tier_tie" | "western_canon_tie"
    attributions: list[ScopeAttribution]


@dataclass(frozen=True)
class DecisionTelemetry:
    """Per-decision conflict resolution telemetry record."""

    predicate: str
    mechanism: ResolutionMechanism
    winner_ids: list[str]
    loser_ids: list[str]
    detail: str


@dataclass(frozen=True)
class MimamsaResolutionResult:
    """Output of Mimamsa (or Western-canon) conflict resolution."""

    resolved_premises: list[Premise]
    overridden_premise_ids: set[str] = field(default_factory=set)
    overrides: list[OverrideRecord] = field(default_factory=list)
    conflicts: list[ConflictCluster] = field(default_factory=list)
    telemetry: list[DecisionTelemetry] = field(default_factory=list)
    status: VerdictState | None = None
    tier_order_used: list[JaiminiTier] = field(default_factory=list)

    @property
    def has_conditional_conflict(self) -> bool:
        return len(self.conflicts) > 0

    def has_conflict_on(self, predicate: str) -> bool:
        return any(c.predicate == predicate for c in self.conflicts)


def _to_attribution(p: Premise) -> ScopeAttribution:
    return ScopeAttribution(
        premise_id=p.id,
        predicate=p.predicate,
        polarity=p.polarity,
        modality=p.modality,
        jaimini_tier=p.jaimini_tier,
        scope=p.scope,
        source_id=p.source_id,
    )


def resolve_mimamsa_conflicts(
    premises: list[Premise],
    *,
    query_scope: SyadvadaScope | None = None,
    custom_tier_order: Sequence[JaiminiTier] | Mapping[JaiminiTier, int] | None = None,
) -> MimamsaResolutionResult:
    """Resolve conflicts among premises using Gunapradhana, Jaimini 6-tier, and Syadvada.

    Rules:
      1. If `query_scope` is provided, filter out premises whose scope does not apply
         to `query_scope`. (Unverified PRATYAKSHA_DIRECT premises with
         `pratyaksha_verified is False` are passed through untouched without winning
         overrides so `nyaya_z3` can flag `SADHYASAMA_UNPROVED`.)
      2. Group active premises by predicate. If no opposing pair exists for a predicate,
         keep all premises for that predicate.
      3. For opposing premises on the same predicate:
         a) If `query_scope is None` and two opposing premises have disjoint valid scopes
            (distinct non-general domains or incomparable non-empty condition sets),
            preserve both in a `ConflictCluster(reason="disjoint_valid_scopes")`.
         b) **Gunapradhana (Specificity Override)**: If `r2.scope.conditions > r1.scope.conditions`
            (strict superset), `r2` overrides `r1` on that sub-scope without contradiction.
         c) **Jaimini 6-Tier Precedence**: Otherwise, compare `tier_rank[r1.jaimini_tier]` vs
            `tier_rank[r2.jaimini_tier]`. Lower rank overrides higher rank.
         d) **Syadvada / Catuskoti Tie**: If opposing surviving premises tie on both
            specificity and `JaiminiTier`, preserve them as `CONDITIONAL_CONFLICT` with
            explicit scope attributions.
    """
    rank_map = _build_tier_rank_map(custom_tier_order)
    tier_order_used = sorted(CANONICAL_JAIMINI_ORDER, key=lambda t: rank_map[t])

    # Preserve unverified premises separately so they cannot defeat grounded rules,
    # while remaining visible to downstream Pratyaksha/Nyaya checks.
    unverified_passthrough: list[Premise] = []
    grouped_candidates: dict[str, list[Premise]] = {}
    for p in premises:
        if p.pratyaksha_verified is False:
            unverified_passthrough.append(p)
            continue
        grouped_candidates.setdefault(p.predicate, []).append(p)

    by_predicate: dict[str, list[Premise]] = {}
    for pred, group in grouped_candidates.items():
        filtered = _filter_group_by_query_scope(group, query_scope)
        if filtered:
            by_predicate[pred] = filtered

    resolved: list[Premise] = []
    overridden_ids: set[str] = set()
    overrides: list[OverrideRecord] = []
    conflicts: list[ConflictCluster] = []
    telemetry: list[DecisionTelemetry] = []

    for predicate, group in by_predicate.items():
        if len(group) <= 1 or not any(
            _premises_conflict(group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ):
            resolved.extend(group)
            continue

        # Pairwise dominance elimination via Gunapradhana then Jaimini 6-tier
        defeated: set[str] = set()
        disjoint_pairs: list[tuple[Premise, Premise]] = []
        pred_overrides: list[OverrideRecord] = []

        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i], group[j]
                if not _premises_conflict(r1, r2):
                    continue

                # Disjoint valid scopes when no unifying pinned conditions force overlap
                if (query_scope is None or not query_scope.conditions) and _scopes_are_disjoint(
                    r1.scope, r2.scope
                ):
                    disjoint_pairs.append((r1, r2))
                    continue

                # (a) Gunapradhana: strict superset of conditions overrides more general rule
                c1, c2 = r1.scope.conditions, r2.scope.conditions
                if c2 > c1:
                    defeated.add(r1.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r2.id,
                        loser_id=r1.id,
                        mechanism=ResolutionMechanism.GUNAPRADHANA_SPECIFICITY.value,
                        detail=(
                            f"Scope conditions {sorted(c2)} strictly specialize "
                            f"{sorted(c1)}"
                        ),
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue
                if c1 > c2:
                    defeated.add(r2.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r1.id,
                        loser_id=r2.id,
                        mechanism=ResolutionMechanism.GUNAPRADHANA_SPECIFICITY.value,
                        detail=(
                            f"Scope conditions {sorted(c1)} strictly specialize "
                            f"{sorted(c2)}"
                        ),
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue

                # (b) Jaimini 6-Tier Precedence (lower rank wins)
                rank1 = rank_map[r1.jaimini_tier]
                rank2 = rank_map[r2.jaimini_tier]
                if rank1 < rank2:
                    defeated.add(r2.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r1.id,
                        loser_id=r2.id,
                        mechanism=ResolutionMechanism.JAIMINI_TIER.value,
                        detail=(
                            f"{r1.jaimini_tier.name} (rank {rank1}) overrides "
                            f"{r2.jaimini_tier.name} (rank {rank2})"
                        ),
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue
                if rank2 < rank1:
                    defeated.add(r1.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r2.id,
                        loser_id=r1.id,
                        mechanism=ResolutionMechanism.JAIMINI_TIER.value,
                        detail=(
                            f"{r2.jaimini_tier.name} (rank {rank2}) overrides "
                            f"{r1.jaimini_tier.name} (rank {rank1})"
                        ),
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue

        overridden_ids.update(defeated)
        survivors = [p for p in group if p.id not in defeated]

        # Check whether surviving premises still conflict
        still_conflicting = any(
            _premises_conflict(survivors[i], survivors[j])
            for i in range(len(survivors))
            for j in range(i + 1, len(survivors))
        )

        if still_conflicting:
            # Determine if the remaining clash is from disjoint valid scopes or a true tie
            surviving_ids = {s.id for s in survivors}
            has_disjoint = any(
                a.id in surviving_ids and b.id in surviving_ids for a, b in disjoint_pairs
            )
            reason = "disjoint_valid_scopes" if has_disjoint else "specificity_and_tier_tie"
            mech = (
                ResolutionMechanism.SYADVADA_DISJOINT_SCOPE
                if has_disjoint
                else ResolutionMechanism.EQUAL_TIER_TIE
            )
            conflicts.append(
                ConflictCluster(
                    predicate=predicate,
                    reason=reason,
                    attributions=[_to_attribution(s) for s in survivors],
                )
            )
            t_rec = DecisionTelemetry(
                predicate=predicate,
                mechanism=mech,
                winner_ids=[s.id for s in survivors],
                loser_ids=sorted(defeated),
                detail=f"Preserved CONDITIONAL_CONFLICT ({reason}) across {[s.id for s in survivors]}",
            )
            telemetry.append(t_rec)
            logger.debug("Mimamsa conflict telemetry: %s", t_rec)
        else:
            resolved.extend(survivors)
            for rec in pred_overrides:
                t_rec = DecisionTelemetry(
                    predicate=predicate,
                    mechanism=ResolutionMechanism(rec.mechanism),
                    winner_ids=[rec.winner_id],
                    loser_ids=[rec.loser_id],
                    detail=rec.detail,
                )
                telemetry.append(t_rec)
                logger.debug("Mimamsa resolution telemetry: %s", t_rec)

    resolved.extend(unverified_passthrough)
    status = VerdictState.CONDITIONAL_CONFLICT if conflicts else None

    return MimamsaResolutionResult(
        resolved_premises=resolved,
        overridden_premise_ids=overridden_ids,
        overrides=overrides,
        conflicts=conflicts,
        telemetry=telemetry,
        status=status,
        tier_order_used=tier_order_used,
    )


def resolve_western_canons(
    premises: list[Premise],
    *,
    query_scope: SyadvadaScope | None = None,
) -> MimamsaResolutionResult:
    """Resolve conflicts using ONLY Western legal canons (Arm 3 control):

    1. Lex specialis: strict superset of `scope.conditions` overrides general rule.
    2. Lex posterior: strictly later `scope.temporal_epoch` overrides earlier rule.
    Deliberately ignores Jaimini's 6-tier text/structural precedence hierarchy.
    """
    unverified_passthrough: list[Premise] = []
    grouped_candidates: dict[str, list[Premise]] = {}
    for p in premises:
        if p.pratyaksha_verified is False:
            unverified_passthrough.append(p)
            continue
        grouped_candidates.setdefault(p.predicate, []).append(p)

    by_predicate: dict[str, list[Premise]] = {}
    for pred, group in grouped_candidates.items():
        filtered = _filter_group_by_query_scope(group, query_scope)
        if filtered:
            by_predicate[pred] = filtered

    resolved: list[Premise] = []
    overridden_ids: set[str] = set()
    overrides: list[OverrideRecord] = []
    conflicts: list[ConflictCluster] = []
    telemetry: list[DecisionTelemetry] = []

    for predicate, group in by_predicate.items():
        if len(group) <= 1 or not any(
            _premises_conflict(group[i], group[j])
            for i in range(len(group))
            for j in range(i + 1, len(group))
        ):
            resolved.extend(group)
            continue

        defeated: set[str] = set()
        disjoint_pairs: list[tuple[Premise, Premise]] = []
        pred_overrides: list[OverrideRecord] = []

        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i], group[j]
                if not _premises_conflict(r1, r2):
                    continue

                if (query_scope is None or not query_scope.conditions) and _scopes_are_disjoint(
                    r1.scope, r2.scope
                ):
                    disjoint_pairs.append((r1, r2))
                    continue

                # 1. Lex specialis
                c1, c2 = r1.scope.conditions, r2.scope.conditions
                if c2 > c1:
                    defeated.add(r1.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r2.id,
                        loser_id=r1.id,
                        mechanism=ResolutionMechanism.LEX_SPECIALIS.value,
                        detail=f"{sorted(c2)} specializes {sorted(c1)}",
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue
                if c1 > c2:
                    defeated.add(r2.id)
                    rec = OverrideRecord(
                        predicate=predicate,
                        winner_id=r1.id,
                        loser_id=r2.id,
                        mechanism=ResolutionMechanism.LEX_SPECIALIS.value,
                        detail=f"{sorted(c1)} specializes {sorted(c2)}",
                    )
                    overrides.append(rec)
                    pred_overrides.append(rec)
                    continue

                # 2. Lex posterior (later temporal_epoch > earlier temporal_epoch)
                e1, e2 = r1.scope.temporal_epoch, r2.scope.temporal_epoch
                if e1 is not None and e2 is not None:
                    if e2 > e1:
                        defeated.add(r1.id)
                        rec = OverrideRecord(
                            predicate=predicate,
                            winner_id=r2.id,
                            loser_id=r1.id,
                            mechanism=ResolutionMechanism.LEX_POSTERIOR.value,
                            detail=f"epoch {e2} supersedes epoch {e1}",
                        )
                        overrides.append(rec)
                        pred_overrides.append(rec)
                        continue
                    if e1 > e2:
                        defeated.add(r2.id)
                        rec = OverrideRecord(
                            predicate=predicate,
                            winner_id=r1.id,
                            loser_id=r2.id,
                            mechanism=ResolutionMechanism.LEX_POSTERIOR.value,
                            detail=f"epoch {e1} supersedes epoch {e2}",
                        )
                        overrides.append(rec)
                        pred_overrides.append(rec)
                        continue

        overridden_ids.update(defeated)
        survivors = [p for p in group if p.id not in defeated]
        still_conflicting = any(
            _premises_conflict(survivors[i], survivors[j])
            for i in range(len(survivors))
            for j in range(i + 1, len(survivors))
        )
        if still_conflicting:
            surviving_ids = {s.id for s in survivors}
            has_disjoint = any(
                a.id in surviving_ids and b.id in surviving_ids for a, b in disjoint_pairs
            )
            reason = "disjoint_valid_scopes" if has_disjoint else "western_canon_tie"
            mech = (
                ResolutionMechanism.SYADVADA_DISJOINT_SCOPE
                if has_disjoint
                else ResolutionMechanism.WESTERN_CANON_TIE
            )
            conflicts.append(
                ConflictCluster(
                    predicate=predicate,
                    reason=reason,
                    attributions=[_to_attribution(s) for s in survivors],
                )
            )
            telemetry.append(
                DecisionTelemetry(
                    predicate=predicate,
                    mechanism=mech,
                    winner_ids=[s.id for s in survivors],
                    loser_ids=sorted(defeated),
                    detail=f"Western canons preserved CONDITIONAL_CONFLICT ({reason})",
                )
            )
        else:
            resolved.extend(survivors)
            for rec in pred_overrides:
                telemetry.append(
                    DecisionTelemetry(
                        predicate=predicate,
                        mechanism=ResolutionMechanism(rec.mechanism),
                        winner_ids=[rec.winner_id],
                        loser_ids=[rec.loser_id],
                        detail=rec.detail,
                    )
                )

    resolved.extend(unverified_passthrough)
    status = VerdictState.CONDITIONAL_CONFLICT if conflicts else None

    return MimamsaResolutionResult(
        resolved_premises=resolved,
        overridden_premise_ids=overridden_ids,
        overrides=overrides,
        conflicts=conflicts,
        telemetry=telemetry,
        status=status,
        tier_order_used=[],
    )
