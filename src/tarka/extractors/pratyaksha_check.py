"""Deterministic Pratyaksha (direct observation / verbatim text span) verifier.

Any Premise tagged PramanaType.PRATYAKSHA_DIRECT MUST match the raw text of
its cited source_id via exact or whitespace/punctuation-normalized span check.
If verification fails, the premise is flagged (pratyaksha_verified=False) and
reported as SADHYASAMA_UNPROVED so downstream solvers cannot treat hallucinated
citations as grounded axioms.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from tarka.schemas.epistemic import HetvabhasaFlag, PramanaType, Premise

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize unicode, case, punctuation, and whitespace for span matching."""
    nfkc = unicodedata.normalize("NFKC", text).lower()
    no_punct = _NON_ALNUM_RE.sub(" ", nfkc)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def normalize_whitespace(text: str) -> str:
    """Case-insensitive whitespace normalization preserving punctuation."""
    nfkc = unicodedata.normalize("NFKC", text).lower()
    return _WHITESPACE_RE.sub(" ", nfkc).strip()


def verify_quote_in_source(
    quote: str | None,
    source_text: str | None,
    *,
    min_token_overlap: float = 0.95,
) -> tuple[bool, str]:
    """Deterministically verify whether `quote` appears in `source_text`.

    Returns (is_verified, match_mode).
    match_mode is one of:
      - "exact": exact substring match
      - "normalized_ws": case/whitespace-normalized substring match
      - "normalized_tokens": contiguous token-span match after punctuation stripping
      - "missing_quote" / "missing_source" / "mismatch"
    """
    if quote is None or not quote.strip():
        return False, "missing_quote"
    if source_text is None or not source_text.strip():
        return False, "missing_source"

    stripped_quote = quote.strip()
    if stripped_quote in source_text:
        return True, "exact"

    norm_ws_q = normalize_whitespace(stripped_quote)
    norm_ws_s = normalize_whitespace(source_text)
    if norm_ws_q and norm_ws_q in norm_ws_s:
        return True, "normalized_ws"

    norm_q = normalize_text(stripped_quote)
    norm_s = normalize_text(source_text)
    if not norm_q:
        return False, "missing_quote"

    if norm_q in norm_s:
        return True, "normalized_tokens"

    # Strict contiguous n-gram window check for minor OCR/hyphenation variance
    q_tokens = norm_q.split()
    s_tokens = norm_s.split()
    if len(q_tokens) >= 4 and len(s_tokens) >= len(q_tokens):
        window = len(q_tokens)
        q_set = set(q_tokens)
        for idx in range(len(s_tokens) - window + 1):
            slice_tokens = s_tokens[idx : idx + window]
            # Require high ordered token match in the window
            matches = sum(1 for a, b in zip(q_tokens, slice_tokens, strict=True) if a == b)
            if matches / window >= min_token_overlap:
                return True, "ordered_window"
            # Also allow minor single-token insertion/deletion via set overlap with boundary anchor
            if (
                slice_tokens[0] == q_tokens[0]
                and slice_tokens[-1] == q_tokens[-1]
                and len(q_set.intersection(slice_tokens)) / len(q_set) >= min_token_overlap
            ):
                return True, "anchored_window"

    return False, "mismatch"


@dataclass(frozen=True)
class PratyakshaCheckItem:
    """Verification outcome for a single premise."""

    premise_id: str
    source_id: str
    verified: bool
    match_mode: str
    downgraded: bool = False


@dataclass(frozen=True)
class PratyakshaReport:
    """Aggregate verification report for a batch of premises."""

    verified_premises: list[Premise]
    items: list[PratyakshaCheckItem] = field(default_factory=list)
    flags: list[HetvabhasaFlag] = field(default_factory=list)
    failed_premise_ids: list[str] = field(default_factory=list)

    @property
    def all_verified(self) -> bool:
        return len(self.failed_premise_ids) == 0


def verify_premises_pratyaksha(
    premises: list[Premise],
    sources: dict[str, str],
    *,
    downgrade_unverified: bool = False,
) -> PratyakshaReport:
    """Verify every PRATYAKSHA_DIRECT and SHABDA_AXIOM premise against raw source texts.

    In classical Nyaya, both Pratyaksha (direct observation) and Shabda (verbal testimony /
    apta-vakya) must be grounded in an explicit textual statement from `sources`. Universal
    inference rules belong in `UniversalWarrant` (Vyapti), not unquoted atomic premises.

    Args:
        premises: Extracted premises to verify.
        sources: Mapping from source_id -> raw source document text.
        downgrade_unverified: If True, downgrade failed premises to ANUMANA_INFERRED in
            addition to setting pratyaksha_verified=False.

    Returns:
        PratyakshaReport containing updated Premise copies, per-premise audit
        items, failed premise IDs, and SADHYASAMA_UNPROVED flag if any failed.
    """
    updated: list[Premise] = []
    items: list[PratyakshaCheckItem] = []
    failed_ids: list[str] = []

    for premise in premises:
        if premise.pramana not in {PramanaType.PRATYAKSHA_DIRECT, PramanaType.SHABDA_AXIOM}:
            updated.append(premise.model_copy())
            continue

        source_text = sources.get(premise.source_id)
        ok, mode = verify_quote_in_source(premise.verbatim_quote, source_text)

        if ok:
            updated.append(premise.model_copy(update={"pratyaksha_verified": True}))
            items.append(
                PratyakshaCheckItem(
                    premise_id=premise.id,
                    source_id=premise.source_id,
                    verified=True,
                    match_mode=mode,
                )
            )
        else:
            failed_ids.append(premise.id)
            update_fields: dict[str, object] = {"pratyaksha_verified": False}
            if downgrade_unverified:
                update_fields["pramana"] = PramanaType.ANUMANA_INFERRED
            updated.append(premise.model_copy(update=update_fields))
            items.append(
                PratyakshaCheckItem(
                    premise_id=premise.id,
                    source_id=premise.source_id,
                    verified=False,
                    match_mode=mode,
                    downgraded=downgrade_unverified,
                )
            )

    flags = [HetvabhasaFlag.SADHYASAMA_UNPROVED] if failed_ids else []
    return PratyakshaReport(
        verified_premises=updated,
        items=items,
        flags=flags,
        failed_premise_ids=failed_ids,
    )
