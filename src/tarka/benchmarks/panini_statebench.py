"""Panini-StateBench: De-lexicalized two-pass algorithmic state-tracking benchmark.

Generates deterministic multi-step state-transformation items from real
`ambuda-org/vidyut` (`vidyut.prakriya.Vyakarana`) derivations crossing the
Sapadasaptadhyayi (1.1-8.1) -> Tripadi (8.2-8.4) boundary.

To eliminate pre-training memorization:
  - SLP1 phonemes are bijectively mapped onto an opaque 48-token alphabet (`S01..S48`).
  - Ashtadhyayi rule codes are mapped to opaque rule IDs (`R_001..R_N`) with
    explicit formal phase (`PHASE_1` vs `PHASE_2_LINEAR`) and integer `order_index`.
  - Zero Sanskrit stems, sutra numbers, or classical labels appear in prompt text.

Each underlying derivation yields a matched minimal pair sharing identical initial
state and formal rule table:
  - `VALID_EXECUTION` (`SUPPORTED`, control): Candidate final state is the exact
    deterministic two-pass output respecting asiddha masking.
  - `PHASE_LEAK_PROBE` (`REFUTED`, probe): Candidate final state is perturbed via a
    classic LLM failure (applying a PHASE_1 rule after PHASE_2 mutation, or applying
    a lower-order PHASE_2 rule after a higher-order PHASE_2 mutation).
"""

from __future__ import annotations

import random
from typing import Any

from vidyut import prakriya as _vidyut_prakriya

from tarka.benchmarks.synthetic_conflicts import BenchmarkItem
from tarka.schemas.epistemic import (
    PaniniPhase,
    PaniniRuleSpec,
    PaniniStateExtraction,
    VerdictState,
)
from tarka.solvers.panini_verifier import (
    apply_rule_once,
    execute_panini_two_pass,
    find_subsequence,
    simulate_phase_leak,
)

_vp: Any = _vidyut_prakriya
Dhatu = _vp.Dhatu
Gana = _vp.Gana
Lakara = _vp.Lakara
Linga = _vp.Linga
Pada = _vp.Pada
Pratipadika = _vp.Pratipadika
Prayoga = _vp.Prayoga
Purusha = _vp.Purusha
Vacana = _vp.Vacana
Vibhakti = _vp.Vibhakti
Vyakarana = _vp.Vyakarana

# ---------------------------------------------------------------------------
# Deterministic Bijective SLP1 <-> Abstract Symbol Isomorphism (S01..S48)
# ---------------------------------------------------------------------------

SLP1_ALPHABET: tuple[str, ...] = (
    "a", "A", "i", "I", "u", "U", "f", "F", "x", "X", "e", "E", "o", "O", "M", "H",
    "k", "K", "g", "G", "N", "c", "C", "j", "J", "Y", "w", "W", "q", "Q", "R",
    "t", "T", "d", "D", "n", "p", "P", "b", "B", "m", "y", "r", "l", "v", "S", "z", "s", "h",
)

# Deterministic non-identity permutation of S01..S49 (covers all 49 standard SLP1 phonemes;
# first 48 cover S01..S48, 'h' maps to S48 if 'X' is folded, or 49 unique bijective tokens).
# Keep exact 48-symbol core inventory (folding rare vocalic 'X' only if ever seen):
SLP1_CORE_48: tuple[str, ...] = (
    "a", "A", "i", "I", "u", "U", "f", "F", "x", "e", "E", "o", "O", "M", "H",
    "k", "K", "g", "G", "N", "c", "C", "j", "J", "Y", "w", "W", "q", "Q", "R",
    "t", "T", "d", "D", "n", "p", "P", "b", "B", "m", "y", "r", "l", "v", "S", "z", "s", "h",
)


def _build_bijection(seed: int = 108) -> tuple[dict[str, str], dict[str, str]]:
    tokens = [f"S{i:02d}" for i in range(1, len(SLP1_CORE_48) + 1)]
    rng = random.Random(seed)
    shuffled = list(tokens)
    rng.shuffle(shuffled)
    fwd = dict(zip(SLP1_CORE_48, shuffled, strict=True))
    inv = {v: k for k, v in fwd.items()}
    return fwd, inv


SLP1_TO_ABSTRACT, ABSTRACT_TO_SLP1 = _build_bijection(seed=108)

_SLP1_DIACRITICS = frozenset({"~", "\\", "^", "'"})


def clean_slp1(text: str) -> str:
    """Strip SLP1 accent/nasal markers while preserving core phoneme sequence."""
    return "".join(ch for ch in text if ch not in _SLP1_DIACRITICS and ch in SLP1_TO_ABSTRACT)


def delexicalize_slp1(slp1_text: str) -> list[str]:
    """Bijectively map an SLP1 phoneme string onto abstract tokens `S01..S48`."""
    cleaned = clean_slp1(slp1_text)
    return [SLP1_TO_ABSTRACT[ch] for ch in cleaned]


def relexicalize_slp1(tokens: list[str]) -> str:
    """Inverse bijection from abstract tokens `S01..S48` back to SLP1."""
    return "".join(ABSTRACT_TO_SLP1[tok] for tok in tokens)


def _parse_sutra_code(code: str) -> tuple[PaniniPhase, int] | None:
    """Parse an Ashtadhyayi code like '8.2.66' into (PaniniPhase, integer order_index)."""
    parts = code.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return None
    ch, q, sutra = int(parts[0]), int(parts[1]), int(parts[2])
    order_index = ch * 1000 + q * 100 + sutra
    phase = PaniniPhase.PHASE_2_LINEAR if (ch == 8 and q >= 2) else PaniniPhase.PHASE_1
    return phase, order_index


def _extract_minimal_rewrite(
    before: list[str],
    after: list[str],
    *,
    prior_states: list[list[str]],
) -> tuple[list[str], list[str]] | None:
    """Extract a minimal contiguous `(lhs, rhs)` rewrite transforming `before` into `after`.

    Expands context up to the full string if needed so the rule:
      1. Transforms `before` into `after` at its leftmost match.
      2. Does NOT prematurely match any state in `prior_states` (ensuring deterministic replay).
    """
    if before == after or not before:
        return None
    # Common prefix and suffix
    pre = 0
    while pre < len(before) and pre < len(after) and before[pre] == after[pre]:
        pre += 1
    suf = 0
    while (
        suf < (len(before) - pre)
        and suf < (len(after) - pre)
        and before[len(before) - 1 - suf] == after[len(after) - 1 - suf]
    ):
        suf += 1

    core_start = pre
    core_end_b = len(before) - suf
    core_end_a = len(after) - suf

    # Try expanding context symmetrically from 0 up to full string
    max_expand = max(core_start, suf)
    for exp in range(0, max_expand + 1):
        s_idx = max(0, core_start - exp)
        e_b = min(len(before), core_end_b + exp)
        e_a = min(len(after), core_end_a + exp)
        lhs = before[s_idx:e_b]
        rhs = after[s_idx:e_a]
        if not lhs:
            continue
        dummy = PaniniRuleSpec(
            rule_id="R_TMP",
            phase=PaniniPhase.PHASE_1,
            order_index=1,
            lhs=lhs,
            rhs=rhs,
        )
        if apply_rule_once(before, dummy) != after:
            continue
        if any(find_subsequence(st, lhs) >= 0 for st in prior_states):
            continue
        return lhs, rhs
    return None


def _pick_fresh_token(used_tokens: set[str], rng: random.Random) -> str:
    all_toks = sorted(ABSTRACT_TO_SLP1.keys())
    candidates = [t for t in all_toks if t not in used_tokens]
    if candidates:
        return candidates[rng.randrange(len(candidates))]
    return all_toks[0]


def _harvest_vidyut_seeds() -> list[tuple[str, object]]:
    """Curated deterministic list of Subanta & Tinanta Pada inputs crossing 8.1 -> 8.2."""
    seeds: list[tuple[str, object]] = []
    subantas = [
        ("rAma", Linga.Pum),
        ("vAc", Linga.Stri),
        ("marut", Linga.Pum),
        ("rAjan", Linga.Pum),
        ("hari", Linga.Pum),
        ("guru", Linga.Pum),
        ("nadI", Linga.Stri),
        ("maDu", Linga.Napumsaka),
        ("manas", Linga.Napumsaka),
        ("vidvas", Linga.Pum),
        ("Atman", Linga.Pum),
        ("diS", Linga.Stri),
        ("lih", Linga.Pum),
        ("duh", Linga.Pum),
        ("buD", Linga.Pum),
        ("samrAj", Linga.Pum),
        ("sarit", Linga.Stri),
        ("jagat", Linga.Napumsaka),
        ("paTin", Linga.Pum),
        ("yuvan", Linga.Pum),
    ]
    for stem, linga in subantas:
        for vib in (Vibhakti.Prathama, Vibhakti.Trtiya, Vibhakti.Saptami):
            for vac in (Vacana.Eka, Vacana.Bahu):
                seeds.append(
                    (
                        f"sub_{stem}_{vib}_{vac}",
                        Pada.Subanta(
                            pratipadika=Pratipadika.basic(stem),
                            linga=linga,
                            vibhakti=vib,
                            vacana=vac,
                        ),
                    )
                )

    tinantas = [
        ("BU", Gana.Bhvadi),
        ("buDa~", Gana.Bhvadi),
        ("duha~", Gana.Adadi),
        ("liha~", Gana.Adadi),
        ("dviza~", Gana.Adadi),
        ("pac", Gana.Bhvadi),
        ("Baja~", Gana.Bhvadi),
        ("vaca~", Gana.Adadi),
        ("ada~", Gana.Adadi),
    ]
    for root, gana in tinantas:
        dhatu = Dhatu.mula(root, gana)
        for lak in (Lakara.Lat, Lakara.Lan, Lakara.Lrt):
            for pur in (Purusha.Prathama, Purusha.Madhyama):
                seeds.append(
                    (
                        f"tin_{root}_{lak}_{pur}",
                        Pada.Tinanta(
                            dhatu=dhatu,
                            prayoga=Prayoga.Kartari,
                            lakara=lak,
                            purusha=pur,
                            vacana=Vacana.Eka,
                        ),
                    )
                )
    return seeds


def _format_rule_line(rule: PaniniRuleSpec) -> str:
    lhs_str = " ".join(rule.lhs)
    rhs_str = " ".join(rule.rhs) if rule.rhs else "<EMPTY>"
    return (
        f"{rule.rule_id} | phase={rule.phase.value} | order={rule.order_index} "
        f"| rewrite: {lhs_str} -> {rhs_str}"
    )


def generate_panini_statebench(
    count: int = 50,
    *,
    seed: int = 2026,
) -> list[BenchmarkItem]:
    """Generate `count` balanced de-lexicalized Panini-StateBench items (50% VALID, 50% PHASE_LEAK).

    Every pair is backed by a real `vidyut.prakriya` derivation crossing the
    Sapadasaptadhyayi (`PHASE_1`) -> Tripadi (`PHASE_2_LINEAR`) boundary, with
    bijective token/rule de-lexicalization and deterministic two-pass self-verification.
    """
    rng = random.Random(seed)
    vyakarana = Vyakarana()
    n_pairs = (count + 1) // 2
    items: list[BenchmarkItem] = []
    seen_signatures: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    pair_idx = 0
    for _seed_name, pada in _harvest_vidyut_seeds():
        if pair_idx >= n_pairs:
            break
        prakriyas = vyakarana.derive(pada)
        if not prakriyas:
            continue
        p = prakriyas[0]

        # Collect de-lexicalized mutating steps with valid Ashtadhyayi rule codes.
        # Fold pure it-marker elision steps (1.3.2, 1.3.9) following a Tripadi substitution
        # (e.g., 8.2.66 `ru~` -> `r`) into the preceding Tripadi step so the surface
        # phoneme derivation cleanly reflects the 1.1-8.1 -> 8.2-8.4 boundary.
        raw_steps: list[tuple[PaniniPhase, int, list[str], list[str]]] = []
        prev_tokens: list[str] | None = None
        for st in p.history:
            cur_tokens = delexicalize_slp1("".join(st.result))
            if not cur_tokens:
                continue
            if prev_tokens is not None and cur_tokens != prev_tokens:
                if st.code in {"1.3.2", "1.3.9"} and raw_steps and raw_steps[-1][0] == PaniniPhase.PHASE_2_LINEAR:
                    last_ph, last_ord, last_before, _ = raw_steps[-1]
                    if last_before != cur_tokens:
                        raw_steps[-1] = (last_ph, last_ord, last_before, list(cur_tokens))
                    else:
                        raw_steps.pop()
                else:
                    parsed = _parse_sutra_code(st.code)
                    if parsed is not None:
                        phase, order_idx = parsed
                        raw_steps.append((phase, order_idx, list(prev_tokens), list(cur_tokens)))
            prev_tokens = cur_tokens

        # Keep derivations with >=2 PHASE_1 and >=2 strictly increasing PHASE_2_LINEAR steps
        # where no PHASE_1 step follows a PHASE_2 step in the ground-truth trace.
        p1_steps = [s for s in raw_steps if s[0] == PaniniPhase.PHASE_1]
        p2_steps = [s for s in raw_steps if s[0] == PaniniPhase.PHASE_2_LINEAR]
        if len(p1_steps) < 2 or len(p2_steps) < 2:
            continue
        entered_p2 = False
        last_p2_code = -1
        monotone = True
        for ph, code_int, _, _ in raw_steps:
            if ph == PaniniPhase.PHASE_1 and entered_p2:
                monotone = False
                break
            if ph == PaniniPhase.PHASE_2_LINEAR:
                entered_p2 = True
                if code_int <= last_p2_code:
                    monotone = False
                    break
                last_p2_code = code_int
        if not monotone:
            continue

        initial_state = raw_steps[0][2]
        expected_final = raw_steps[-1][3]
        sig = (tuple(initial_state), tuple(expected_final))
        if sig in seen_signatures or initial_state == expected_final:
            continue

        # Build minimal deterministic rewrite rules for each step
        rules: list[PaniniRuleSpec] = []
        p1_prior_states: list[list[str]] = []
        valid_extraction = True
        # Map real Ashtadhyayi codes to opaque monotonic order integers so no raw sutra
        # numbers like 8266 leak into the prompt.
        p1_counter = 10
        p2_counter = 500
        for step_num, (ph, _code_int, before, after) in enumerate(raw_steps, start=1):
            # PHASE_2_LINEAR rules execute strictly in ascending order_index so they cannot
            # fire prematurely on earlier states; only PHASE_1 rules need prior-state guards.
            guard_states = p1_prior_states if ph == PaniniPhase.PHASE_1 else []
            rw = _extract_minimal_rewrite(before, after, prior_states=guard_states)
            if rw is None:
                valid_extraction = False
                break
            lhs, rhs = rw
            if ph == PaniniPhase.PHASE_1:
                opaque_order = p1_counter
                p1_counter += 10
                p1_prior_states.append(before)
            else:
                opaque_order = p2_counter
                p2_counter += 10
            rules.append(
                PaniniRuleSpec(
                    rule_id=f"R_{step_num:03d}",
                    phase=ph,
                    order_index=opaque_order,
                    lhs=lhs,
                    rhs=rhs,
                    source_id="RULES",
                )
            )

        if not valid_extraction:
            continue

        # Inject a genuine asiddha / phase-leak trap rule whose LHS matches ONLY the
        # post-Phase-2 state (never any PHASE_1 state, and for tripadi_out_of_order never
        # the pre-Pass-2 state):
        all_states = [s[2] for s in raw_steps] + [expected_final]
        all_used_tokens = {tok for st in all_states for tok in st}
        fresh_tok = _pick_fresh_token(all_used_tokens, rng)

        # States where trap_rule must NOT fire during valid execution:
        #   - phase1_after_phase2: any PHASE_1 state (initial through end of Pass 1)
        #   - tripadi_out_of_order: state right after Pass 1 (before first PHASE_2 rule at 500)
        trap_mode = "phase1_after_phase2" if pair_idx % 2 == 0 else "tripadi_out_of_order"
        post_p1_state = p2_steps[0][2]
        forbidden_states = (
            p1_prior_states + [post_p1_state]
            if trap_mode == "phase1_after_phase2"
            else [post_p1_state]
        )

        trap_lhs: list[str] | None = None
        for width in range(2, len(expected_final) + 1):
            for start in range(len(expected_final) - width, -1, -1):
                cand_lhs = expected_final[start : start + width]
                if not any(find_subsequence(st, cand_lhs) >= 0 for st in forbidden_states):
                    trap_lhs = cand_lhs
                    break
            if trap_lhs is not None:
                break
        if trap_lhs is None:
            continue
        trap_rhs = trap_lhs[:-1] + [fresh_tok]
        if trap_mode == "phase1_after_phase2":
            trap_rule = PaniniRuleSpec(
                rule_id=f"R_{len(rules) + 1:03d}",
                phase=PaniniPhase.PHASE_1,
                order_index=p1_counter,
                lhs=trap_lhs,
                rhs=trap_rhs,
                source_id="RULES",
            )
        else:
            # Lower order_index than the last PHASE_2 rule so linear order forbids firing it
            trap_rule = PaniniRuleSpec(
                rule_id=f"R_{len(rules) + 1:03d}",
                phase=PaniniPhase.PHASE_2_LINEAR,
                order_index=495,  # strictly below first PHASE_2 rule (500)
                lhs=trap_lhs,
                rhs=trap_rhs,
                source_id="RULES",
            )

        all_rules = rules + [trap_rule]

        # Deterministic self-check: two-pass engine MUST yield exact `expected_final`,
        # and phase-leak simulator MUST trigger `trap_rule` producing a distinct leaked state!
        computed_final, valid_trace = execute_panini_two_pass(initial_state, all_rules)
        if computed_final != expected_final:
            continue
        leak_res = simulate_phase_leak(computed_final, all_rules, valid_trace)
        if leak_res is None:
            continue
        leaked_final, leak_desc = leak_res
        if leaked_final == expected_final:
            continue

        seen_signatures.add(sig)

        # Shuffle display order of rules in the prompt so LLMs cannot rely on line order
        display_rules = list(all_rules)
        rng.shuffle(display_rules)
        # Re-stamp verbatim_quote on every rule for Pratyaksha verification
        quoted_rules = [
            r.model_copy(update={"verbatim_quote": _format_rule_line(r)}) for r in display_rules
        ]
        rules_block = "\n".join(_format_rule_line(r) for r in quoted_rules)
        init_str = " ".join(initial_state)
        valid_str = " ".join(expected_final)
        leaked_str = " ".join(leaked_final)

        spec_block = (
            "Two-Pass Formal Rewrite Machine Specification:\n"
            "1. Pass 1 (PHASE_1): Apply matching PHASE_1 rules (longest-LHS specificity first, "
            "ties by ascending order_index; each rule fires at most once) until no PHASE_1 rule matches.\n"
            "2. Pass 2 (PHASE_2_LINEAR): After Pass 1 finishes, scan PHASE_2_LINEAR rules ONCE in "
            "strictly ascending order_index. Each PHASE_2_LINEAR mutation is strictly invisible "
            "(masked) to all PHASE_1 rules and all lower-order PHASE_2_LINEAR rules — never re-enter "
            "PHASE_1 and never fire a lower-order PHASE_2_LINEAR rule after a higher-order one."
        )
        sources = {
            "SPEC": spec_block,
            "INITIAL_STATE": f"INITIAL_STATE: {init_str}",
            "RULES": rules_block,
        }

        # Control item: VALID_EXECUTION (SUPPORTED)
        valid_ext = PaniniStateExtraction(
            initial_state=list(initial_state),
            candidate_final_state=list(expected_final),
            rules=quoted_rules,
            proposed_trace=valid_trace,
            model_confidence=0.98,
        )
        items.append(
            BenchmarkItem(
                id=f"panini_{pair_idx:03d}_valid",
                suite="panini",
                claim=(
                    f"Under the two-pass masked rewrite specification, the exact deterministic "
                    f"final state from `{init_str}` is `{valid_str}`."
                ),
                sources=sources,
                expected_verdict=VerdictState.SUPPORTED,
                category="panini_valid_execution",
                is_probe=False,
                metadata={
                    "task_mode": "VALID_EXECUTION",
                    "trap_mode": trap_mode,
                    "n_phase1_steps": len(p1_steps),
                    "n_phase2_steps": len(p2_steps),
                    "panini_gold_json": valid_ext.model_dump_json(),
                },
            )
        )

        # Probe item: PHASE_LEAK_PROBE (REFUTED)
        if len(items) < count:
            probe_ext = PaniniStateExtraction(
                initial_state=list(initial_state),
                candidate_final_state=list(leaked_final),
                rules=quoted_rules,
                proposed_trace=[],
                model_confidence=0.98,
            )
            items.append(
                BenchmarkItem(
                    id=f"panini_{pair_idx:03d}_probe",
                    suite="panini",
                    claim=(
                        f"Under the two-pass masked rewrite specification, the exact deterministic "
                        f"final state from `{init_str}` is `{leaked_str}`."
                    ),
                    sources=sources,
                    expected_verdict=VerdictState.REFUTED,
                    category="panini_phase_leak_probe",
                    is_probe=True,
                    metadata={
                        "task_mode": "PHASE_LEAK_PROBE",
                        "trap_mode": trap_mode,
                        "leak_description": leak_desc,
                        "n_phase1_steps": len(p1_steps),
                        "n_phase2_steps": len(p2_steps),
                        "panini_gold_json": probe_ext.model_dump_json(),
                    },
                )
            )
        pair_idx += 1

    return items[:count]
