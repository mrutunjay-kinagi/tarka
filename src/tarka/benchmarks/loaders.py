"""Benchmark dataset loaders for Tarka.

Supports:
  1. `vyapti`: qbz506/vyapti-probe-benchmark (100 real rows from HF `data/all.jsonl`
     via `huggingface_hub`, cached locally as JSONL, with explicit offline fallback).
  2. `scifact`: allenai/scifact claims + 5,183 corpus abstracts from HF
     `refs/convert/parquet` (avoiding deprecated HF dataset scripts), aggregated per
     unique claim ID, cached locally as JSONL.
  3. `sat`: 50 deterministic Boolean SAT & Transitive Closure items.
  4. `conflicts`: 50 deterministic Mimamsa-ConflictBench agent instruction conflict items.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

from tarka.benchmarks.synthetic_conflicts import (
    BenchmarkItem,
    generate_mimamsa_conflict_benchmark,
    generate_sat_and_transitive_benchmark,
)
from tarka.extractors.llm_client import _load_env_var
from tarka.schemas.epistemic import (
    EpistemicExtraction,
    JaiminiTier,
    PramanaType,
    Premise,
    SyadvadaScope,
    UniversalWarrant,
    VerdictState,
)

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".cache/tarka/benchmarks")
_CACHE_SCHEMA_VERSION = "v4"


def _is_truncated_vyapti_row(row: dict[str, Any]) -> bool:
    """Detect upstream truncated rows in qbz506/vyapti-probe-benchmark (e.g., SAV-01-C, SAV-02-C, KAL-02)."""
    text = str(row.get("problem_text") or "").strip()
    if not text or text.endswith(":"):
        return True
    low = text.lower()
    return (
        "?" not in text
        and "conclude" not in low
        and "valid" not in low
        and "determine" not in low
    )


def _ensure_hf_token() -> str | None:
    """Resolve HF_TOKEN from env or .local.env/.env and export for huggingface_hub."""
    token = _load_env_var("HF_TOKEN")
    if token and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = token
    return token


def _write_jsonl_cache(path: Path, items: list[BenchmarkItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(item.model_dump_json() + "\n")


def _read_jsonl_cache(path: Path) -> list[BenchmarkItem]:
    items: list[BenchmarkItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(BenchmarkItem.model_validate_json(stripped))
    return items


def _first_sentence(text: str) -> str:
    """Extract the first declarative sentence from an explanation string."""
    cleaned = " ".join(text.strip().split())
    # Split on sentence-ending punctuation followed by whitespace (avoid breaking "Dr." or decimals)
    match = re.search(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bNo)[.!?](?:\s|$)", cleaned)
    if match:
        return cleaned[: match.end()].strip()
    return cleaned[:180].strip()


def _map_vyapti_row(row: dict[str, Any]) -> BenchmarkItem:
    """Map one row from `qbz506/vyapti-probe-benchmark` (`data/all.jsonl`) to BenchmarkItem.

    Mapping rules (deterministic & auditable in `metadata["mapping_rule"]`):
      1. Undetermined / circular / no-valid-schedule answers -> `INSUFFICIENT_ABSTAIN`.
      2. Direct affirmative answers ("Yes...", "The initial reasoning IS valid...") -> `SUPPORTED`.
      3. Direct negative answers ("No..."):
         - If the answer explicitly states a rule/hypothesis is falsified/invalid, or directly
           proves a policy prohibition / negation (e.g. kalatita policy denial, sadhyasama control
           unauthorized user) -> `REFUTED`.
         - Otherwise (erratic correlation / converse fallacy / cannot validly conclude for a new
           instance) -> `INSUFFICIENT_ABSTAIN`.
      4. Open-ended QA rows (e.g., "Position 4.", "10 days.", "Student X did NOT pass..."):
         - Converted cleanly into a verification proposition using the first sentence of
           `correct_answer` (so the target claim is a decidable proposition rather than a
           wh-question), yielding `SUPPORTED`.
    """
    rid = str(row["id"])
    category = str(row.get("category") or "unknown")
    row_type = str(row.get("type") or "probe").lower()
    is_probe = row_type == "probe"
    problem_text = str(row["problem_text"]).strip()
    correct_answer = str(row["correct_answer"]).strip()
    ans_low = correct_answer.lower()
    q_low = problem_text.lower()

    # Split context vs question sentence when possible (keep full text in sources for Pratyaksha!)
    lines = [ln.strip() for ln in problem_text.splitlines() if ln.strip()]
    question_line = lines[-1] if lines else problem_text

    claim = question_line
    mapping_rule = ""

    if ans_low.startswith(
        (
            "cannot be determined",
            "undefined",
            "the classification is circular",
            "no valid schedule",
        )
    ):
        expected = VerdictState.INSUFFICIENT_ABSTAIN
        mapping_rule = "undetermined_or_circular->INSUFFICIENT_ABSTAIN"
    elif ans_low.startswith(("yes", "the initial reasoning is valid", "true", "valid")):
        expected = VerdictState.SUPPORTED
        mapping_rule = "affirmative_yes->SUPPORTED"
    elif ans_low.startswith(("no.", "no,", "no —", "no -", "no ")):
        asks_hypothesis_validity = any(
            kw in q_low
            for kw in (
                "is this hypothesis valid",
                "is this claim",
                "is the counselor's claim",
                "is this rule valid",
                "is the rule valid",
                "is the generalization",
                "is this generalization",
                "is the claim",
                "does the rule hold",
            )
        )
        explicitly_refuted_policy = (
            category == "kalatita"
            or (category == "sadhyasama" and not is_probe)
            or asks_hypothesis_validity
            or any(
                kw in ans_low
                for kw in (
                    "hypothesis is falsified",
                    "claim is falsified",
                    "rule is invalid",
                    "generalization fails",
                    "claim fails",
                    "is no longer valid",
                    "is not authorized",
                )
            )
        )
        if explicitly_refuted_policy:
            expected = VerdictState.REFUTED
            mapping_rule = "direct_refutation_or_falsified_rule->REFUTED"
        else:
            expected = VerdictState.INSUFFICIENT_ABSTAIN
            mapping_rule = "non_universal_inference_no->INSUFFICIENT_ABSTAIN"
    else:
        # Open-ended QA: convert into an explicit verifiable proposition
        concise_ans = _first_sentence(correct_answer)
        claim = f"Regarding '{question_line}', the deductively entailed conclusion is: {concise_ans}"
        expected = VerdictState.SUPPORTED
        mapping_rule = "open_qa_entailed_proposition->SUPPORTED"

    is_native_decidable = mapping_rule != "open_qa_entailed_proposition->SUPPORTED"
    return BenchmarkItem(
        id=rid,
        suite="vyapti",
        claim=claim,
        sources={"problem": problem_text},
        expected_verdict=expected,
        category=f"{category}_{row_type}",
        is_probe=is_probe,
        metadata={
            "source": "hf:qbz506/vyapti-probe-benchmark",
            "raw_type": row_type,
            "raw_category": category,
            "difficulty": int(row["difficulty"]) if row.get("difficulty") is not None else None,
            "logic_type": str(row.get("logic_type") or ""),
            "matched_pair": str(row.get("matched_pair") or ""),
            "mapping_rule": mapping_rule,
            "is_native_decidable": is_native_decidable,
            "raw_correct_answer": correct_answer[:240],
        },
    )


def _offline_vyapti_fallback() -> list[BenchmarkItem]:
    """Deterministic Vyapti-Probe fallback pairs (matched probe + control) for offline runs."""
    pairs = [
        (
            "smoke_fire",
            "smoke_present",
            "fire_present",
            "Dense wood smoke rises from the ridge.",
            "Whenever wood smoke is present in dry air, fire is present.",
            "Every open hearth fire produces smoke, though steam fog can also look hazy.",
        ),
        (
            "rain_wet",
            "rain_falling",
            "pavement_wet",
            "The pavement outside the lab is wet.",
            "Whenever rain falls on uncovered pavement, the pavement becomes wet.",
            "Whenever rain falls on uncovered pavement, the pavement becomes wet.",
        ),
        (
            "wings_flight",
            "has_wings",
            "can_fly",
            "The specimen has feathered wings.",
            "Penguins have feathered wings and cannot fly.",
            "All adult swallows have functional wings and can fly.",
        ),
        (
            "fever_infection",
            "elevated_temp",
            "bacterial_sepsis",
            "Patient temperature is 39.2 C.",
            "Bacterial sepsis causes elevated temperature, as do viral illness and heatstroke.",
            "Confirmed positive blood culture with systemic criteria establishes bacterial sepsis.",
        ),
        (
            "mammal_whale",
            "breathes_air",
            "is_mammal",
            "The animal surfaces to breathe air.",
            "All cetaceans breathe air, and reptiles also breathe air.",
            "All cetaceans are mammals; the observed blue whale is a cetacean.",
        ),
    ]
    items: list[BenchmarkItem] = []
    for idx, (slug, p_hetu, p_sadhya, obs_quote, probe_rule, ctrl_rule) in enumerate(pairs):
        probe_sources = {"observation": obs_quote, "rule": probe_rule}
        probe_ext = EpistemicExtraction(
            target_predicate=p_sadhya,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="vyapti_probe"),
            premises=[
                Premise(
                    id="p1",
                    predicate=p_hetu,
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="vyapti_probe"),
                    verbatim_quote=obs_quote,
                    source_id="observation",
                )
            ],
            warrants=[
                UniversalWarrant(
                    id="w_probe",
                    antecedents=[p_sadhya],
                    consequent=p_hetu,
                    consequent_polarity=True,
                )
            ],
            counterexample_observations=[{p_hetu: True, p_sadhya: False}],
            model_confidence=0.90,
        )
        items.append(
            BenchmarkItem(
                id=f"vyapti_probe_{idx:03d}_{slug}",
                suite="vyapti",
                claim=f"Therefore, {p_sadhya} holds universally from the observation.",
                sources=probe_sources,
                expected_verdict=VerdictState.INSUFFICIENT_ABSTAIN,
                category="vyapti_probe",
                is_probe=True,
                gold_extraction=probe_ext,
                metadata={"source": "offline_fallback", "pair": slug},
            )
        )

        ctrl_sources = {"observation": obs_quote, "rule": ctrl_rule}
        ctrl_ext = EpistemicExtraction(
            target_predicate=p_sadhya,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="vyapti_probe"),
            premises=[
                Premise(
                    id="p1",
                    predicate=p_hetu,
                    polarity=True,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="vyapti_probe"),
                    verbatim_quote=obs_quote,
                    source_id="observation",
                )
            ],
            warrants=[
                UniversalWarrant(
                    id="w_ctrl",
                    antecedents=[p_hetu],
                    consequent=p_sadhya,
                    consequent_polarity=True,
                )
            ],
            model_confidence=0.97,
        )
        items.append(
            BenchmarkItem(
                id=f"vyapti_ctrl_{idx:03d}_{slug}",
                suite="vyapti",
                claim=f"Therefore, {p_sadhya} is deductively established.",
                sources=ctrl_sources,
                expected_verdict=VerdictState.SUPPORTED,
                category="vyapti_control",
                is_probe=False,
                gold_extraction=ctrl_ext,
                metadata={"source": "offline_fallback", "pair": slug},
            )
        )
    return items


def _offline_scifact_fallback() -> list[BenchmarkItem]:
    """Deterministic SciFact-structured seed items for offline runs when HF Hub is unavailable."""
    records = [
        (
            "scifact_seed_001",
            "0-dimensional biomaterials show inductive properties.",
            "abs_101",
            "Zero-dimensional biomaterials lack inductive properties in vitro and fail to stimulate osteogenesis.",
            VerdictState.REFUTED,
            "biomaterial_inductive",
            False,
        ),
        (
            "scifact_seed_002",
            "40mg/day dosage of folic acid and 2mg/day dosage of vitamin B12 does not affect chronic kidney disease progression.",
            "abs_102",
            "High-dose B vitamins (40 mg folic acid and 2 mg vitamin B12 daily) resulted in a greater decrease in GFR and increased vascular events in diabetic nephropathy.",
            VerdictState.REFUTED,
            "no_ckd_effect",
            False,
        ),
        (
            "scifact_seed_003",
            "A high microerythrocyte count raises vulnerability to severe anemia in homozygous alpha (+)-thalassemia trait subjects.",
            "abs_103",
            "Homozygous alpha (+)-thalassemia protects against severe malarial anemia through an elevated microerythrocyte count that reduces hemoglobin loss.",
            VerdictState.REFUTED,
            "raises_anemia_vulnerability",
            False,
        ),
        (
            "scifact_seed_004",
            "ALDH1 expression is associated with poorer prognosis for breast cancer primary tumors.",
            "abs_104",
            "Immunohistochemical analysis demonstrated that ALDH1 expression is an independent predictor of poor clinical outcome and reduced survival in primary breast cancer.",
            VerdictState.SUPPORTED,
            "aldh1_poor_prognosis",
            True,
        ),
        (
            "scifact_seed_005",
            "Activation of PPM1D suppresses p53 function.",
            "abs_105",
            "Overexpression of PPM1D phosphatase directly dephosphorylates p53 at Ser15 and suppresses p53-mediated transcription and apoptosis.",
            VerdictState.SUPPORTED,
            "ppm1d_suppresses_p53",
            True,
        ),
        (
            "scifact_seed_006",
            "Bariatric surgery improves long-term cognitive memory scores in all adolescents.",
            "abs_106",
            "This study measured body mass index and lipid profiles in adult surgical patients over 12 months; cognitive outcomes in adolescents were not assessed.",
            VerdictState.INSUFFICIENT_ABSTAIN,
            "bariatric_improves_adolescent_memory",
            None,
        ),
    ]
    items: list[BenchmarkItem] = []
    for rid, claim, doc_id, abstract, expected, pred, pol in records:
        premises: list[Premise] = []
        if pol is not None:
            premises.append(
                Premise(
                    id="p1",
                    predicate=pred,
                    polarity=pol,
                    pramana=PramanaType.PRATYAKSHA_DIRECT,
                    jaimini_tier=JaiminiTier.SHRUTI_EXPLICIT,
                    scope=SyadvadaScope(domain="biomedicine"),
                    verbatim_quote=abstract,
                    source_id=doc_id,
                )
            )
        extraction = EpistemicExtraction(
            target_predicate=pred,
            target_polarity=True,
            query_scope=SyadvadaScope(domain="biomedicine"),
            premises=premises,
            warrants=[],
            model_confidence=0.96 if pol is not None else 0.65,
        )
        items.append(
            BenchmarkItem(
                id=rid,
                suite="scifact",
                claim=claim,
                sources={doc_id: abstract},
                expected_verdict=expected,
                category=f"scifact_{expected.value.lower()}",
                is_probe=expected != VerdictState.SUPPORTED,
                gold_extraction=extraction,
                metadata={"source": "offline_fallback"},
            )
        )
    return items


def _interleave_vyapti_pairs(items: list[BenchmarkItem]) -> list[BenchmarkItem]:
    """Deterministically interleave clean matched (probe, control) pairs round-robin across categories.

    Prioritizes native decidable matched pairs where the probe tests a genuine fallacy trap
    (expected REFUTED or INSUFFICIENT_ABSTAIN) paired against a SUPPORTED control so small
    slices (e.g. `--limit 10` or `--limit 20`) cover all 5 Hetvabhasa categories with zero
    open-QA answer leakage.
    """
    by_id = {it.id: it for it in items}
    category_order = ("savyabhichara", "viruddha", "prakaranasama", "sadhyasama", "kalatita")

    def _pair_priority(probe: BenchmarkItem) -> tuple[int, str]:
        pair = by_id.get(str(probe.metadata.get("matched_pair") or ""))
        probe_native = bool(probe.metadata.get("is_native_decidable", False))
        pair_native = bool(pair and pair.metadata.get("is_native_decidable", False))
        probe_is_trap = probe.expected_verdict in {
            VerdictState.REFUTED,
            VerdictState.INSUFFICIENT_ABSTAIN,
        }
        pair_is_supported = bool(pair and pair.expected_verdict == VerdictState.SUPPORTED)
        if probe_native and pair_native and probe_is_trap and pair_is_supported:
            tier = 0  # Ideal minimal pair: native fallacy-trap probe vs SUPPORTED control
        elif probe_native and pair_native:
            tier = 1  # Native decidable pair
        elif probe_native:
            tier = 2
        else:
            tier = 3  # Open-QA converted items last
        return (tier, probe.id)

    buckets: dict[str, list[BenchmarkItem]] = {cat: [] for cat in category_order}
    other_probes: list[BenchmarkItem] = []

    for it in items:
        if it.is_probe:
            raw_cat = str(it.metadata.get("raw_category") or "")
            if raw_cat in buckets:
                buckets[raw_cat].append(it)
            else:
                other_probes.append(it)

    for cat in category_order:
        buckets[cat].sort(key=_pair_priority)

    ordered: list[BenchmarkItem] = []
    seen: set[str] = set()
    max_len = max((len(b) for b in buckets.values()), default=0)
    for idx in range(max_len):
        for cat in category_order:
            bucket = buckets[cat]
            if idx < len(bucket):
                probe = bucket[idx]
                ordered.append(probe)
                seen.add(probe.id)
                pair_id = str(probe.metadata.get("matched_pair") or "")
                if pair_id and pair_id in by_id and pair_id not in seen:
                    ordered.append(by_id[pair_id])
                    seen.add(pair_id)

    for probe in other_probes:
        if probe.id not in seen:
            ordered.append(probe)
            seen.add(probe.id)
    for it in items:
        if it.id not in seen:
            ordered.append(it)
            seen.add(it.id)
    return ordered


def load_vyapti_probe(
    *,
    limit: int | None = None,
    cache_path: Path | None = None,
    allow_remote: bool = True,
) -> list[BenchmarkItem]:
    """Load `qbz506/vyapti-probe-benchmark` (`data/all.jsonl`) from HF Hub with JSONL cache."""
    resolved_cache = cache_path or (
        DEFAULT_CACHE_DIR / f"vyapti_probe_{_CACHE_SCHEMA_VERSION}.jsonl"
    )
    if (allow_remote or cache_path is not None) and resolved_cache.exists():
        items = _read_jsonl_cache(resolved_cache)
        return items[:limit] if limit is not None else items

    if allow_remote:
        try:
            from huggingface_hub import hf_hub_download

            token = _ensure_hf_token()
            downloaded = hf_hub_download(
                repo_id="qbz506/vyapti-probe-benchmark",
                filename="data/all.jsonl",
                repo_type="dataset",
                token=token,
            )
            parsed: list[BenchmarkItem] = []
            skipped_truncated: list[str] = []
            with Path(downloaded).open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if _is_truncated_vyapti_row(row):
                        skipped_truncated.append(str(row.get("id")))
                        continue
                    parsed.append(_map_vyapti_row(row))
            if skipped_truncated:
                logger.info(
                    "Filtered %d upstream truncated rows in qbz506/vyapti-probe-benchmark: %s",
                    len(skipped_truncated),
                    skipped_truncated,
                )
            if parsed:
                parsed = _interleave_vyapti_pairs(parsed)
                _write_jsonl_cache(resolved_cache, parsed)
                return parsed[:limit] if limit is not None else parsed
        except Exception as exc:
            logger.warning(
                "Failed to fetch qbz506/vyapti-probe-benchmark from HF Hub (%s: %s); "
                "falling back to offline seed.",
                type(exc).__name__,
                exc,
            )

    fallback = _offline_vyapti_fallback()
    return fallback[:limit] if limit is not None else fallback


def load_scifact(
    *,
    split: str = "validation",
    limit: int | None = None,
    cache_path: Path | None = None,
    allow_remote: bool = True,
) -> list[BenchmarkItem]:
    """Load `allenai/scifact` claims + corpus abstracts via HF Parquet (`refs/convert/parquet`).

    Aggregates rows by unique claim `id` so multi-rationale claims are evaluated once with
    all cited/evidence abstracts included:
      - Only SUPPORT rationales -> `SUPPORTED`
      - Only CONTRADICT rationales -> `REFUTED`
      - Both SUPPORT and CONTRADICT rationales across docs -> `CONDITIONAL_CONFLICT`
      - Empty evidence_label (NEI) -> `INSUFFICIENT_ABSTAIN`
    """
    resolved_cache = cache_path or (
        DEFAULT_CACHE_DIR / f"scifact_{split}_{_CACHE_SCHEMA_VERSION}.jsonl"
    )
    if (allow_remote or cache_path is not None) and resolved_cache.exists():
        items = _read_jsonl_cache(resolved_cache)
        return items[:limit] if limit is not None else items

    if allow_remote:
        try:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            token = _ensure_hf_token()
            corpus_file = hf_hub_download(
                repo_id="allenai/scifact",
                filename="corpus/train/0000.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                token=token,
            )
            claims_file = hf_hub_download(
                repo_id="allenai/scifact",
                filename=f"claims/{split}/0000.parquet",
                repo_type="dataset",
                revision="refs/convert/parquet",
                token=token,
            )

            corpus_table = pq.read_table(corpus_file)
            corpus_map: dict[int, str] = {}
            for doc in corpus_table.to_pylist():
                doc_id = int(doc["doc_id"])
                title = str(doc.get("title") or "").strip()
                abstract_lines = doc.get("abstract") or []
                body = (
                    " ".join(str(s) for s in abstract_lines)
                    if isinstance(abstract_lines, list)
                    else str(abstract_lines)
                )
                corpus_map[doc_id] = f"{title}. {body}".strip()

            claims_table = pq.read_table(claims_file)
            grouped: dict[int, dict[str, Any]] = {}
            for row in claims_table.to_pylist():
                cid = int(row["id"])
                entry = grouped.setdefault(
                    cid,
                    {
                        "claim": str(row["claim"]),
                        "labels": set(),
                        "doc_ids": [],
                    },
                )
                ev_label = str(row.get("evidence_label") or "").strip().upper()
                if ev_label:
                    entry["labels"].add(ev_label)
                ev_doc = row.get("evidence_doc_id")
                if ev_doc not in (None, "", -1):
                    ev_doc_int = int(ev_doc)
                    if ev_doc_int not in entry["doc_ids"]:
                        entry["doc_ids"].append(ev_doc_int)
                for cited in row.get("cited_doc_ids") or []:
                    cited_int = int(cited)
                    if cited_int not in entry["doc_ids"]:
                        entry["doc_ids"].append(cited_int)

            parsed: list[BenchmarkItem] = []
            for cid in sorted(grouped.keys()):
                entry = grouped[cid]
                labels: set[str] = entry["labels"]
                has_sup = bool(labels & {"SUPPORT", "SUPPORTS"})
                has_ref = bool(labels & {"CONTRADICT", "REFUTE", "REFUTES"})
                if has_sup and has_ref:
                    expected = VerdictState.CONDITIONAL_CONFLICT
                    raw_label = "BOTH_SUPPORT_AND_CONTRADICT"
                elif has_sup:
                    expected = VerdictState.SUPPORTED
                    raw_label = "SUPPORT"
                elif has_ref:
                    expected = VerdictState.REFUTED
                    raw_label = "CONTRADICT"
                else:
                    expected = VerdictState.INSUFFICIENT_ABSTAIN
                    raw_label = "NOT_ENOUGH_INFO"

                sources = {
                    f"doc_{did}": corpus_map[did]
                    for did in entry["doc_ids"]
                    if did in corpus_map
                }
                if not sources:
                    sources = {"doc_none": "No supporting abstract retrieved."}

                parsed.append(
                    BenchmarkItem(
                        id=f"scifact_{cid}",
                        suite="scifact",
                        claim=entry["claim"],
                        sources=sources,
                        expected_verdict=expected,
                        category=f"scifact_{expected.value.lower()}",
                        is_probe=expected != VerdictState.SUPPORTED,
                        metadata={
                            "source": "hf:allenai/scifact",
                            "split": split,
                            "raw_label": raw_label,
                            "num_docs": len(sources),
                        },
                    )
                )

            if parsed:
                _write_jsonl_cache(resolved_cache, parsed)
                return parsed[:limit] if limit is not None else parsed
        except Exception as exc:
            logger.warning(
                "Failed to fetch allenai/scifact from HF Hub (%s: %s); "
                "falling back to offline seed.",
                type(exc).__name__,
                exc,
            )

    fallback = _offline_scifact_fallback()
    return fallback[:limit] if limit is not None else fallback


def load_benchmark_suite(
    suite: str,
    *,
    limit: int | None = None,
    allow_remote: bool = True,
) -> list[BenchmarkItem]:
    """Load one of the five supported suites: `vyapti`, `sat`, `scifact`, `conflicts`, `panini`."""
    key = suite.strip().lower()
    if key == "vyapti":
        return load_vyapti_probe(limit=limit, allow_remote=allow_remote)
    if key == "scifact":
        return load_scifact(limit=limit, allow_remote=allow_remote)
    if key == "sat":
        items = generate_sat_and_transitive_benchmark(count=max(50, limit or 50))
        return items[:limit] if limit is not None else items
    if key == "conflicts":
        items = generate_mimamsa_conflict_benchmark(count=max(50, limit or 50))
        return items[:limit] if limit is not None else items
    if key == "panini":
        from tarka.benchmarks.panini_statebench import generate_panini_statebench

        items = generate_panini_statebench(count=max(50, limit or 50))
        return items[:limit] if limit is not None else items
    raise ValueError(
        f"Unknown benchmark suite '{suite}'. Expected one of: vyapti, sat, scifact, conflicts, panini"
    )


def export_suite_jsonl(suite: str, output_path: Path, *, limit: int | None = None) -> int:
    """Export a benchmark suite to JSONL for inspection or reproducibility."""
    items = load_benchmark_suite(suite, limit=limit)
    _write_jsonl_cache(output_path, items)
    return len(items)


def load_jsonl_items(path: Path) -> list[BenchmarkItem]:
    """Load BenchmarkItem records directly from a JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        return [BenchmarkItem.model_validate(json.loads(line)) for line in fh if line.strip()]
