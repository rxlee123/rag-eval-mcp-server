"""Pure-stdlib RAG evaluation primitives.

Four public entry points:

    evaluate_rag_retrieval(queries, k)   -> Precision@K, Recall@K, MRR, nDCG@K
    audit_chunk_quality(chunks, ...)      -> chunking/provenance/boundary findings
    score_groundedness(answer, contexts)  -> citation + lexical grounding check
    diff_rag_runs(baseline, candidate)    -> metric deltas, regressions, thresholds

No network access, no third-party imports, deterministic output.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Common English function words removed before lexical overlap scoring so that
# groundedness is driven by content words rather than grammar glue.
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has
    have he her his how i if in into is it its just me more most my no not of on
    or our out over she should so some such than that the their them then there
    these they this those to too under up very was we were what when where which
    while who whom why will with would you your
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_.'-]*")
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _tokens(text: str) -> List[str]:
    """Lowercased content tokens (stopwords and 1-char noise removed)."""
    return [
        w for w in _WORD_RE.findall(str(text).lower()) if w not in _STOPWORDS and len(w) > 1
    ]


def _token_set(text: str) -> set:
    return set(_tokens(text))


def _dedupe(seq: Iterable[Any]) -> List[Any]:
    """Order-preserving de-duplication."""
    seen: set = set()
    out: List[Any] = []
    for item in seq:
        key = item if isinstance(item, (str, int, float)) else repr(item)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _round(value: float, places: int = 4) -> float:
    return round(float(value), places)


def _first_present(mapping: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _as_id_list(value: Any) -> List[str]:
    """Coerce a retrieved/gold chunk reference list into a list of string ids."""
    if value is None:
        return []
    if isinstance(value, (str, int)):
        return [str(value)]
    if isinstance(value, dict):
        # tolerate either {"chunk_id": ...} or a rank->id mapping
        if "chunk_id" in value:
            return [str(value["chunk_id"])]
        out: List[str] = []
        for key in sorted(value, key=lambda x: (str(type(x)), str(x))):
            out.append(str(value[key]))
        return out
    if isinstance(value, Sequence):
        out = []
        for item in value:
            if isinstance(item, dict):
                ident = _first_present(item, "chunk_id", "id", "doc_id", "chunk")
                if ident is not None:
                    out.append(str(ident))
            elif item is not None:
                out.append(str(item))
        return out
    return [str(value)]


# --------------------------------------------------------------------------- #
# 1. evaluate_rag_retrieval
# --------------------------------------------------------------------------- #
def _dcg(relevances: Sequence[int]) -> float:
    return sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def evaluate_rag_retrieval(
    queries: Any,
    k: int = 5,
    *,
    include_per_query: bool = True,
) -> Dict[str, Any]:
    """Compute offline retrieval metrics from retrieved vs gold chunk ids.

    ``queries`` is a list of objects shaped::

        {"query_id": "q1", "retrieved": ["c1", "c2", "c3"], "gold": ["c1"]}

    Aliases accepted for convenience: ``id``/``query`` for the id,
    ``retrieved_chunk_ids``/``retrieved_ids`` for retrieved, and
    ``gold_chunk_ids``/``relevant``/``relevant_ids`` for gold.

    Metrics are macro-averaged across queries using binary relevance:
    Precision@K, Recall@K, MRR (first relevant rank), and nDCG@K.
    """
    if queries is None or not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)):
        raise ValueError("`queries` must be a list of query objects")
    if not queries:
        raise ValueError("`queries` must contain at least one query")

    try:
        k_int = int(k)
    except (TypeError, ValueError):
        raise ValueError("`k` must be a positive integer")
    if k_int < 1:
        raise ValueError("`k` must be >= 1")

    per_query: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for index, raw in enumerate(queries):
        if not isinstance(raw, dict):
            raise ValueError(f"query #[{index}] must be an object")
        query_id = str(_first_present(raw, "query_id", "id", "query", "queryId", default=f"q{index}"))
        retrieved = _dedupe(_as_id_list(_first_present(raw, "retrieved", "retrieved_chunk_ids", "retrieved_ids", "results")))
        gold = _dedupe(_as_id_list(_first_present(raw, "gold", "gold_chunk_ids", "relevant", "relevant_ids", "relevant_chunk_ids")))

        # A query with no gold ids cannot yield a meaningful recall denominator.
        if not gold:
            skipped.append({"query_id": query_id, "reason": "NO_GOLD_CHUNKS"})
            continue

        top_k = retrieved[:k_int]
        gold_set = set(gold)
        hits = [1 if cid in gold_set else 0 for cid in top_k]
        hit_count = sum(hits)

        precision = hit_count / len(top_k) if top_k else 0.0
        recall = hit_count / len(gold)
        reciprocal_rank = 0.0
        for rank, cid in enumerate(top_k, start=1):
            if cid in gold_set:
                reciprocal_rank = 1.0 / rank
                break

        # nDCG@K with binary gains; ideal ranking places min(|gold|, K) hits first.
        dcg = _dcg(hits)
        ideal_hits = [1] * min(len(gold), len(top_k) or k_int)
        idcg = _dcg(ideal_hits)
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        per_query.append(
            {
                "query_id": query_id,
                "precision_at_k": _round(precision),
                "recall_at_k": _round(recall),
                "mrr": _round(reciprocal_rank),
                "ndcg_at_k": _round(ndcg),
                "hits": hit_count,
                "retrieved_count": len(top_k),
                "gold_count": len(gold),
                "first_hit_rank": int(round(1 / reciprocal_rank)) if reciprocal_rank else None,
                "missed_gold": [cid for cid in gold if cid not in set(top_k)],
            }
        )

    if not per_query:
        raise ValueError("no query had gold chunk ids; nothing to score")

    def _mean(key: str) -> float:
        return _round(sum(q[key] for q in per_query) / len(per_query))

    metrics = {
        "precision_at_k": _mean("precision_at_k"),
        "recall_at_k": _mean("recall_at_k"),
        "mrr": _mean("mrr"),
        "ndcg_at_k": _mean("ndcg_at_k"),
    }

    result: Dict[str, Any] = {
        "k": k_int,
        "query_count": len(per_query),
        "skipped_count": len(skipped),
        "metrics": metrics,
    }
    if include_per_query:
        result["per_query"] = per_query
    if skipped:
        result["skipped"] = skipped
    return result


# --------------------------------------------------------------------------- #
# 2. audit_chunk_quality
# --------------------------------------------------------------------------- #
DEFAULT_MAX_CHARS = 1500
DEFAULT_MIN_CHARS = 60
DEFAULT_NEAR_EMPTY_CHARS = 12


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def audit_chunk_quality(
    chunks: Any,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = DEFAULT_MIN_CHARS,
    overlap_chars: int = 0,
    near_empty_chars: int = DEFAULT_NEAR_EMPTY_CHARS,
) -> Dict[str, Any]:
    """Inspect a chunked corpus for size, provenance, boundary, and duplication defects.

    Each chunk may carry ``chunk_id``, ``text``, ``source``/``source_id``,
    ``metadata``, and optional character offsets ``start``/``end``.
    Consecutive chunks sharing a source are checked for declared-offset
    consistency (coverage gaps and overlap drift).
    """
    if chunks is None or not isinstance(chunks, Sequence) or isinstance(chunks, (str, bytes)):
        raise ValueError("`chunks` must be a list of chunk objects")
    if not chunks:
        raise ValueError("`chunks` must contain at least one chunk")

    try:
        max_c = int(max_chars)
        min_c = int(min_chars)
        overlap_c = int(overlap_chars)
        near_c = int(near_empty_chars)
    except (TypeError, ValueError):
        raise ValueError("size thresholds must be integers")
    if min_c < 0 or max_c < 1 or overlap_c < 0:
        raise ValueError("invalid size thresholds")

    findings: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, str] = {}
    per_source_last: Dict[str, Dict[str, Any]] = {}
    sizes: List[int] = []

    def flag(code: str, chunk_id: str, message: str, severity: str = "warning", **extra: Any) -> None:
        entry = {"code": code, "chunk_id": chunk_id, "severity": severity, "message": message}
        entry.update(extra)
        findings.append(entry)

    for index, raw in enumerate(chunks):
        if not isinstance(raw, dict):
            raise ValueError(f"chunk #[{index}] must be an object")
        chunk_id = _first_present(raw, "chunk_id", "id", "chunkId")
        if chunk_id is None or str(chunk_id).strip() == "":
            chunk_id = f"<chunk#{index}>"
            flag("MISSING_CHUNK_ID", chunk_id, "chunk has no stable identifier", "error")
        chunk_id = str(chunk_id)

        text = _first_present(raw, "text", "content", "chunk_text", default="")
        text = "" if text is None else str(text)
        length = len(text)
        sizes.append(length)
        stripped_len = len(text.strip())

        if length > max_c:
            flag(
                "OVERSIZED_CHUNK",
                chunk_id,
                f"chunk is {length} chars, above the {max_c} char budget",
                "warning",
                length=length,
                limit=max_c,
            )
        if stripped_len == 0:
            flag("NEAR_EMPTY_CHUNK", chunk_id, "chunk text is empty or whitespace only", "error", length=length)
        elif stripped_len < near_c:
            flag(
                "NEAR_EMPTY_CHUNK",
                chunk_id,
                f"chunk has only {stripped_len} non-whitespace chars",
                "warning",
                length=stripped_len,
                limit=near_c,
            )
        elif length < min_c:
            flag(
                "UNDERSIZED_CHUNK",
                chunk_id,
                f"chunk is {length} chars, below the {min_c} char floor",
                "warning",
                length=length,
                limit=min_c,
            )

        source = _first_present(raw, "source", "source_id", "doc_id", "document_id", "uri", "path")
        if source is None or str(source).strip() == "":
            flag("MISSING_SOURCE", chunk_id, "chunk has no source/provenance field", "error")
        else:
            source = str(source)

        metadata = _first_present(raw, "metadata", "meta")
        if metadata is None or (isinstance(metadata, (dict, list)) and len(metadata) == 0):
            flag("MISSING_METADATA", chunk_id, "chunk has no metadata object", "warning")

        # Duplicate detection on normalised text (ignoring pure-empty chunks,
        # already reported above).
        if stripped_len:
            digest = hashlib.sha256(_normalise_text(text).encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                flag(
                    "DUPLICATE_CHUNK",
                    chunk_id,
                    f"normalised text duplicates chunk {seen_hashes[digest]}",
                    "warning",
                    duplicate_of=seen_hashes[digest],
                )
            else:
                seen_hashes[digest] = chunk_id

        start = _first_present(raw, "start", "start_offset", "char_start")
        end = _first_present(raw, "end", "end_offset", "char_end")
        if start is not None and end is not None:
            try:
                start_i, end_i = int(start), int(end)
            except (TypeError, ValueError):
                flag("OFFSET_INCONSISTENT", chunk_id, "start/end offsets are not integers", "error")
                start_i = end_i = None
            if start_i is not None and end_i is not None:
                if start_i < 0 or end_i < start_i:
                    flag(
                        "OFFSET_INCONSISTENT",
                        chunk_id,
                        f"invalid declared range start={start_i} end={end_i}",
                        "error",
                    )
                elif end_i - start_i != length:
                    flag(
                        "OFFSET_INCONSISTENT",
                        chunk_id,
                        f"declared span {end_i - start_i} chars but text is {length} chars",
                        "error",
                        declared_span=end_i - start_i,
                        text_length=length,
                    )
                if source is not None:
                    previous = per_source_last.get(source)
                    if previous is not None:
                        gap = start_i - previous["end"]
                        if gap > overlap_c:
                            flag(
                                "COVERAGE_GAP",
                                chunk_id,
                                f"{gap} source chars are not covered between chunk "
                                f"{previous['chunk_id']} and {chunk_id}",
                                "error",
                                gap=gap,
                                previous_chunk_id=previous["chunk_id"],
                            )
                        elif overlap_c > 0 and start_i < previous["end"]:
                            actual_overlap = previous["end"] - start_i
                            if actual_overlap != overlap_c:
                                flag(
                                    "OVERLAP_MISMATCH",
                                    chunk_id,
                                    f"overlap is {actual_overlap} chars but "
                                    f"{overlap_c} were configured",
                                    "warning",
                                    actual_overlap=actual_overlap,
                                    expected_overlap=overlap_c,
                                    previous_chunk_id=previous["chunk_id"],
                                )
                        elif overlap_c == 0 and start_i < previous["end"]:
                            flag(
                                "UNEXPECTED_OVERLAP",
                                chunk_id,
                                f"chunks overlap by {previous['end'] - start_i} chars "
                                "but no overlap was configured",
                                "warning",
                                previous_chunk_id=previous["chunk_id"],
                            )
                    per_source_last[source] = {"chunk_id": chunk_id, "end": end_i}

    codes_by_severity: Dict[str, int] = {"error": 0, "warning": 0}
    for item in findings:
        codes_by_severity[item["severity"]] = codes_by_severity.get(item["severity"], 0) + 1

    by_code: Dict[str, int] = {}
    for item in findings:
        by_code[item["code"]] = by_code.get(item["code"], 0) + 1

    return {
        "chunk_count": len(chunks),
        "passed": codes_by_severity.get("error", 0) == 0,
        "error_count": codes_by_severity.get("error", 0),
        "warning_count": codes_by_severity.get("warning", 0),
        "findings_by_code": dict(sorted(by_code.items())),
        "thresholds": {
            "max_chars": max_c,
            "min_chars": min_c,
            "overlap_chars": overlap_c,
            "near_empty_chars": near_c,
        },
        "size_stats": {
            "total_chars": sum(sizes),
            "min": min(sizes) if sizes else 0,
            "max": max(sizes) if sizes else 0,
            "mean": _round(sum(sizes) / len(sizes)) if sizes else 0.0,
        },
        "findings": findings,
    }


# --------------------------------------------------------------------------- #
# 3. score_groundedness
# --------------------------------------------------------------------------- #
def _split_claims(answer: str) -> List[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(answer.strip())]
    return [p for p in parts if p]


def score_groundedness(
    answer: str,
    contexts: Any,
    *,
    claims: Any = None,
    min_overlap: float = 0.5,
) -> Dict[str, Any]:
    """Check whether answer claims are supported by the provided context snippets.

    For each claim the best-supporting snippet is chosen by content-token
    overlap (``|claim ∩ snippet| / |claim tokens|``). A claim is grounded when
    that ratio reaches ``min_overlap``. Citations are validated for existence
    and for actually supporting the claim they are attached to.
    """
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("`answer` must be a non-empty string")
    if contexts is None or not isinstance(contexts, Sequence) or isinstance(contexts, (str, bytes)):
        raise ValueError("`contexts` must be a list of context snippets")

    try:
        threshold = float(min_overlap)
    except (TypeError, ValueError):
        raise ValueError("`min_overlap` must be a number between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("`min_overlap` must be between 0 and 1")

    snippets: List[Dict[str, Any]] = []
    for index, raw in enumerate(contexts):
        if isinstance(raw, str):
            snippets.append({"id": f"ctx{index + 1}", "text": raw})
        elif isinstance(raw, dict):
            ident = _first_present(raw, "id", "source_id", "chunk_id", "doc_id", default=f"ctx{index + 1}")
            text = _first_present(raw, "text", "content", "snippet", default="")
            snippets.append({"id": str(ident), "text": str(text or "")})
        else:
            raise ValueError(f"context #[{index}] must be a string or object")
    if not snippets:
        raise ValueError("`contexts` must contain at least one snippet")

    snippet_tokens = {s["id"]: _token_set(s["text"]) for s in snippets}
    snippet_numbers = {s["id"]: set(_NUM_RE.findall(s["text"])) for s in snippets}
    known_ids = set(snippet_tokens)

    if claims is None:
        raw_claims: List[Dict[str, Any]] = [{"text": c, "citations": []} for c in _split_claims(answer)]
    else:
        if not isinstance(claims, Sequence) or isinstance(claims, (str, bytes)):
            raise ValueError("`claims` must be a list")
        raw_claims = []
        for item in claims:
            if isinstance(item, str):
                raw_claims.append({"text": item, "citations": []})
            elif isinstance(item, dict):
                raw_claims.append(item)
            else:
                raise ValueError("each claim must be a string or object")
    if not raw_claims:
        raise ValueError("no claims could be derived from `answer`")

    results: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    missing_citations: List[str] = []
    invalid_citations: List[Dict[str, Any]] = []
    unsupported_numbers: List[Dict[str, Any]] = []

    grounded_count = 0
    for index, claim in enumerate(raw_claims):
        text = str(_first_present(claim, "text", "claim", "statement", default="")).strip()
        if not text:
            continue
        claim_id = str(_first_present(claim, "claim_id", "id", default=f"c{index + 1}"))
        claim_tokens = _token_set(text)
        citations = _as_id_list(_first_present(claim, "citations", "citation_ids", "sources", "cited_ids"))

        best_id: Optional[str] = None
        best_ratio = 0.0
        for snippet in snippets:
            tokens = snippet_tokens[snippet["id"]]
            ratio = (len(claim_tokens & tokens) / len(claim_tokens)) if claim_tokens else 0.0
            if ratio > best_ratio:
                best_ratio, best_id = ratio, snippet["id"]

        grounded = bool(claim_tokens) and best_ratio >= threshold
        if grounded:
            grounded_count += 1

        citation_support: List[Dict[str, Any]] = []
        for cid in citations:
            if cid not in known_ids:
                invalid_citations.append({"claim_id": claim_id, "citation": cid, "reason": "UNKNOWN_CITATION_ID"})
                citation_support.append({"citation": cid, "supported": False, "reason": "UNKNOWN_CITATION_ID"})
                continue
            tokens = snippet_tokens[cid]
            ratio = (len(claim_tokens & tokens) / len(claim_tokens)) if claim_tokens else 0.0
            supported = ratio >= threshold
            citation_support.append({"citation": cid, "supported": supported, "overlap": _round(ratio)})

        cited_but_unsupported = citations and not any(c["supported"] for c in citation_support)

        if not citations:
            missing_citations.append(claim_id)
        if not grounded:
            unsupported.append(
                {
                    "claim_id": claim_id,
                    "claim": text,
                    "best_citation": best_id,
                    "best_overlap": _round(best_ratio),
                }
            )

        # Numeric facts in a claim absent from every snippet are a strong
        # hallucination signal even when surrounding prose overlaps.
        claim_numbers = set(_NUM_RE.findall(text))
        if claim_numbers:
            all_numbers = set().union(*snippet_numbers.values()) if snippet_numbers else set()
            orphans = sorted(claim_numbers - all_numbers)
            if orphans:
                unsupported_numbers.append({"claim_id": claim_id, "numbers": orphans})

        entry: Dict[str, Any] = {
            "claim_id": claim_id,
            "claim": text,
            "grounded": grounded,
            "best_citation": best_id,
            "best_overlap": _round(best_ratio),
            "citation_count": len(citations),
            "cited_but_unsupported": bool(cited_but_unsupported),
        }
        if citations:
            entry["citations"] = citation_support
        results.append(entry)

    total = len(results)
    score = (grounded_count / total) if total else 0.0
    # A run passes only when every claim is lexically supported *and* no claim
    # points at a missing snippet or at a snippet that does not support it.
    bad_citations = bool(invalid_citations) or any(
        entry.get("cited_but_unsupported") for entry in results
    )
    return {
        "claim_count": total,
        "grounded_claims": grounded_count,
        "ungrounded_claims": total - grounded_count,
        "groundedness_score": _round(score),
        "min_overlap": _round(threshold),
        "passed": total > 0 and grounded_count == total and not bad_citations,
        "citations_valid": not bad_citations,
        "missing_citations": missing_citations,
        "invalid_citations": invalid_citations,
        "unsupported_claims": unsupported,
        "unsupported_numbers": unsupported_numbers,
        "claims": results,
    }


# --------------------------------------------------------------------------- #
# 4. diff_rag_runs
# --------------------------------------------------------------------------- #
_METRIC_KEYS: Tuple[Tuple[str, str], ...] = (
    ("precision_at_k", "Precision@K"),
    ("recall_at_k", "Recall@K"),
    ("mrr", "MRR"),
    ("ndcg_at_k", "nDCG@K"),
)

DEFAULT_THRESHOLDS = {"precision_at_k": 0.7, "recall_at_k": 0.7, "mrr": 0.6, "ndcg_at_k": 0.7}


def _run_report(run: Any, label: str, k: int) -> Dict[str, Any]:
    """Accept either raw queries or an already-evaluated report."""
    if not isinstance(run, dict):
        raise ValueError(f"`{label}` must be an object")
    if "queries" in run and run.get("queries"):
        k_local = int(run.get("k", k) or k)
        report = evaluate_rag_retrieval(run["queries"], k_local, include_per_query=True)
    elif "per_query" in run and run.get("per_query"):
        per_query = run["per_query"]
        metrics = run.get("metrics") or {}
        computed = {
            key: _round(sum(float(q.get(key, 0.0)) for q in per_query) / len(per_query))
            for key, _ in _METRIC_KEYS
        }
        report = {
            "k": int(run.get("k", k) or k),
            "query_count": len(per_query),
            "metrics": {key: _round(float(metrics.get(key, computed[key]))) for key, _ in _METRIC_KEYS},
            "per_query": per_query,
        }
    elif "metrics" in run and run.get("metrics"):
        metrics = run["metrics"]
        report = {
            "k": int(run.get("k", k) or k),
            "query_count": int(run.get("query_count", 0) or 0),
            "metrics": {key: _round(float(metrics.get(key, 0.0))) for key, _ in _METRIC_KEYS},
            "per_query": [],
        }
    else:
        raise ValueError(f"`{label}` must contain `queries`, `per_query`, or `metrics`")
    grounded = run.get("groundedness_score")
    if grounded is not None:
        report["groundedness_score"] = _round(float(grounded))
    return report


def diff_rag_runs(
    baseline: Any,
    candidate: Any,
    *,
    thresholds: Any = None,
    k: int = 5,
) -> Dict[str, Any]:
    """Compare two RAG evaluation runs and gate them against minimum thresholds.

    Both runs may be raw ``{"queries": [...], "k": 5}`` payloads (the output of
    :func:`evaluate_rag_retrieval` can be passed straight through) or reports
    carrying ``metrics``/``per_query``. Returns metric deltas, per-query
    regressions and improvements, and threshold pass/fail verdicts.
    """
    try:
        k_int = int(k)
    except (TypeError, ValueError):
        raise ValueError("`k` must be a positive integer")
    if k_int < 1:
        raise ValueError("`k` must be >= 1")

    base = _run_report(baseline, "baseline", k_int)
    cand = _run_report(candidate, "candidate", k_int)

    threshold_map = dict(DEFAULT_THRESHOLDS)
    if thresholds is not None:
        if not isinstance(thresholds, dict):
            raise ValueError("`thresholds` must be an object")
        for key, value in thresholds.items():
            if key in ("groundedness", "groundedness_score"):
                threshold_map["groundedness_score"] = float(value)
            elif key in DEFAULT_THRESHOLDS:
                threshold_map[key] = float(value)
    for key in threshold_map:
        if not 0.0 <= threshold_map[key] <= 1.0:
            raise ValueError(f"threshold for `{key}` must be between 0 and 1")

    deltas: Dict[str, Any] = {}
    verdicts: Dict[str, Any] = {}
    for key, label in _METRIC_KEYS:
        before = base["metrics"].get(key, 0.0)
        after = cand["metrics"].get(key, 0.0)
        delta = _round(after - before)
        limit = threshold_map[key]
        deltas[key] = {"baseline": before, "candidate": after, "delta": delta, "direction": _direction(delta)}
        verdicts[key] = {
            "threshold": limit,
            "value": after,
            "passed": after >= limit,
            "baseline_passed": before >= limit,
            "regressed_below_threshold": before >= limit and after < limit,
        }

    if "groundedness_score" in base or "groundedness_score" in cand:
        before = base.get("groundedness_score", 0.0)
        after = cand.get("groundedness_score", 0.0)
        delta = _round(after - before)
        limit = threshold_map.get("groundedness_score", 0.8)
        deltas["groundedness_score"] = {
            "baseline": before,
            "candidate": after,
            "delta": delta,
            "direction": _direction(delta),
        }
        verdicts["groundedness_score"] = {
            "threshold": limit,
            "value": after,
            "passed": after >= limit,
            "baseline_passed": before >= limit,
            "regressed_below_threshold": before >= limit and after < limit,
        }

    # Per-query regressions/improvements keyed by primary metric (recall).
    base_by_id = {str(q.get("query_id")): q for q in base.get("per_query", [])}
    cand_by_id = {str(q.get("query_id")): q for q in cand.get("per_query", [])}
    regressed: List[Dict[str, Any]] = []
    improved: List[Dict[str, Any]] = []
    for query_id in sorted(set(base_by_id) & set(cand_by_id)):
        before_q, after_q = base_by_id[query_id], cand_by_id[query_id]
        for key, _ in _METRIC_KEYS:
            before = float(before_q.get(key, 0.0))
            after = float(after_q.get(key, 0.0))
            if after < before:
                regressed.append(
                    {
                        "query_id": query_id,
                        "metric": key,
                        "baseline": _round(before),
                        "candidate": _round(after),
                        "delta": _round(after - before),
                    }
                )
            elif after > before:
                improved.append(
                    {
                        "query_id": query_id,
                        "metric": key,
                        "baseline": _round(before),
                        "candidate": _round(after),
                        "delta": _round(after - before),
                    }
                )

    newly_failing = sorted(
        {
            item["query_id"]
            for item in regressed
            if item["metric"] == "recall_at_k"
            and item["baseline"] >= threshold_map["recall_at_k"]
            and item["candidate"] < threshold_map["recall_at_k"]
        }
    )
    missing_in_candidate = sorted(set(base_by_id) - set(cand_by_id))
    added_in_candidate = sorted(set(cand_by_id) - set(base_by_id))

    thresholds_failed = sorted(key for key, v in verdicts.items() if not v["passed"])
    thresholds_regressed = sorted(key for key, v in verdicts.items() if v["regressed_below_threshold"])

    return {
        "passed": not thresholds_failed,
        "gate_failed_on": thresholds_failed,
        "thresholds_regressed": thresholds_regressed,
        "k": k_int,
        "baseline": {"query_count": base.get("query_count", 0), "metrics": base["metrics"]},
        "candidate": {"query_count": cand.get("query_count", 0), "metrics": cand["metrics"]},
        "deltas": deltas,
        "thresholds": verdicts,
        "regressed": regressed,
        "improved": improved,
        "regressed_query_count": len({item["query_id"] for item in regressed}),
        "improved_query_count": len({item["query_id"] for item in improved}),
        "newly_failing_queries": newly_failing,
        "missing_in_candidate": missing_in_candidate,
        "added_in_candidate": added_in_candidate,
    }


def _direction(delta: float) -> str:
    if delta > 0:
        return "improved"
    if delta < 0:
        return "regressed"
    return "unchanged"
