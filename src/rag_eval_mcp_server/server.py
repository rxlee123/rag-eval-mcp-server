"""Minimal stdio JSON-RPC MCP server using only the Python standard library."""

import json
import sys

from . import __version__
from .tools import (
    audit_chunk_quality,
    diff_rag_runs,
    evaluate_rag_retrieval,
    score_groundedness,
)

TOOLS = [
    {
        "name": "evaluate_rag_retrieval",
        "description": (
            "Compute offline Precision@K, Recall@K, MRR, and nDCG@K from retrieved "
            "versus gold chunk ids across a batch of queries; returns per-query "
            "detail and macro averages."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "description": "List of {query_id, retrieved[], gold[]} objects",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query_id": {"type": "string", "maxLength": 256},
                            "retrieved": {"type": "array", "items": {"type": "string"}},
                            "gold": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["retrieved", "gold"],
                    },
                },
                "k": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 5},
            },
            "required": ["queries"],
        },
    },
    {
        "name": "audit_chunk_quality",
        "description": (
            "Audit chunked corpus records for oversized/undersized chunks, missing "
            "metadata or source provenance, broken overlap/offset boundaries, "
            "coverage gaps, and duplicate or near-empty chunks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunks": {
                    "type": "array",
                    "description": "List of {chunk_id, text, source, metadata, start, end} objects",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chunk_id": {"type": "string", "maxLength": 256},
                            "text": {"type": "string"},
                            "source": {"type": "string", "maxLength": 2048},
                            "metadata": {"type": "object"},
                            "start": {"type": "integer", "minimum": 0},
                            "end": {"type": "integer", "minimum": 0},
                        },
                        "required": ["text"],
                    },
                },
                "max_chars": {"type": "integer", "minimum": 1, "default": 1500},
                "min_chars": {"type": "integer", "minimum": 0, "default": 60},
                "overlap_chars": {"type": "integer", "minimum": 0, "default": 0},
                "near_empty_chars": {"type": "integer", "minimum": 0, "default": 12},
            },
            "required": ["chunks"],
        },
    },
    {
        "name": "score_groundedness",
        "description": (
            "Check whether answer claims are grounded in provided context snippets: "
            "lexical and numeric overlap, unsupported-claim flagging, invalid "
            "citation ids, and missing-citation detection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "maxLength": 200000},
                "contexts": {
                    "type": "array",
                    "description": "Context snippets as strings or {id, text} objects",
                    "items": {},
                },
                "claims": {
                    "type": "array",
                    "description": "Optional pre-segmented {claim_id, text, citations[]} objects",
                    "items": {"type": "object"},
                },
                "min_overlap": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
            },
            "required": ["answer", "contexts"],
        },
    },
    {
        "name": "diff_rag_runs",
        "description": (
            "Compare baseline versus candidate RAG evaluation runs: metric deltas, "
            "newly regressed queries, and pass/fail against configured minimum "
            "Precision@K, Recall@K, MRR, nDCG@K, and groundedness thresholds."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {"type": "object", "description": "Run with queries[], per_query[], or metrics{}"},
                "candidate": {"type": "object", "description": "Run with queries[], per_query[], or metrics{}"},
                "thresholds": {
                    "type": "object",
                    "properties": {
                        "precision_at_k": {"type": "number", "minimum": 0, "maximum": 1},
                        "recall_at_k": {"type": "number", "minimum": 0, "maximum": 1},
                        "mrr": {"type": "number", "minimum": 0, "maximum": 1},
                        "ndcg_at_k": {"type": "number", "minimum": 0, "maximum": 1},
                        "groundedness": {"type": "number", "minimum": 0, "maximum": 1},
                    },
                },
                "k": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 5},
            },
            "required": ["baseline", "candidate"],
        },
    },
]


def call(name, args):
    if not isinstance(args, dict):
        raise TypeError("tool arguments must be an object")
    if name == "evaluate_rag_retrieval":
        return evaluate_rag_retrieval(args["queries"], args.get("k", 5))
    if name == "audit_chunk_quality":
        return audit_chunk_quality(
            args["chunks"],
            max_chars=args.get("max_chars", 1500),
            min_chars=args.get("min_chars", 60),
            overlap_chars=args.get("overlap_chars", 0),
            near_empty_chars=args.get("near_empty_chars", 12),
        )
    if name == "score_groundedness":
        return score_groundedness(
            args["answer"],
            args["contexts"],
            claims=args.get("claims"),
            min_overlap=args.get("min_overlap", 0.5),
        )
    if name == "diff_rag_runs":
        return diff_rag_runs(
            args["baseline"],
            args["candidate"],
            thresholds=args.get("thresholds"),
            k=args.get("k", 5),
        )
    raise KeyError(name)


def handle(req):
    method = req.get("method")
    ident = req.get("id")
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if ident is None:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": "2025-06-18",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "rag-eval-mcp-server", "version": __version__},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = req.get("params", {}) or {}
        try:
            value = call(params.get("name", ""), params.get("arguments", {}) or {})
            result = {
                "content": [{"type": "text", "text": json.dumps(value, sort_keys=True)}],
                "structuredContent": value,
                "isError": False,
            }
        except (KeyError, TypeError, ValueError) as exc:
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": "Method not found"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(
                json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}),
                flush=True,
            )
            continue
        try:
            response = handle(req)
        except Exception:  # never let a malformed request kill the session
            response = {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32603, "message": "Internal error"}}
        if response is not None:
            print(json.dumps(response, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
