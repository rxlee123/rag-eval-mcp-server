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
        "description": "Score ranked chunk IDs against gold IDs offline. Get per-query and macro Precision@K, Recall@K, MRR and nDCG@K plus skipped queries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "description": "Batch to score. Include gold IDs for at least one query.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "query_id": {
                                "type": "string",
                                "maxLength": 256,
                                "description": "Stable label for matching the query across runs.",
                                "examples": ["q1"],
                            },
                            "retrieved": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "description": "One returned chunk ID.",
                                    "examples": ["guide"],
                                },
                                "description": "Chunk IDs ordered best match first.",
                                "examples": [["guide", "faq"]],
                            },
                            "gold": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "description": "One expected relevant chunk ID.",
                                    "examples": ["guide"],
                                },
                                "description": "Relevant chunk IDs used as ground truth.",
                                "examples": [["guide"]],
                            },
                        },
                        "required": ["retrieved", "gold"],
                        "description": "One ranked retrieval result and its relevance labels.",
                        "examples": [
                            {
                                "query_id": "q1",
                                "retrieved": ["guide", "faq"],
                                "gold": ["guide"],
                            }
                        ],
                    },
                    "examples": [
                        [
                            {
                                "query_id": "q1",
                                "retrieved": ["guide", "faq"],
                                "gold": ["guide"],
                            }
                        ]
                    ],
                    "minItems": 1,
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "default": 5,
                    "description": "Number of top-ranked results to score per query.",
                    "examples": [2],
                },
            },
            "required": ["queries"],
        },
    },
    {
        "name": "audit_chunk_quality",
        "description": "Audit corpus chunks before indexing. Report size violations, duplicates, missing metadata or sources, offset gaps and unexpected overlaps.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "chunks": {
                    "type": "array",
                    "description": "Corpus records with optional source offsets for boundary checks.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "chunk_id": {
                                "type": "string",
                                "maxLength": 256,
                                "description": "Record label for locating findings.",
                                "examples": ["guide"],
                            },
                            "text": {
                                "type": "string",
                                "description": "Raw content measured for size and duplication.",
                                "examples": ["Returns are free."],
                            },
                            "source": {
                                "type": "string",
                                "maxLength": 2048,
                                "description": "Document identifier shared by related chunks.",
                                "examples": ["guide.md"],
                            },
                            "metadata": {
                                "type": "object",
                                "description": "Descriptive attributes checked for presence.",
                                "examples": [{"page": 1}],
                            },
                            "start": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Starting character offset in the source.",
                                "examples": [0],
                            },
                            "end": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Exclusive ending character offset in the source.",
                                "examples": [17],
                            },
                        },
                        "required": ["text"],
                        "description": "One text segment with its provenance.",
                        "examples": [
                            {
                                "chunk_id": "guide",
                                "text": "Returns are free.",
                                "source": "guide.md",
                                "metadata": {"page": 1},
                                "start": 0,
                                "end": 17,
                            }
                        ],
                    },
                    "examples": [
                        [
                            {
                                "chunk_id": "guide",
                                "text": "Returns are free.",
                                "source": "guide.md",
                                "metadata": {"page": 1},
                                "start": 0,
                                "end": 17,
                            }
                        ]
                    ],
                    "minItems": 1,
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1500,
                    "description": "Flag longer chunks as oversized.",
                    "examples": [1500],
                },
                "min_chars": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 60,
                    "description": "Flag shorter chunks as undersized.",
                    "examples": [10],
                },
                "overlap_chars": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 0,
                    "description": "Expected character overlap between adjacent chunks from one source.",
                    "examples": [0],
                },
                "near_empty_chars": {
                    "type": "integer",
                    "minimum": 0,
                    "default": 12,
                    "description": "Flag trimmed text shorter than this character count as nearly empty.",
                    "examples": [5],
                },
            },
            "required": ["chunks"],
        },
    },
    {
        "name": "score_groundedness",
        "description": "Estimate answer support using lexical and numeric overlap with supplied snippets. Flag unsupported claims and missing or invalid citations without external fact checking.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "maxLength": 200000,
                    "description": "Nonblank response to split into claims when claims are omitted.",
                    "examples": ["Returns are free."],
                    "minLength": 1,
                },
                "contexts": {
                    "type": "array",
                    "description": "Evidence snippets supplied as strings or objects with id and text.",
                    "items": {
                        "description": "One snippet. Use an explicit id to match claim citations.",
                        "examples": [{"id": "guide", "text": "Returns are free."}],
                    },
                    "examples": [[{"id": "guide", "text": "Returns are free."}]],
                    "minItems": 1,
                },
                "claims": {
                    "type": "array",
                    "description": "Optional pre-segmented claims in place of automatic sentence splitting.",
                    "items": {
                        "type": "object",
                        "description": "A claim with text, optional claim_id and citations referencing context IDs.",
                        "examples": [
                            {
                                "claim_id": "c1",
                                "text": "Returns are free.",
                                "citations": ["guide"],
                            }
                        ],
                    },
                    "examples": [
                        [
                            {
                                "claim_id": "c1",
                                "text": "Returns are free.",
                                "citations": ["guide"],
                            }
                        ]
                    ],
                    "minItems": 1,
                },
                "min_overlap": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                    "description": "Minimum fraction of claim tokens supported by a snippet.",
                    "examples": [0.5],
                },
            },
            "required": ["answer", "contexts"],
        },
    },
    {
        "name": "diff_rag_runs",
        "description": "Compare two RAG runs for metric deltas and query regressions. Check candidate scores against optional absolute minimums.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "baseline": {
                    "type": "object",
                    "description": "Reference run containing queries, per_query records or aggregate metrics.",
                    "examples": [
                        {
                            "metrics": {
                                "precision_at_k": 0.4,
                                "recall_at_k": 0.8,
                                "mrr": 0.75,
                                "ndcg_at_k": 0.6,
                                "groundedness": 0.9,
                            }
                        }
                    ],
                },
                "candidate": {
                    "type": "object",
                    "description": "Proposed run with comparable metrics or matching query IDs.",
                    "examples": [
                        {
                            "metrics": {
                                "precision_at_k": 0.4,
                                "recall_at_k": 0.8,
                                "mrr": 0.85,
                                "ndcg_at_k": 0.6,
                                "groundedness": 0.9,
                            }
                        }
                    ],
                },
                "thresholds": {
                    "type": "object",
                    "properties": {
                        "precision_at_k": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Minimum precision among top results.",
                            "examples": [0.4],
                        },
                        "recall_at_k": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Minimum recall of relevant chunks at K.",
                            "examples": [0.8],
                        },
                        "mrr": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Minimum mean reciprocal rank.",
                            "examples": [0.7],
                        },
                        "ndcg_at_k": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Minimum normalized discounted cumulative gain at K.",
                            "examples": [0.6],
                        },
                        "groundedness": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "Minimum groundedness score.",
                            "examples": [0.9],
                        },
                    },
                    "description": "Minimum acceptable candidate scores, each between zero and one.",
                    "examples": [
                        {
                            "precision_at_k": 0.4,
                            "recall_at_k": 0.8,
                            "mrr": 0.7,
                            "ndcg_at_k": 0.6,
                            "groundedness": 0.9,
                        }
                    ],
                },
                "k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "default": 5,
                    "description": "Ranking cutoff when computing metrics from raw queries.",
                    "examples": [2],
                },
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
