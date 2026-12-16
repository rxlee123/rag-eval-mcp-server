# RAG Eval

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-rxlee123-rag-eval-mcp-server-67836108/badge.svg)](https://www.tensorblock.co/mcp/servers/github-rxlee123-rag-eval-mcp-server-67836108)

<img src="assets/logo-400.png" alt="RAG Eval logo" width="96" height="96">

**Official MCP Registry:** `io.github.rxlee123/rag-eval-mcp-server`

**Four offline, zero-runtime-dependency MCP tools for measuring RAG quality.** Score retrieval with Precision@K, Recall@K, MRR and nDCG@K, audit chunk corpora for size/provenance/overlap defects, verify that answers are actually grounded in retrieved context, and gate prompt or index changes against baseline runs. Python 3.10+, MIT, stdio JSON-RPC.

- Repository: https://github.com/rxlee123/rag-eval-mcp-server
- Interactive sandbox: https://rxlee123.github.io/tools/rag-eval-sandbox.html
- Tools directory: https://rxlee123.github.io/tools/
- License: MIT

## Glama listing

[![rxlee123/rag-eval-mcp-server MCP server](https://glama.ai/mcp/servers/rxlee123/rag-eval-mcp-server/badges/score.svg)](https://glama.ai/mcp/servers/rxlee123/rag-eval-mcp-server)

Glama rated the four tool definitions [TDQS A (3.7/5)](https://glama.ai/mcp/servers/rxlee123/rag-eval-mcp-server). Try the server in the [MCP Inspector](https://glama.ai/mcp/inspector).

## Tools

| Tool | Purpose |
|---|---|
| `evaluate_rag_retrieval` | Computes **Precision@K, Recall@K, MRR and nDCG@K** from retrieved vs gold chunk ids across a batch of queries. Returns macro averages plus per-query detail: hit count, first-hit rank, and the gold chunks that were missed. |
| `audit_chunk_quality` | Audits chunked corpus records for **oversized/undersized/near-empty chunks, missing source provenance or metadata, duplicate text, inconsistent declared offsets, coverage gaps, and overlap drift** between consecutive chunks of the same source. |
| `score_groundedness` | Checks whether answer claims and citations are **actually supported by the provided context**. Reports a groundedness score, flags unsupported claims, detects numeric facts absent from every snippet, distinguishes unknown citation ids from cited-but-unsupporting snippets, and lists claims with no citation at all. |
| `diff_rag_runs` | Compares a baseline vs candidate run: **metric deltas, newly regressed queries, and pass/fail against configured minimum Precision@K, Recall@K, MRR, nDCG@K and groundedness thresholds.** Use it as a CI gate for prompt, chunker, or embedding changes. |

All scoring runs locally and deterministically. No telemetry, API keys, network access, or third-party runtime dependencies. Retrieval and groundedness scoring are lexical/heuristic; they are a fast regression gate, not a substitute for human preference evaluation.

## Quickstart (Docker over stdio)

For client setup, select `rag-eval` in the [MCP Multi-Client Config Generator](https://rxlee123.github.io/tools/mcp-client-config-generator.html) and copy the Docker configuration for your client.

Start the published image without cloning the repository:

```sh
docker run --rm -i ghcr.io/rxlee123/rag-eval-mcp-server:1.0.3
```

The server waits for newline-delimited JSON-RPC on stdin and writes responses to stdout. To check the connection, paste this line and press Enter:

```json
{"jsonrpc":"2.0","id":1,"method":"tools/list"}
```

You should see four tools. To run from source instead, use Python 3.10+ from the repository root:

```sh
python3 -m pip install .
rag-eval
```

Or build the Docker image locally:

```sh
docker build -t rag-eval .
docker run --rm -i rag-eval
```

Pass inputs inline as JSON arguments; the server performs no file or network access.

### MCP client configuration

```json
{
  "mcpServers": {
    "rag-eval": {
      "command": "docker",
      "args": ["run", "--rm", "-i", "ghcr.io/rxlee123/rag-eval-mcp-server:1.0.3"]
    }
  }
}
```

Local install instead of Docker:

```json
{
  "mcpServers": {
    "rag-eval": {
      "command": "rag-eval",
      "args": []
    }
  }
}
```

### Example: evaluate retrieval quality

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"evaluate_rag_retrieval","arguments":{"k":3,"queries":[{"query_id":"q1","retrieved":["c1","c7","c3"],"gold":["c1","c3"]}]}}}
```

Returns `metrics.precision_at_k = 0.6667`, `recall_at_k = 1.0`, `mrr = 1.0`, and `ndcg_at_k = 0.9197` for that query, plus per-query detail.

### Example: audit a chunk corpus

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"audit_chunk_quality","arguments":{"max_chars":800,"overlap_chars":100,"chunks":[{"chunk_id":"c1","text":"...","source":"handbook.md","metadata":{"page":1},"start":0,"end":700},{"chunk_id":"c2","text":"...","source":"handbook.md","metadata":{"page":1},"start":650,"end":1200}]}}}
```

Reports the actual overlap (50) against the configured 100 as `OVERLAP_MISMATCH`, and flags oversize, provenance, or duplication defects found elsewhere in the corpus.

Use the free [RAG Chunking Visualizer](https://rxlee123.github.io/tools/rag-chunk-visualizer.html) to see which text adjacent chunks share as you adjust the overlap. To audit chunk boundaries locally without an MCP client, download [`rag_chunk_audit.py`](https://gist.github.com/rxlee123/2c18c3fe348cc8f162b9c40a427c5179) and run `python3 rag_chunk_audit.py --help` (Python 3.10+, standard library only).

For exact duplicate ratios and source overlap, use the [overlap edition of `rag_chunk_audit.py`](https://gist.github.com/rxlee123/2aab5d272cfcfad0874947cb269df134) with `notes.md --json`.

Estimate index size and monthly embedding costs with [`rag_vector_cost_calc.py`](https://gist.github.com/rxlee123/7abc44ce4a52ed87ae1f016e9a4d05f7).

Compare scenarios in your browser with the [RAG Embedding & Index Cost Calculator](https://rxlee123.github.io/tools/rag-embedding-index-cost-calculator.html).

### Example: gate a prompt change

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"diff_rag_runs","arguments":{"thresholds":{"recall_at_k":0.8,"precision_at_k":0.6},"baseline":{"queries":[...]},"candidate":{"queries":[...]}}}}
```

`passed` is `false` when any configured minimum is missed, and `newly_failing_queries` names the queries that regressed.

### Local verification

```sh
python3 -m unittest discover -s tests -v
```

## Distribution

MCP Registry and GHCR metadata: [`server.json`](server.json). Container: `ghcr.io/rxlee123/rag-eval-mcp-server:1.0.3`.

## More RAG tooling

Try the browser sandbox: [https://rxlee123.github.io/tools/rag-eval-sandbox.html](https://rxlee123.github.io/tools/rag-eval-sandbox.html)

- The [$19 RAG Eval Pro Kit](https://rxlee3.gumroad.com/l/svysul) includes reusable gold-set builders, chunker configs, nDCG/groundedness threshold presets, and CI gate templates for this server.
- The [$39 Complete Suite](https://rxlee3.gumroad.com/l/qklfjg) includes all five kits: AgentEval CI, LLM Cost Guard, RAG Eval, MCP Guard & Eval, and MCP Server Starter Kit.
- The [7-in-1 All-Access Suite ($49)](https://rxlee3.gumroad.com/l/memccg) adds AgentTrace and PromptDiff. Save $80 compared with buying all seven kits separately.

## GitHub topics

`mcp`, `mcp-server`, `rag`, `rag-evaluation`, `model-context-protocol`, `retrieval`, `ndcg`, `groundedness`, `chunking`, `llm-evaluation`

## Disclosure

Maintained under the RannyX alias. This project performs deterministic scoring on the JSON payloads you send; it does not call embedding or LLM providers.

Tool #20: [LLM Context-Window Packer](https://rxlee123.github.io/tools/llm-context-window-packer.html) — fit prompts, RAG context, and tool output to a model budget.
