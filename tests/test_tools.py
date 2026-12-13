import json
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_eval_mcp_server.tools import (
    audit_chunk_quality,
    diff_rag_runs,
    evaluate_rag_retrieval,
    score_groundedness,
)

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))


class RetrievalEvalTests(unittest.TestCase):
    def test_perfect_retrieval_scores_one(self):
        result = evaluate_rag_retrieval(
            [{"query_id": "q1", "retrieved": ["c1", "c2"], "gold": ["c1", "c2"]}], k=2
        )
        self.assertEqual(result["metrics"]["precision_at_k"], 1.0)
        self.assertEqual(result["metrics"]["recall_at_k"], 1.0)
        self.assertEqual(result["metrics"]["mrr"], 1.0)
        self.assertEqual(result["metrics"]["ndcg_at_k"], 1.0)
        self.assertEqual(result["query_count"], 1)

    def test_partial_retrieval_metrics(self):
        # gold = c1,c3 ; retrieved = c2,c1,c4 at k=3 -> 1 hit of 2 gold
        result = evaluate_rag_retrieval(
            [{"query_id": "q1", "retrieved": ["c2", "c1", "c4"], "gold": ["c1", "c3"]}], k=3
        )
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["precision_at_k"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(metrics["recall_at_k"], 0.5, places=4)
        self.assertAlmostEqual(metrics["mrr"], 0.5, places=4)
        self.assertGreater(metrics["ndcg_at_k"], 0.0)
        self.assertLess(metrics["ndcg_at_k"], 1.0)
        self.assertEqual(result["per_query"][0]["first_hit_rank"], 2)
        self.assertEqual(result["per_query"][0]["missed_gold"], ["c3"])

    def test_k_truncation_and_macro_average(self):
        queries = [
            {"query_id": "q1", "retrieved": ["c1", "c2", "c3"], "gold": ["c3"]},
            {"query_id": "q2", "retrieved": ["c9", "c8", "c7"], "gold": ["c7"]},
        ]
        result = evaluate_rag_retrieval(queries, k=3)
        self.assertEqual(result["metrics"]["recall_at_k"], 1.0)
        # q1 hit at rank 3, q2 hit at rank 3 -> mean precision 1/3
        self.assertAlmostEqual(result["metrics"]["precision_at_k"], round(1 / 3, 4), places=4)
        self.assertAlmostEqual(result["metrics"]["mrr"], round(1 / 3, 4), places=4)

        truncated = evaluate_rag_retrieval(queries, k=1)
        self.assertEqual(truncated["metrics"]["recall_at_k"], 0.0)
        self.assertEqual(truncated["per_query"][0]["retrieved_count"], 1)

    def test_duplicate_ids_do_not_inflate_precision(self):
        result = evaluate_rag_retrieval(
            [{"query_id": "q1", "retrieved": ["c1", "c1", "c1"], "gold": ["c1"]}], k=3
        )
        self.assertEqual(result["per_query"][0]["retrieved_count"], 1)
        self.assertEqual(result["metrics"]["precision_at_k"], 1.0)

    def test_queries_without_gold_are_skipped(self):
        result = evaluate_rag_retrieval(
            [
                {"query_id": "q1", "retrieved": ["c1"], "gold": ["c1"]},
                {"query_id": "q2", "retrieved": ["c2"], "gold": []},
            ],
            k=5,
        )
        self.assertEqual(result["query_count"], 1)
        self.assertEqual(result["skipped_count"], 1)
        self.assertEqual(result["skipped"][0]["reason"], "NO_GOLD_CHUNKS")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            evaluate_rag_retrieval([], 5)
        with self.assertRaises(ValueError):
            evaluate_rag_retrieval([], 0)
        with self.assertRaises(ValueError):
            evaluate_rag_retrieval([{"retrieved": [], "gold": []}], -1)


class ChunkAuditTests(unittest.TestCase):
    def test_clean_corpus_passes(self):
        chunks = [
            {"chunk_id": "c1", "text": "a" * 200, "source": "doc.md", "metadata": {"page": 1}, "start": 0, "end": 200},
            {"chunk_id": "c2", "text": "b" * 200, "source": "doc.md", "metadata": {"page": 2}, "start": 200, "end": 400},
        ]
        result = audit_chunk_quality(chunks, max_chars=500, min_chars=50)
        self.assertTrue(result["passed"])
        self.assertEqual(result["error_count"], 0)
        self.assertEqual(result["findings"], [])

    def test_size_and_empty_violations(self):
        chunks = [
            {"chunk_id": "big", "text": "x" * 900, "source": "a.md", "metadata": {"a": 1}},
            {"chunk_id": "small", "text": "short text here", "source": "a.md", "metadata": {"a": 1}},
            {"chunk_id": "tiny", "text": "     ", "source": "a.md", "metadata": {"a": 1}},
            {"chunk_id": "blank", "text": "", "source": "a.md", "metadata": {"a": 1}},
        ]
        codes = {f["code"] for f in audit_chunk_quality(chunks, max_chars=500, min_chars=100)["findings"]}
        self.assertIn("OVERSIZED_CHUNK", codes)
        self.assertIn("UNDERSIZED_CHUNK", codes)
        self.assertIn("NEAR_EMPTY_CHUNK", codes)

    def test_missing_provenance_and_id(self):
        chunks = [{"text": "y" * 300}]
        result = audit_chunk_quality(chunks, max_chars=500, min_chars=50)
        codes = {f["code"] for f in result["findings"]}
        self.assertTrue({"MISSING_CHUNK_ID", "MISSING_SOURCE", "MISSING_METADATA"} <= codes)
        self.assertFalse(result["passed"])

    def test_duplicate_detection_uses_normalised_text(self):
        chunks = [
            {"chunk_id": "c1", "text": "Same   Body Text", "source": "d.md", "metadata": {"p": 1}},
            {"chunk_id": "c2", "text": "same body   text", "source": "d.md", "metadata": {"p": 2}},
        ]
        result = audit_chunk_quality(chunks, max_chars=500, min_chars=1)
        dupes = [f for f in result["findings"] if f["code"] == "DUPLICATE_CHUNK"]
        self.assertEqual(len(dupes), 1)
        self.assertEqual(dupes[0]["duplicate_of"], "c1")

    def test_coverage_gap_and_overlap_mismatch(self):
        chunks = [
            {"chunk_id": "c1", "text": "a" * 100, "source": "d.md", "metadata": {"p": 1}, "start": 0, "end": 100},
            {"chunk_id": "c2", "text": "b" * 100, "source": "d.md", "metadata": {"p": 2}, "start": 150, "end": 250},
        ]
        result = audit_chunk_quality(chunks, max_chars=500, min_chars=10, overlap_chars=0)
        gap = [f for f in result["findings"] if f["code"] == "COVERAGE_GAP"]
        self.assertEqual(len(gap), 1)
        self.assertEqual(gap[0]["gap"], 50)

        overlapping = [
            {"chunk_id": "c1", "text": "a" * 100, "source": "d.md", "metadata": {"p": 1}, "start": 0, "end": 100},
            {"chunk_id": "c2", "text": "b" * 100, "source": "d.md", "metadata": {"p": 2}, "start": 80, "end": 180},
        ]
        mismatch = [
            f
            for f in audit_chunk_quality(overlapping, max_chars=500, min_chars=10, overlap_chars=50)["findings"]
            if f["code"] == "OVERLAP_MISMATCH"
        ]
        self.assertEqual(len(mismatch), 1)
        self.assertEqual(mismatch[0]["actual_overlap"], 20)

    def test_offset_inconsistency(self):
        chunks = [
            {"chunk_id": "c1", "text": "a" * 100, "source": "d.md", "metadata": {"p": 1}, "start": 0, "end": 60},
        ]
        result = audit_chunk_quality(chunks, max_chars=500, min_chars=10)
        self.assertIn("OFFSET_INCONSISTENT", {f["code"] for f in result["findings"]})
        self.assertEqual(result["size_stats"]["max"], 100)

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            audit_chunk_quality([], max_chars=10)
        with self.assertRaises(ValueError):
            audit_chunk_quality([{"text": "abc"}], max_chars=500, min_chars="nope")


class GroundednessTests(unittest.TestCase):
    contexts = [
        {"id": "s1", "text": "Refunds are processed within 30 days of the original purchase date."},
        {"id": "s2", "text": "Shipping to Canada takes five business days for standard orders."},
    ]

    def test_grounded_answer(self):
        result = score_groundedness(
            "Refunds are processed within 30 days of purchase.",
            self.contexts,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["groundedness_score"], 1.0)
        self.assertEqual(result["claim_count"], 1)

    def test_unsupported_claim_flagged(self):
        result = score_groundedness(
            "Refunds are processed within 30 days of purchase.",
            self.contexts,
            claims=[
                {"claim_id": "ok", "text": "Refunds are processed within 30 days of purchase.", "citations": ["s1"]},
                {"claim_id": "bad", "text": "Customers may return quantum teleporters for full immortality.", "citations": []},
            ],
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["grounded_claims"], 1)
        self.assertEqual([c["claim_id"] for c in result["unsupported_claims"]], ["bad"])
        self.assertIn("bad", result["missing_citations"])

    def test_invalid_and_missing_citations(self):
        result = score_groundedness(
            "Refunds are processed within 30 days of purchase.",
            self.contexts,
            claims=[
                {"claim_id": "c1", "text": "Refunds are processed within 30 days of purchase.", "citations": ["s9"]},
            ],
        )
        self.assertEqual(result["invalid_citations"][0]["citation"], "s9")
        self.assertEqual(result["invalid_citations"][0]["reason"], "UNKNOWN_CITATION_ID")
        self.assertFalse(result["claims"][0]["citations"][0]["supported"])

    def test_cited_context_that_does_not_support(self):
        result = score_groundedness(
            "Shipping to Canada takes five business days.",
            self.contexts,
            claims=[
                {
                    "claim_id": "c1",
                    "text": "Shipping to Canada takes five business days.",
                    "citations": ["s1"],
                },
            ],
        )
        self.assertTrue(result["claims"][0]["cited_but_unsupported"])
        self.assertFalse(result["passed"])

    def test_unsupported_numeric_fact_detected(self):
        result = score_groundedness(
            "Refunds are processed within 90 days of purchase.",
            self.contexts,
            claims=[{"claim_id": "c1", "text": "Refunds are processed within 90 days of purchase."}],
        )
        self.assertEqual(result["unsupported_numbers"][0]["numbers"], ["90"])

    def test_plain_string_contexts_supported(self):
        result = score_groundedness("Shipping to Canada takes five business days.", list(self.contexts[1]["text"] for _ in (0,)))
        self.assertTrue(result["passed"])
        self.assertEqual(result["claims"][0]["best_citation"], "ctx1")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            score_groundedness("", self.contexts)
        with self.assertRaises(ValueError):
            score_groundedness("something", [])
        with self.assertRaises(ValueError):
            score_groundedness("something", self.contexts, min_overlap=2)


class DiffRunsTests(unittest.TestCase):
    baseline = {
        "k": 3,
        "queries": [
            {"query_id": "q1", "retrieved": ["c1", "c2", "c3"], "gold": ["c1"]},
            {"query_id": "q2", "retrieved": ["c4", "c5", "c6"], "gold": ["c4"]},
        ],
    }
    candidate = {
        "k": 3,
        "queries": [
            {"query_id": "q1", "retrieved": ["c2", "c3", "c9"], "gold": ["c1"]},
            {"query_id": "q2", "retrieved": ["c4", "c5", "c6"], "gold": ["c4"]},
        ],
    }

    def test_detects_recall_regression(self):
        result = diff_rag_runs(self.baseline, self.candidate, thresholds={"recall_at_k": 0.75})
        self.assertLess(result["deltas"]["recall_at_k"]["delta"], 0)
        self.assertEqual(result["deltas"]["recall_at_k"]["direction"], "regressed")
        self.assertIn("q1", result["newly_failing_queries"])
        self.assertGreaterEqual(result["regressed_query_count"], 1)
        self.assertFalse(result["passed"])
        self.assertIn("recall_at_k", result["gate_failed_on"])

    def test_stable_run_passes_thresholds(self):
        result = diff_rag_runs(self.baseline, self.baseline, thresholds={"recall_at_k": 0.9, "precision_at_k": 0.3})
        self.assertTrue(result["passed"])
        self.assertEqual(result["gate_failed_on"], [])
        self.assertEqual(result["deltas"]["recall_at_k"]["direction"], "unchanged")

    def test_accepts_precomputed_metrics(self):
        base = {"metrics": {"precision_at_k": 0.9, "recall_at_k": 0.9, "mrr": 0.9, "ndcg_at_k": 0.9}}
        cand = {
            "metrics": {"precision_at_k": 0.5, "recall_at_k": 0.4, "mrr": 0.4, "ndcg_at_k": 0.4},
            "groundedness_score": 0.6,
        }
        result = diff_rag_runs(base, cand, thresholds={"recall_at_k": 0.8, "groundedness": 0.9})
        self.assertFalse(result["passed"])
        self.assertIn("recall_at_k", result["gate_failed_on"])
        self.assertIn("groundedness_score", result["gate_failed_on"])
        self.assertTrue(result["thresholds_regressed"])

    def test_threshold_regression_flag(self):
        base = {"queries": [{"query_id": "q1", "retrieved": ["c1"], "gold": ["c1"]}]}
        cand = {"queries": [{"query_id": "q1", "retrieved": ["c2", "c1"], "gold": ["c1"]}]}
        result = diff_rag_runs(base, cand, thresholds={"recall_at_k": 1.0, "precision_at_k": 1.0})
        self.assertIn("precision_at_k", result["thresholds_regressed"])
        self.assertNotIn("recall_at_k", result["thresholds_regressed"])

    def test_missing_and_added_queries_reported(self):
        base = {"queries": [{"query_id": "q1", "retrieved": ["c1"], "gold": ["c1"]}]}
        cand = {"queries": [{"query_id": "q2", "retrieved": ["c2"], "gold": ["c2"]}]}
        result = diff_rag_runs(base, cand)
        self.assertEqual(result["missing_in_candidate"], ["q1"])
        self.assertEqual(result["added_in_candidate"], ["q2"])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            diff_rag_runs({}, {})
        with self.assertRaises(ValueError):
            diff_rag_runs(self.baseline, self.candidate, thresholds="nope")


class StdioTests(unittest.TestCase):
    def test_initialize_list_and_all_tool_calls(self):
        calls = [
            {
                "name": "evaluate_rag_retrieval",
                "arguments": {
                    "queries": [{"query_id": "q1", "retrieved": ["c1", "c2"], "gold": ["c1"]}],
                    "k": 2,
                },
            },
            {
                "name": "audit_chunk_quality",
                "arguments": {
                    "chunks": [
                        {"chunk_id": "c1", "text": "a" * 200, "source": "d.md", "metadata": {"p": 1}}
                    ]
                },
            },
            {
                "name": "score_groundedness",
                "arguments": {
                    "answer": "Refunds are processed within 30 days of purchase.",
                    "contexts": [{"id": "s1", "text": "Refunds are processed within 30 days of purchase."}],
                },
            },
            {
                "name": "diff_rag_runs",
                "arguments": {
                    "baseline": {"queries": [{"query_id": "q1", "retrieved": ["c1"], "gold": ["c1"]}]},
                    "candidate": {"queries": [{"query_id": "q1", "retrieved": ["c1"], "gold": ["c1"]}]},
                },
            },
        ]
        messages = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ]
        messages += [
            {"jsonrpc": "2.0", "id": i + 3, "method": "tools/call", "params": c} for i, c in enumerate(calls)
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "rag_eval_mcp_server"],
            input="\n".join(map(json.dumps, messages)) + "\n",
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": SRC},
            check=True,
        )
        responses = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(responses), 6)
        self.assertEqual(responses[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertEqual(responses[0]["result"]["serverInfo"]["name"], "rag-eval-mcp-server")
        available = {t["name"] for t in responses[1]["result"]["tools"]}
        self.assertEqual(available, {c["name"] for c in calls})
        for response in responses[2:]:
            self.assertFalse(response["result"]["isError"], response["result"]["content"])
            self.assertIn("structuredContent", response["result"])

    def test_error_paths_do_not_kill_session(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "evaluate_rag_retrieval", "arguments": {"queries": []}}},
            {"jsonrpc": "2.0", "id": 3, "method": "bogus/method"},
            {"jsonrpc": "2.0", "id": 4, "method": "ping"},
        ]
        proc = subprocess.run(
            [sys.executable, "-m", "rag_eval_mcp_server"],
            input="\n".join(map(json.dumps, messages)) + "\nnot-json\n",
            text=True,
            capture_output=True,
            env={**os.environ, "PYTHONPATH": SRC},
            check=True,
        )
        responses = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual(len(responses), 5)
        self.assertTrue(responses[0]["result"]["isError"])
        self.assertTrue(responses[1]["result"]["isError"])
        self.assertEqual(responses[2]["error"]["code"], -32601)
        self.assertEqual(responses[3]["result"], {})
        self.assertEqual(responses[4]["error"]["code"], -32700)


if __name__ == "__main__":
    unittest.main()
