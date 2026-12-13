import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_eval_mcp_server.server import handle


def fields(schema):
    for child in schema.get("properties", {}).values():
        yield child
        yield from fields(child)
    if "items" in schema:
        yield schema["items"]
        yield from fields(schema["items"])


class DiscoveryTests(unittest.TestCase):
    def test_advertised_examples(self):
        tools = handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"][
            "tools"
        ]
        self.assertEqual(len(tools), 4)
        for tool in tools:
            with self.subTest(tool=tool["name"]):
                schema = tool["inputSchema"]
                self.assertTrue(tool["description"].strip())
                for field in fields(schema):
                    self.assertTrue(field["description"].strip())
                    self.assertIsInstance(field["examples"], list)
                    self.assertTrue(field["examples"])
                args = {
                    key: field["examples"][0]
                    for key, field in schema["properties"].items()
                }
                result = handle(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool["name"], "arguments": args},
                    }
                )["result"]
                self.assertIs(result["isError"], False, result)
                self.assertTrue(result["structuredContent"])
                self.assertEqual(
                    json.loads(result["content"][0]["text"]),
                    result["structuredContent"],
                )
