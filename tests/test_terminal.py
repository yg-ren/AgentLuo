import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agentluo.chat import run_chat


class TerminalTests(unittest.TestCase):
    def invoke(self, database, lines, model=None):
        output = io.StringIO()
        with patch("builtins.input", side_effect=lines), redirect_stdout(output):
            asyncio.run(run_chat(database, model))
        return output.getvalue()

    def test_two_turns_are_available_after_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "chat.sqlite3"
            self.invoke(database, ["样品瓶放在蓝色盒子里。", "明天要检查标签。", "/exit"])
            history = self.invoke(database, ["/history", "/exit"])
            recall = self.invoke(database, ["/recall 蓝色盒子", "/exit"])
        self.assertEqual(history.count("user> "), 2)
        self.assertEqual(history.count("agent> "), 2)
        self.assertIn("蓝色盒子", history)
        self.assertIn("[话题事件]", recall)
        self.assertIn("蓝色盒子", recall)

    def test_local_model_receives_prior_turn_and_returns_reply(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "chat.sqlite3"
            self.invoke(database, ["第一条消息", "/exit"])
            response = io.BytesIO(json.dumps({"message": {"content": "这是第二次回复。"}}).encode())
            response.status = 200
            with patch("agentluo.chat.http.client.HTTPConnection") as connect:
                connection = connect.return_value
                connection.getresponse.return_value = response
                self.invoke(database, ["第二条消息", "/exit"], model="test-local")
            method, path, body, _ = connection.request.call_args.args
            self.assertEqual((method, path), ("POST", "/api/chat"))
            payload = json.loads(body)
            self.assertEqual(payload["model"], "test-local")
            dialogue = [item["content"] for item in payload["messages"] if item["role"] == "user"]
            self.assertEqual(dialogue, ["第一条消息", "第二条消息"])
            self.assertIn("这是第二次回复。", self.invoke(database, ["/history", "/exit"]))

    def test_failed_model_call_leaves_history_intact(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "chat.sqlite3"
            with patch("agentluo.chat.generate_with_ollama", side_effect=ConnectionRefusedError):
                result = self.invoke(database, ["sample", "/exit"], model="test-local")
            self.assertIn("本轮未保存", result)
            self.assertNotIn("user> ", self.invoke(database, ["/history", "/exit"]))
