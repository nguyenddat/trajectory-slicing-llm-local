import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_local
from data.final_schema import AgentBehavior, Trajectory


class OllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, body, status=200):
        content = (json.dumps(body) + "\n").encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/api/tags":
            self.respond({"models": [{"name": "test"}]})
        elif self.path == "/api/version":
            self.respond({"version": self.server.version})
        elif self.path == "/api/ps":
            self.respond({"models": [{"name": "test", "size": 100, "size_vram": 100}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if body.get("truncate") is not False or body.get("shift") is not False:
            self.respond({"error": "strict context flags missing"}, 400)
        elif self.path == "/api/generate":
            self.respond({"response": "OK", "done": True})
        elif self.server.overflow:
            self.respond({"error": "the input length exceeds the context length"}, 413)
        else:
            prompt = body["messages"][-1]["content"]
            answer = {"pred_step_index": 1} if "pred_step_index" in prompt else {"error_found": True}
            response = {
                "model": "test", "created_at": "2026-12-10T00:00:00Z",
                "message": {"role": "assistant", "content": json.dumps(answer)},
                "done": True, "done_reason": "stop",
            }
            if not self.server.missing_usage:
                response.update(prompt_eval_count=10, eval_count=3)
            self.respond(response)


class OllamaHTTPTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
        self.server.version = "0.12.6"
        self.server.overflow = False
        self.server.missing_usage = False
        self.server.requests = []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.trajectory = Trajectory(
            dataset="test", task="test", mistake_step=1, mistake_agent="agent",
            behaviors=[AgentBehavior(step_index=1, agent_name="agent", content="test")],
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.directory.cleanup()

    def run_runner(self):
        configs = [("no_slicing", None, {}, name, cls) for name, cls in (
            ("all_at_once", run_local.AllAtOnceMethod), ("step_by_step", run_local.StepByStepMethod),
        )]
        with (
            patch.object(run_local, "PROJECT_ROOT", self.root),
            patch.object(run_local, "load_samples", return_value=[("test", 0, self.trajectory, "test:0")]),
            patch.object(run_local, "run_configs", return_value=configs),
            patch.object(sys, "argv", ["run_local.py", "test", "--url", self.url]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_local.main()

    def saved_samples(self):
        results = self.root / "outputs/experiments/e001_latency_accuracy_tradeoff/test/predictions"
        return [json.loads(path.read_text(encoding="utf-8"))["samples"]["test:0"] for path in results.glob("*__*.json")]

    def test_real_chat_client_sends_strict_flags_and_resume_checks_content(self):
        self.run_runner()
        self.assertEqual(len(self.saved_samples()), 2)
        for sample in self.saved_samples():
            self.assertEqual(sample["status"], "complete")
            self.assertEqual(sample["prediction"]["input_tokens"], 10)
            self.assertEqual(sample["prediction"]["usage_missing_calls"], 0)
        before = sum(path == "/api/chat" for path, _ in self.server.requests)
        self.run_runner()
        self.assertEqual(sum(path == "/api/chat" for path, _ in self.server.requests), before)
        self.trajectory.behaviors[0].content = "changed content"
        self.run_runner()
        self.assertEqual(sum(path == "/api/chat" for path, _ in self.server.requests), before + 2)

    def test_overflow_is_saved_and_skipped_until_context_increases(self):
        self.server.overflow = True
        self.run_runner()
        for sample in self.saved_samples():
            self.assertEqual(sample["status"], "token_limit_exceeded")
            self.assertIsNone(sample["prediction"])
        before = sum(path == "/api/chat" for path, _ in self.server.requests)
        self.run_runner()
        self.assertEqual(sum(path == "/api/chat" for path, _ in self.server.requests), before)
        with patch.object(run_local, "DEFAULT_CONTEXT_LENGTHS", {"test": 65536}):
            self.run_runner()
        self.assertEqual(sum(path == "/api/chat" for path, _ in self.server.requests), before + 2)

    def test_missing_usage_still_produces_marked_predictions(self):
        self.server.missing_usage = True
        self.run_runner()
        for sample in self.saved_samples():
            self.assertEqual(sample["status"], "complete")
            self.assertEqual(sample["prediction"]["usage_missing_calls"], 1)

    def test_old_server_is_rejected_before_inference(self):
        self.server.version = "0.12.5"
        with self.assertRaisesRegex(RuntimeError, "Ollama >= 0.12.6"):
            run_local.check_gpu("test", self.url, 32768)
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
