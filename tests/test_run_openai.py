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
import run_openai
from core import chat_models
from data.final_schema import AgentBehavior, Trajectory


class OpenAIRunnerTests(unittest.TestCase):
    def test_same_model_switches_endpoint_and_key(self):
        clients = [object(), object()]
        with (
            patch.object(run_openai.config, "openrouter_api_key", "router"),
            patch.object(run_openai.config, "openai_api_key", "direct"),
            patch.object(run_openai, "run_experiment"),
            patch.object(chat_models, "model_cache", {}),
            patch.object(chat_models, "ChatOpenAI", side_effect=clients) as client,
        ):
            for url, key, expected in [
                ("https://openrouter.ai/api/v1", "router", clients[0]),
                ("https://api.openai.com/v1", "direct", clients[1]),
            ]:
                with patch.object(sys, "argv", ["run_openai.py", "--model_name", "test", "--base_url", url]):
                    run_openai.main()
                client.assert_called_with(model="test", temperature=run_openai.config.model_temperature,
                                          base_url=url, api_key=key, use_responses_api=False)
                self.assertIs(chat_models.get_chat_model("test"), expected)
            self.assertEqual(client.call_count, 2)

    def test_mini_resumes_only_directional_windows(self):
        model = "openai/gpt-4o-mini-2024-07-18"
        configs = run_local.run_configs(model, openai_api=True)
        self.assertEqual({(name, method) for name, _, _, method, _ in configs}, {
            (f"fixed_step_{mode}_{size}", "step_by_step")
            for mode in ("centered", "past", "future") for size in (5, 7, 9, 11, 13)
        })
        self.assertEqual(len(run_local.run_configs("openai/gpt-4o", openai_api=True)), 36)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            run_local.run_experiment(model, "https://example.test/v1", openai_api=True, dryrun=True)
        self.assertIn("fixed_step_centered_5__step_by_step: 222 already done, 254 pending", output.getvalue())
        self.assertIn("fixed_step_centered_7__step_by_step: 3 already done, 473 pending", output.getvalue())
        self.assertIn("Total: 6915 pending", output.getvalue())

    def test_chat_completions_and_resume(self):
        trajectory = Trajectory(
            dataset="test", task="test", mistake_step=1, mistake_agent="agent",
            behaviors=[AgentBehavior(step_index=1, agent_name="agent", content="test")],
        )
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, self.headers["Authorization"], body["model"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "id": "test", "object": "chat.completion", "created": 1, "model": "vendor/model",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": '{"pred_step_index": 1}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
                }).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        argv = ["run_openai.py", "vendor/model", "--url", f"http://127.0.0.1:{server.server_port}/v1"]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(run_local, "PROJECT_ROOT", Path(directory)),
            patch.object(run_local, "load_samples", return_value=[("test", 0, trajectory, "test:0")]),
            patch.object(run_local, "ALL_AT_ONCE_SLICING_CONFIGS", [("no_slicing", None, {})]),
            patch.object(run_local, "STEP_BY_STEP_SLICING_CONFIGS", []),
            patch.object(run_local, "check_gpu", side_effect=AssertionError("Unexpected GPU check")),
            patch.object(run_openai.config, "openai_api_key", "test-secret"),
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            run_openai.main()
            run_openai.main()
            self.assertEqual(requests, [("/v1/chat/completions", "Bearer test-secret", "vendor/model")])
            result, = Path(directory).rglob("no_slicing__all_at_once.json")
            saved = result.read_text(encoding="utf-8")
            self.assertNotIn("test-secret", saved)
            self.assertEqual(json.loads(saved)["samples"]["test:0"]["prediction"]["input_tokens"], 10)
