import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_local
from data.final_schema import AgentBehavior, Trajectory
from method_failure_attribution.base import FailureAttributionOutput
from method_slicing.fixed_step import FixedStepSlicing


class LocalRunnerTests(unittest.TestCase):
    def test_cli_accepts_model_url_and_dryrun(self):
        with patch.object(sys, "argv", ["run_local.py", "qwen3:32b", "--dryrun"]):
            self.assertEqual(vars(run_local.parse_args()), {"model": "qwen3:32b", "url": "http://localhost:11434", "dryrun": True})
        for option in ("--model", "--context-length", "--allow-fresh", "--check-gpu", "--dry-run"):
            with self.subTest(option=option), patch.object(sys, "argv", ["run_local.py", "test", option]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    run_local.parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_custom_url_reaches_gpu_check_and_model_setup(self):
        url = "http://gpu-server:11434"
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(run_local, "PROJECT_ROOT", Path(directory)),
                patch.object(run_local, "load_samples", return_value=[]),
                patch.object(run_local, "check_gpu") as check_gpu,
                patch.object(run_local, "configure_ollama") as configure,
                patch.object(sys, "argv", ["run_local.py", "test", "--url", url]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run_local.main()
            check_gpu.assert_called_once_with("test", url, 32768)
            configure.assert_called_once_with(url, 32768)

    def test_fresh_dryrun_does_not_create_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(run_local, "PROJECT_ROOT", root),
                patch.object(run_local, "load_samples", return_value=[]),
                patch.object(sys, "argv", ["run_local.py", "test", "--url", "http://gpu-server:11434", "--dryrun"]),
                patch.object(run_local, "check_gpu", side_effect=AssertionError("GPU during dryrun")),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run_local.main()
            self.assertFalse((root / "outputs").exists())

    def test_configs_are_unique_fixed_step_settings(self):
        configs = run_local.run_configs("test")
        self.assertEqual(len(configs), 16)
        self.assertEqual(len({(name, attribution) for name, _, _, attribution, _ in configs}), 16)
        for _, cls, params, attribution, _ in configs:
            self.assertEqual(attribution, "step_by_step")
            if cls is not None:
                self.assertTrue(issubclass(cls, FixedStepSlicing))
                self.assertIn(cls(**params).max_steps_per_slice, (5, 7, 9, 11, 13))

    def test_all_at_once_backlog_is_specific_to_each_model(self):
        for model, count in (("qwen3:32b", 1), ("deepseek-r1:32b", 20), ("glm-4.7-flash:q8_0", 9)):
            with self.subTest(model=model):
                configs = run_local.run_configs(model)
                names = {(name, attribution) for name, _, _, attribution, _ in configs}
                self.assertEqual(len(names), 16 + count)
                all_at_once = [item for item in configs if item[3] == "all_at_once"]
                self.assertEqual({item[0] for item in all_at_once}, run_local.ALL_AT_ONCE_BACKLOG[model])
                for name, _, params, _, method in all_at_once:
                    self.assertIs(method, run_local.AllAtOnceMethod)
                    self.assertNotIn("transformer", name)
                    if name == "llm_based":
                        self.assertEqual(params, {"model_name": model})
                self.assertEqual(sum(item[3] == "step_by_step" for item in configs), 16)
        self.assertEqual(run_local.ALL_AT_ONCE_BACKLOG["qwen3:32b"], {"llm_based"})

    def test_all_at_once_retries_failed_and_missing_samples_only(self):
        trajectory = Trajectory(
            dataset="test", task="test", mistake_step=1, mistake_agent="agent",
            behaviors=[AgentBehavior(step_index=1, agent_name="agent", content="error")],
        )
        prediction = FailureAttributionOutput(pred_step_index=1, latency=0, input_tokens=0, output_tokens=0, cached_tokens=0)
        slicer = Mock()
        params = {"tokenizer": "bow", "rank_window": 5, "min_slice_steps": 3}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "outputs/experiments/e001_latency_accuracy_tradeoff/test/predictions"
            results.mkdir(parents=True)
            entry = {"file": "c99_bow_rank5_min3__all_at_once.json", "model": "test", "slicing": "c99_bow_rank5_min3", "slicing_parameters": params, "attribution": "all_at_once"}
            (results / "index.json").write_text(json.dumps({"configs": {"c99_bow_rank5_min3__all_at_once": entry}}), encoding="utf-8")
            result_path = results / entry["file"]
            saved_samples = {
                "test:0": {"status": "complete", "prediction": prediction.model_dump(), "trajectory_sha256": run_local.trajectory_fingerprint(trajectory)},
                "test:1": {"status": "token_limit_exceeded", "context_length": 32768, "trajectory_sha256": run_local.trajectory_fingerprint(trajectory)},
                "test:2": {"status": "failed"},
            }
            result_path.write_text(json.dumps({"config": entry, "samples": saved_samples}), encoding="utf-8")
            with (
                patch.object(run_local, "PROJECT_ROOT", root),
                patch.object(run_local, "load_samples", return_value=[("test", i, trajectory, f"test:{i}") for i in range(4)]),
                patch.object(run_local, "ALL_AT_ONCE_SLICING_CONFIGS", [("c99_bow_rank5_min3", slicer, params)]),
                patch.object(run_local, "ALL_AT_ONCE_BACKLOG", {"test": {"c99_bow_rank5_min3"}}),
                patch.object(run_local, "STEP_BY_STEP_SLICING_CONFIGS", []),
                patch.object(run_local, "AllAtOnceMethod") as method_class,
                patch.object(run_local, "check_gpu"),
                patch.object(run_local, "configure_ollama"),
                patch.object(sys, "argv", ["run_local.py", "test"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                method = method_class.return_value
                method.predict.return_value = prediction
                method.last_slices = [trajectory.behaviors]
                run_local.main()
                self.assertEqual(method.predict.call_count, 2)
                self.assertIsInstance(slicer.call_args.kwargs["tokenizer"], run_local.BOW)
                run_local.main()
                self.assertEqual(method.predict.call_count, 2)
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["samples"]["test:0"], saved_samples["test:0"])
            self.assertEqual(result["samples"]["test:1"], saved_samples["test:1"])
            self.assertEqual(result["config"]["slicing_parameters"], params)

    def test_dry_run_counts_resume_without_network_or_writes(self):
        trajectory = Trajectory(dataset="test", task="test", behaviors=[], mistake_step=1, mistake_agent="agent")
        key = "data/gold/test.jsonl:0"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "outputs/experiments/e001_latency_accuracy_tradeoff/test/predictions"
            results.mkdir(parents=True)
            entry = {"file": "baseline.json", "model": "test", "slicing": "no_slicing", "slicing_parameters": {}, "attribution": "step_by_step"}
            (results / "index.json").write_text(json.dumps({"configs": {
                "no_slicing__step_by_step": entry,
                "llm_based__all_at_once": {"file": "obsolete-missing.json", "model": "test"},
            }}), encoding="utf-8")
            (results / "baseline.json").write_text(json.dumps({"config": entry, "samples": {
                key: {"status": "complete", "prediction": {}, "trajectory_sha256": run_local.trajectory_fingerprint(trajectory)},
            }}), encoding="utf-8")
            before = {p: p.read_bytes() for p in results.iterdir()}
            output = io.StringIO()
            with (
                patch.object(run_local, "PROJECT_ROOT", root),
                patch.object(run_local, "load_samples", return_value=[("data/gold/test.jsonl", 0, trajectory, key)]),
                patch.object(sys, "argv", ["run_local.py", "test", "--dryrun"]),
                patch.object(run_local.httpx, "Client", side_effect=AssertionError("Network during dry run")),
                patch.object(run_local, "configure_ollama", side_effect=AssertionError("Model setup during dry run")),
                patch.object(run_local, "check_gpu", side_effect=AssertionError("GPU during dry run")),
                patch.object(run_local, "_write_json_atomic", side_effect=AssertionError("Write during dry run")),
                contextlib.redirect_stdout(output),
            ):
                run_local.main()
            self.assertIn("no_slicing__step_by_step: 1 already done, 0 pending", output.getvalue())
            self.assertIn("Total: 15 pending", output.getvalue())
            self.assertEqual(before, {p: p.read_bytes() for p in results.iterdir()})

    def test_resume_retries_only_when_needed(self):
        self.assertTrue(run_local.should_run(None, 32768))
        self.assertFalse(run_local.should_run({"status": "complete", "prediction": {}}, 32768))
        self.assertTrue(run_local.should_run({"status": "failed"}, 32768))
        sample = {"status": "token_limit_exceeded", "context_length": 32768}
        self.assertFalse(run_local.should_run(sample, 32768))
        self.assertTrue(run_local.should_run(sample, 65536))

    def test_resume_checks_fingerprint_before_skipping_complete_or_token_limit(self):
        for status in ("complete", "token_limit_exceeded"):
            sample = {"status": status, "prediction": {}, "context_length": 32768, "trajectory_sha256": "old"}
            self.assertTrue(run_local.should_run(sample, 32768, "new"))
            self.assertFalse(run_local.should_run(sample, 32768, "old"))
        legacy = {"status": "complete", "prediction": {}}
        self.assertFalse(run_local.should_run(legacy, 32768, "known", "known"))
        self.assertTrue(run_local.should_run(legacy, 32768, "changed", "known"))
        self.assertTrue(run_local.should_run(legacy, 32768, "unknown"))

    def test_checkpoint_setting_mismatch_is_rejected_before_gpu_or_writes(self):
        expected = {"model": "test", "slicing": "no_slicing", "slicing_parameters": {}, "attribution": "step_by_step"}
        for field, value in (("model", "other"), ("slicing", "other"), ("slicing_parameters", {"max_steps_per_slice": 99}), ("attribution", "all_at_once")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                results = root / "outputs/experiments/e001_latency_accuracy_tradeoff/test/predictions"
                results.mkdir(parents=True)
                entry = {**expected, field: value, "file": "baseline.json"}
                index = results / "index.json"
                index.write_text(json.dumps({"configs": {"no_slicing__step_by_step": entry}}), encoding="utf-8")
                original = index.read_bytes()
                with (
                    patch.object(run_local, "PROJECT_ROOT", root),
                    patch.object(run_local, "load_samples", return_value=[]),
                    patch.object(run_local, "check_gpu") as gpu,
                    patch.object(sys, "argv", ["run_local.py", "test"]),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    with self.assertRaisesRegex(ValueError, "mismatched"):
                        run_local.main()
                    gpu.assert_not_called()
                self.assertEqual(index.read_bytes(), original)

    def test_prediction_is_evaluated_saved_and_resumed(self):
        trajectory = Trajectory(
            dataset="test", task="test",
            behaviors=[AgentBehavior(step_index=1, agent_name="agent", content="error")],
            mistake_step=1, mistake_agent="agent",
        )
        key = "data/gold/test.jsonl:0"
        prediction = FailureAttributionOutput(pred_step_index=1, latency=0, input_tokens=0, output_tokens=0, cached_tokens=0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(run_local, "PROJECT_ROOT", root),
                patch.object(run_local, "load_samples", return_value=[("data/gold/test.jsonl", 0, trajectory, key)]),
                patch.object(run_local, "StepByStepMethod") as method_class,
                patch.object(run_local, "check_gpu"),
                patch.object(run_local, "configure_ollama"),
                patch.object(sys, "argv", ["run_local.py", "test"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                method = method_class.return_value
                method.predict.return_value = prediction
                method.last_slices = [trajectory.behaviors]
                run_local.main()
                self.assertEqual(method.predict.call_count, 16)
                run_local.main()
                self.assertEqual(method.predict.call_count, 16)
            results = root / "outputs/experiments/e001_latency_accuracy_tradeoff/test/predictions"
            sample = json.loads((results / "no_slicing__step_by_step.json").read_text(encoding="utf-8"))["samples"][key]
            self.assertEqual(sample["status"], "complete")
            self.assertEqual(sample["metrics"], {"step_accuracy": 1, "agent_accuracy": 1})
            self.assertEqual(sample["slice_ranges"], [[0, 1]])

    def test_first_sample_service_failure_leaves_resumable_checkpoint(self):
        trajectory = Trajectory(dataset="test", task="test", behaviors=[], mistake_step=1, mistake_agent="agent")
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(run_local, "PROJECT_ROOT", Path(directory)),
                patch.object(run_local, "load_samples", return_value=[("test", 0, trajectory, "test:0")]),
                patch.object(run_local, "check_gpu"),
                patch.object(run_local, "configure_ollama"),
                patch.object(run_local, "StepByStepMethod") as method_class,
                patch.object(sys, "argv", ["run_local.py", "test"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                method_class.return_value.predict.side_effect = run_local.httpx.ConnectError("connection refused")
                with self.assertRaises(RuntimeError):
                    run_local.main()
                with patch.object(sys, "argv", ["run_local.py", "test", "--dryrun"]):
                    run_local.main()


if __name__ == "__main__":
    unittest.main()
