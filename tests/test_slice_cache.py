import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_local
from data.final_schema import AgentBehavior, Trajectory
from method_failure_attribution.all_at_once import AllAtOnceMethod
from method_slicing.base import slices_from_ranges


class SliceCacheTests(unittest.TestCase):
    def setUp(self):
        self.trajectory = Trajectory(
            dataset="test", task="test",
            behaviors=[AgentBehavior(step_index=i + 1, content=str(i)) for i in range(4)],
        )

    def test_ranges_cover_trajectory_and_allow_only_explicit_overlap(self):
        behaviors = self.trajectory.behaviors
        for ranges in (None, [], 1, [[False, 4]], [[0, 5]], [[0, 2], [3, 4]], [[1, 4]], [[0, 2]]):
            with self.subTest(ranges=ranges):
                self.assertIsNone(slices_from_ranges(behaviors, ranges, allow_overlap=True))
        ranges = [[0, 3], [1, 4]]
        self.assertIsNone(slices_from_ranges(behaviors, ranges))
        self.assertEqual(slices_from_ranges(behaviors, ranges, allow_overlap=True), [behaviors[:3], behaviors[1:]])

    def test_cached_prediction_skips_slicer_and_its_previous_cost(self):
        slicer = Mock(extra_context=1, last_cost={"input_tokens": 999, "latency": 999})
        cost = {"latency": 1, "input_tokens": 10, "output_tokens": 1, "cached_tokens": 0}
        with (
            patch("method_failure_attribution.all_at_once.get_chat_model"),
            patch("method_failure_attribution.all_at_once.get_chat_completion", return_value=({"pred_step_index": -1}, cost)),
        ):
            method = AllAtOnceMethod("test", slicer)
            prediction = method.predict(self.trajectory, precomputed_slice_ranges=[[0, 3], [1, 4]])
        slicer.slice.assert_not_called()
        self.assertEqual(prediction.input_tokens, 20)
        self.assertEqual(prediction.latency, 2)
        self.assertEqual(run_local._slice_ranges(method, self.trajectory), [[0, 3], [1, 4]])

    def test_invalid_cache_falls_back_and_failed_slicing_clears_old_ranges(self):
        slicer = Mock(extra_context=0)
        slicer.slice.side_effect = ValueError("slicing failed")
        with patch("method_failure_attribution.all_at_once.get_chat_model"):
            method = AllAtOnceMethod("test", slicer)
        method.last_slices = [self.trajectory.behaviors]
        with self.assertRaises(ValueError):
            method.predict(self.trajectory, precomputed_slice_ranges=[[0, 2]])
        slicer.slice.assert_called_once()
        self.assertEqual(method.last_slices, [])

    def test_fingerprint_rejects_changed_content_and_bad_ranges(self):
        sample = {"trajectory_sha256": run_local.trajectory_fingerprint(self.trajectory), "slice_ranges": [[0, 4]]}
        cache = {"data/test.jsonl:0": sample}
        self.assertEqual(run_local.cached_slice_ranges(cache, "data\\test.jsonl:0", self.trajectory, False), [[0, 4]])
        sample["slice_ranges"] = [[0, 2]]
        self.assertIsNone(run_local.cached_slice_ranges(cache, "data/test.jsonl:0", self.trajectory, False))
        sample["slice_ranges"] = [[0, 4]]
        self.trajectory.behaviors[0].content = "changed"
        self.assertIsNone(run_local.cached_slice_ranges(cache, "data/test.jsonl:0", self.trajectory, False))

    def test_cache_parameters_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data/slice_cache/test.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"config": {"slicing": "test", "slicing_parameters": {"extra_context": 1}}, "samples": {"test:0": {}}}), encoding="utf-8")
            with patch.object(run_local, "PROJECT_ROOT", Path(directory)):
                self.assertEqual(run_local.load_slice_cache("test", {}), {})
                self.assertIn("test:0", run_local.load_slice_cache("test", {"extra_context": 1}))

    def test_runner_uses_bundled_4o_mini_slices_without_semantic_computation(self):
        samples = run_local.load_samples()[:2]
        configs = [item for item in run_local.ALL_AT_ONCE_SLICING_CONFIGS if item[1] in (run_local.C99Slice, run_local.TextTilingSlice)]
        cost = {"latency": 1, "input_tokens": 10, "output_tokens": 1, "cached_tokens": 0}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(run_local.PROJECT_ROOT / "data/slice_cache", root / "data/slice_cache")
            with (
                patch.object(run_local, "PROJECT_ROOT", root),
                patch.object(run_local, "load_samples", return_value=samples),
                patch.object(run_local, "ALL_AT_ONCE_SLICING_CONFIGS", configs),
                patch.object(run_local, "STEP_BY_STEP_SLICING_CONFIGS", []),
                patch.object(run_local, "check_gpu"),
                patch.object(run_local, "configure_ollama"),
                patch.object(run_local.C99Slice, "slice", side_effect=AssertionError("C99 recomputed")),
                patch.object(run_local.TextTilingSlice, "slice", side_effect=AssertionError("TextTiling recomputed")),
                patch("method_failure_attribution.all_at_once.get_chat_model"),
                patch("method_failure_attribution.all_at_once.get_chat_completion", return_value=({"pred_step_index": 1}, cost)),
                patch.object(sys, "argv", ["run_local.py", "deepseek-r1:32b"]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                run_local.main()
            results = root / "outputs/experiments/e001_latency_accuracy_tradeoff/deepseek-r1-32b/predictions"
            for name, _, _ in configs:
                saved = json.loads((results / f"{name}__all_at_once.json").read_text(encoding="utf-8"))
                self.assertEqual(len(saved["samples"]), 2)
                for sample in saved["samples"].values():
                    self.assertEqual(sample["status"], "complete")
                    self.assertTrue(sample["slice_cache_used"])


if __name__ == "__main__":
    unittest.main()
