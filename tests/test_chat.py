from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from method_failure_attribution.all_at_once import AllAtOnceMethod
from method_failure_attribution.utils.step_by_step_prompt import (
    StepByStepInput, step_by_step_parser, step_by_step_past_prompt,
)
from data.final_schema import AgentBehavior, Trajectory
from utils.chat import get_chat_completion


class ChatTests(unittest.TestCase):
    def call(self, model):
        return get_chat_completion(model, step_by_step_past_prompt, step_by_step_parser,
                                   StepByStepInput(task="test", target_step_content="test", context_content="[]"))

    def test_missing_usage_uses_ollama_response_metadata(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content='{"error_found":false}', response_metadata={
            "prompt_eval_count": 12, "eval_count": 3, "prompt_eval_cached_count": 4,
        })
        result, cost = self.call(model)
        self.assertFalse(result["error_found"])
        self.assertEqual((cost["input_tokens"], cost["output_tokens"], cost["cached_tokens"]), (12, 3, 4))
        self.assertEqual(cost["usage_missing_calls"], 0)

    def test_completely_missing_usage_is_marked_without_losing_prediction(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content='{"error_found":false}')
        result, cost = self.call(model)
        self.assertFalse(result["error_found"])
        self.assertEqual(cost["usage_missing_calls"], 1)

    def test_json_repair_adds_all_tokens_and_model_latency(self):
        model = Mock()
        model.invoke.side_effect = [
            AIMessage(content="not JSON", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105}),
            AIMessage(content='{"error_found":false}', usage_metadata={"input_tokens": 50, "output_tokens": 3, "total_tokens": 53}),
        ]
        with patch("utils.chat.time.perf_counter", side_effect=[0, 1, 10, 14]):
            _, cost = self.call(model)
        self.assertEqual(model.invoke.call_count, 2)
        self.assertEqual(cost["input_tokens"], 150)
        self.assertEqual(cost["output_tokens"], 8)
        self.assertEqual(cost["latency"], 5)

    def test_invalid_repair_stops_after_one_retry(self):
        model = Mock()
        model.invoke.return_value = AIMessage(content="not JSON")
        with self.assertRaises(OutputParserException):
            self.call(model)
        self.assertEqual(model.invoke.call_count, 2)

    def test_both_methods_share_the_same_chat_helper(self):
        from method_failure_attribution.utils.chat import get_chat_completion as attribution
        from method_slicing.utils.chat import get_chat_completion as slicing
        self.assertIs(attribution, slicing)

    def test_missing_usage_marker_survives_trajectory_cost_aggregation(self):
        trajectory = Trajectory(dataset="test", task="test", behaviors=[AgentBehavior(step_index=1, content="test")])
        with (
            patch("method_failure_attribution.all_at_once.get_chat_model"),
            patch("method_failure_attribution.all_at_once.get_chat_completion", return_value=(
                {"pred_step_index": 1}, {"latency": 1, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "usage_missing_calls": 1},
            )),
        ):
            prediction = AllAtOnceMethod("test").predict(trajectory)
        self.assertEqual(prediction.usage_missing_calls, 1)


if __name__ == "__main__":
    unittest.main()
