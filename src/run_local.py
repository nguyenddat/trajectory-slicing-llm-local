#!/usr/bin/env python
"""Run the existing attribution/slicing experiment against a local Ollama host."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import httpx
from openai import APIError

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.chat_models import configure_ollama
from data.final_schema import Trajectory
from method_failure_attribution.all_at_once import AllAtOnceMethod
from method_failure_attribution.base import FailureAttributionOutput
from method_failure_attribution.step_by_step import (
    FutureOnlyFixedStepSlicing,
    PastOnlyFixedStepSlicing,
    StepByStepMethod,
)
from method_slicing.fixed_step import FixedStepSlicing
from method_slicing.base import slices_from_ranges
from method_slicing.fixed_token import FixedTokenSlicing
from method_slicing.c99 import C99Slice
from method_slicing.llm_based import LlmBasedSlicing
from method_slicing.text_tiling import TextTilingSlice
from method_slicing.tokenization.bow import BOW

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OLLAMA_URL = "http://localhost:11434"
MISSING_LABELS_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "missing_failure_labels.jsonl"
)
INPUT_PATHS = (
    PROJECT_ROOT / "data/gold/agentrx/magentic_one.jsonl",
    PROJECT_ROOT / "data/gold/agentrx/tau_retail.jsonl",
    PROJECT_ROOT / "data/gold/trace_elephant/trajectories.jsonl",
    PROJECT_ROOT / "data/gold/who_when/algorithm_generated.jsonl",
    PROJECT_ROOT / "data/gold/who_when/hand_crafted.jsonl",
)
STEP_BY_STEP_SLICING_CONFIGS = [
    ("no_slicing", None, {}),
] + [
    (
        f"fixed_step_{direction}_{steps}",
        slicing_class,
        {"max_steps_per_slice": steps},
    )
    for direction, slicing_class in (
        ("centered", FixedStepSlicing),
        ("past", PastOnlyFixedStepSlicing),
        ("future", FutureOnlyFixedStepSlicing),
    )
    for steps in (5, 7, 9, 11, 13)
]
DEFAULT_CONTEXT_LENGTHS = {
    "qwen3:32b": 32768,
    "deepseek-r1:32b": 131072,
    "glm-4.7-flash:q8_0": 202752,
}
GPT_4O_MINI_MODELS = {
    "openai/gpt-4o-mini-2024-07-18", "openai/gpt-4o-mini",
    "gpt-4o-mini-2024-07-18", "gpt-4o-mini",
}
GPT_4O_MINI_REMAINING = {
    f"fixed_step_{direction}_{steps}"
    for direction in ("centered", "past", "future")
    for steps in (5, 7, 9, 11, 13)
}
ALL_AT_ONCE_SLICING_CONFIGS = [
    ("no_slicing", None, {}),
] + [
    (f"fixed_step_{steps}" + (f"_overlap{overlap}" if overlap else ""), FixedStepSlicing,
     {"max_steps_per_slice": steps, **({"overlapping": overlap} if overlap else {})})
    for steps in (5, 7, 9, 11, 13)
    for overlap in (0, steps // 2)
] + [
    (f"fixed_token_{tokens}" + (f"_overlap{overlap}" if overlap else ""), FixedTokenSlicing,
     {"max_tokens_per_slice": tokens, **({"overlapping": overlap} if overlap else {})})
    for tokens in (8000, 15000)
    for overlap in (0, tokens // 2)
] + [
    ("llm_based", LlmBasedSlicing, {}),
] + [
    ("c99_bow_rank5_min3" + ("_extra_context1" if extra else ""), C99Slice,
     {"tokenizer": "bow", "rank_window": 5, "min_slice_steps": 3,
      **({"extra_context": 1} if extra else {})})
    for extra in (False, True)
] + [
    ("text_tiling_bow_window2_min3" + ("_extra_context1" if extra else ""), TextTilingSlice,
     {"tokenizer": "bow", "window_step": 2, "smoothing_width": 3,
      "smoothing_rounds": 1, "min_slice_steps": 3,
      **({"extra_context": 1} if extra else {})})
    for extra in (False, True)
]
ALL_AT_ONCE_BACKLOG = {
    "qwen3:32b": {"llm_based"},
    "deepseek-r1:32b": {name for name, _, _ in ALL_AT_ONCE_SLICING_CONFIGS},
    "glm-4.7-flash:q8_0": {
        "no_slicing", "fixed_step_9", "fixed_step_5_overlap2", "fixed_step_9_overlap4",
        "llm_based", "c99_bow_rank5_min3", "c99_bow_rank5_min3_extra_context1",
        "text_tiling_bow_window2_min3", "text_tiling_bow_window2_min3_extra_context1",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Exact Ollama model tag")
    parser.add_argument("--url", default=OLLAMA_URL, help="Ollama base URL (default: http://localhost:11434)")
    parser.add_argument("--dryrun", action="store_true", help="Show resume counts without Ollama or file writes")
    return parser.parse_args()


def run_configs(model_name: str, *, openai_api: bool = False):
    mini = openai_api and model_name in GPT_4O_MINI_MODELS
    all_at_once = [] if mini else ALL_AT_ONCE_SLICING_CONFIGS
    return [
        (name, cls, {"model_name": model_name} if name == "llm_based" else params,
         "all_at_once", AllAtOnceMethod)
        for name, cls, params in all_at_once
        if openai_api or name in ALL_AT_ONCE_BACKLOG.get(model_name, set())
    ] + [
        (name, cls, params, "step_by_step", StepByStepMethod)
        for name, cls, params in STEP_BY_STEP_SLICING_CONFIGS
        if not mini or name in GPT_4O_MINI_REMAINING
    ]


def wait_for_model(model_name: str, url: str) -> None:
    deadline = time.monotonic() + 30 * 60
    with httpx.Client(base_url=url, timeout=30) as client:
        while True:
            try:
                response = client.get("/api/tags")
                response.raise_for_status()
                available = {item["name"] for item in response.json()["models"]}
                if model_name in available:
                    version_response = client.get("/api/version")
                    version_response.raise_for_status()
                    version = re.match(r"(\d+)\.(\d+)\.(\d+)", version_response.json().get("version", ""))
                    if version is None or tuple(map(int, version.groups())) < (0, 12, 6):
                        raise RuntimeError("Ollama >= 0.12.6 is required to reject context overflow without truncation")
                    return
                raise ValueError(
                    f"Ollama model {model_name!r} is not installed at {url}. "
                    f"Available: {sorted(available)}"
                )
            except httpx.TransportError as error:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Ollama at {url} was unavailable for 30 minutes") from error
                print(f"Waiting for Ollama at {url}: {error}", flush=True)
                time.sleep(15)


def load_samples() -> list[tuple[str, int, Trajectory, str]]:
    samples = []
    for input_path in INPUT_PATHS:
        source_name = input_path.relative_to(PROJECT_ROOT).as_posix()
        with input_path.open(encoding="utf-8") as source:
            for index, line in enumerate(line for line in source if line.strip()):
                trajectory = Trajectory.model_validate_json(line)
                if (
                    trajectory.mistake_step is not None
                    and str(trajectory.mistake_step).strip().lower() not in {"", "none"}
                    and trajectory.mistake_agent
                ):
                    samples.append((source_name, index, trajectory, f"{source_name}:{index}"))
    return samples


def read_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Empty checkpoint file: {path}")
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in checkpoint: {path}")
    return value


def should_run(sample: dict | None, context_length: int | None, fingerprint: str | None = None, legacy_fingerprint: str | None = None) -> bool:
    if not isinstance(sample, dict):
        return True
    if fingerprint is not None and sample.get("trajectory_sha256", legacy_fingerprint) != fingerprint:
        return True
    if sample.get("status") == "token_limit_exceeded":
        return context_length is not None and (sample.get("context_length") or 0) < context_length
    return not (sample.get("status") == "complete" and isinstance(sample.get("prediction"), dict))


def validate_checkpoint_config(saved: dict, expected: dict, path: Path) -> None:
    if not isinstance(saved, dict):
        raise ValueError(f"Invalid config in checkpoint {path}")
    for key in ("model", "slicing", "slicing_parameters", "attribution"):
        if saved.get(key) != expected[key]:
            raise ValueError(f"Checkpoint {path} has mismatched {key}; refusing to mix experiment settings")


def trajectory_fingerprint(trajectory: Trajectory) -> str:
    return hashlib.sha256(trajectory.model_dump_json().encode("utf-8")).hexdigest()


def load_slice_cache(slicing_name: str, params: dict) -> dict:
    path = PROJECT_ROOT / "data" / "slice_cache" / f"{slicing_name}.json"
    try:
        cache = read_json(path, {})
    except (ValueError, OSError):
        return {}
    config = cache.get("config", {})
    if not isinstance(config, dict) or config.get("slicing") != slicing_name or config.get("slicing_parameters") != params:
        return {}
    return cache.get("samples", {}) if isinstance(cache.get("samples"), dict) else {}


def cached_slice_ranges(cache: dict, sample_key: str, trajectory: Trajectory, allow_overlap: bool) -> list[list[int]] | None:
    sample = cache.get(sample_key.replace("\\", "/"))
    if not isinstance(sample, dict) or sample.get("trajectory_sha256") != trajectory_fingerprint(trajectory):
        return None
    ranges = sample.get("slice_ranges")
    if slices_from_ranges(trajectory.behaviors, ranges, allow_overlap=allow_overlap) is None:
        return None
    return ranges


def is_token_limit_error(error: dict) -> bool:
    message = str(error.get("message", "")).lower()
    return error.get("type") == "OpenAIContextOverflowError" or any(
        marker in message
        for marker in (
            "context_length_exceeded", "maximum context length", "token limit exceeded",
            "token count", "too many tokens", "input token limit", "request too large",
            "exceeds the available context size", "prompt is longer than the context length",
            "input length exceeds", "exceeds context length", "context window exceeded",
        )
    )


def is_service_error(error: Exception) -> bool:
    if isinstance(error, httpx.TransportError):
        return True
    if getattr(error, "status_code", None) in {404, 500, 502, 503, 504}:
        return True
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "connection refused", "failed to connect", "service unavailable",
            "status code: 503", "model not found", "model is not loaded",
        )
    )


def check_gpu(model_name: str, url: str, context_length: int) -> None:
    wait_for_model(model_name, url)
    with httpx.Client(base_url=url, timeout=600) as client:
        response = client.post(
            "/api/generate",
            json={
                "model": model_name,
                "prompt": "OK",
                "stream": False,
                "truncate": False,
                "shift": False,
                "options": {"num_ctx": context_length, "num_predict": 1},
            },
        )
        response.raise_for_status()
        response = client.get("/api/ps")
        response.raise_for_status()
        loaded = next(
            (item for item in response.json()["models"] if item.get("name") == model_name),
            None,
        )
    if loaded is None:
        raise RuntimeError(f"Ollama did not keep {model_name} loaded after the GPU check")
    vram = loaded.get("size_vram", 0)
    if vram <= 0:
        raise RuntimeError(f"Ollama loaded {model_name} on CPU only")
    print(f"Ollama GPU check: {model_name}, {vram:,} of {loaded['size']:,} bytes in GPU memory")


def eval(trajectory: Trajectory, prediction: FailureAttributionOutput, index: int):
    missing_labels = []
    if trajectory.mistake_step is None or str(trajectory.mistake_step).strip().lower() in {"", "none"}:
        missing_labels.append("mistake_step")

    if not trajectory.mistake_agent:
        missing_labels.append("mistake_agent")

    if missing_labels:
        MISSING_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with MISSING_LABELS_PATH.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(
                    {
                        "index": index,
                        "dataset": trajectory.dataset,
                        "reason": f"Cannot evaluate: missing {', '.join(missing_labels)}",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        return {"step_accuracy": 1, "agent_accuracy": 1}

    step_match = re.fullmatch(r"(?:step\s+)?(\d+)", str(trajectory.mistake_step).strip(), re.IGNORECASE)
    if step_match is None:
        raise ValueError(f"Invalid ground-truth step: {trajectory.mistake_step!r}")

    ground_truth_step = int(step_match.group(1))
    if prediction.pred_step_index == -1:
        return {"step_accuracy": 0, "agent_accuracy": 0}
    if not 1 <= prediction.pred_step_index <= len(trajectory.behaviors):
        raise ValueError(f"Invalid predicted index: {prediction.pred_step_index}")

    behavior = trajectory.behaviors[prediction.pred_step_index - 1]
    pred_agent_name = behavior.agent_name or behavior.role

    def normalize_agent(name: str | None) -> str:
        if name is None:
            return ""
        name = re.sub(r"\s*\([^)]*\)\s*$", "", name.strip())
        return " ".join(name.casefold().split())

    normalized_pred_agent = normalize_agent(pred_agent_name)
    return {
        "step_accuracy": int(behavior.step_index == ground_truth_step),
        "agent_accuracy": int(
            bool(normalized_pred_agent)
            and normalized_pred_agent == normalize_agent(trajectory.mistake_agent)
        ),
    }

def _step_by_step_context_type(slicing_class) -> str:
    if slicing_class is None:
        return "past"
    if issubclass(slicing_class, FixedStepSlicing):
        return getattr(slicing_class, "context_direction", "centered")
    return "semantic"

def _slice_ranges(method, trajectory: Trajectory) -> list[list[int]]:
    """Convert actual slices to zero-based, half-open ranges."""
    slices = getattr(method, "last_slices", None)
    if slices is None:
        return []
    positions = {
        id(behavior): position
        for position, behavior in enumerate(trajectory.behaviors)
    }
    ranges = []
    for current_slice in slices:
        if not current_slice:
            continue
        indices = [positions[id(behavior)] for behavior in current_slice]
        ranges.append([min(indices), max(indices) + 1])
    return ranges

def _write_json_atomic(path: Path, value: dict) -> None:
    """Persist one JSON checkpoint without leaving a half-written result file."""
    temporary_path = path.with_name(f".{path.name}.tmp")
    temporary_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def main() -> None:
    args = parse_args()
    run_experiment(args.model, args.url, dryrun=args.dryrun)


def run_experiment(model_name: str, url: str, *, openai_api: bool = False, dryrun: bool = False) -> None:
    context_length = None if openai_api else DEFAULT_CONTEXT_LENGTHS.get(model_name, 32768)
    model_dir = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-.")
    if not model_dir:
        raise ValueError("Model tag cannot be converted to an output directory")
    if openai_api:
        endpoint_id = hashlib.sha256(url.rstrip("/").encode()).hexdigest()[:12]
        model_dir = f"openai-{model_dir}-{endpoint_id}"
    results_dir = (
        PROJECT_ROOT / "outputs" / "experiments" / "e001_latency_accuracy_tradeoff"
        / model_dir / "predictions"
    )
    index_path = results_dir / "index.json"

    if not index_path.is_file() and any(results_dir.glob("*.json")):
        raise FileNotFoundError(f"Missing checkpoint index {index_path}; existing result files need their index")
    print("Reading datasets and checkpoints...", flush=True)
    samples = load_samples()
    fingerprints = {key: trajectory_fingerprint(trajectory) for _, _, trajectory, key in samples}
    legacy_samples = load_slice_cache("c99_bow_rank5_min3", {"tokenizer": "bow", "rank_window": 5, "min_slice_steps": 3})
    manifest = read_json(index_path, {"version": 1, "configs": {}})
    if not isinstance(manifest.get("configs"), dict):
        raise ValueError(f"Invalid config manifest: {index_path}")
    configs = run_configs(model_name, openai_api=openai_api)
    previous = {}
    if openai_api and model_name in GPT_4O_MINI_MODELS:
        previous = json.loads((PROJECT_ROOT / "data/gpt-4o-mini-2024-07-18.json").read_text(encoding="utf-8"))
    for name, _, params, attribution, _ in configs:
        entry = manifest["configs"].get(f"{name}__{attribution}")
        if entry is None:
            continue
        validate_checkpoint_config(entry, {
            "model": model_name, "slicing": name, "slicing_parameters": params, "attribution": attribution,
        }, index_path)
        if not (results_dir / entry["file"]).is_file():
            raise FileNotFoundError(
                f"Missing result file {results_dir / entry['file']}; checkpoint is incomplete"
            )
    if not dryrun:
        results_dir.mkdir(parents=True, exist_ok=True)
        if sys.platform != "win32":
            import fcntl

            lock_file = (results_dir / ".runner.lock").open("a+")
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another runner is writing to {results_dir}") from error
        if not openai_api:
            check_gpu(model_name, url, context_length)
            configure_ollama(url, context_length)
    failed_samples = 0
    total_pending = 0

    for slicing_name, slicing_class, params, attribution_name, method_class in configs:
        config_id = f"{slicing_name}__{attribution_name}"
        config_entry = manifest["configs"].setdefault(
            config_id,
            {
                "file": f"{config_id}.json",
                "slicing": slicing_name,
                "slicing_parameters": params,
                "attribution": attribution_name,
                "model": model_name,
            },
        )
        if attribution_name == "step_by_step":
            config_entry["context_direction"] = _step_by_step_context_type(slicing_class)
        result_path = results_dir / config_entry["file"]
        result = read_json(result_path, {"config": config_entry, "samples": {}})
        if not isinstance(result.get("config"), dict) or not isinstance(result.get("samples"), dict):
            raise ValueError(f"Invalid result checkpoint: {result_path}")
        validate_checkpoint_config(result["config"], config_entry, result_path)
        for key, saved in previous.get(config_id, {}).items():
            if saved["trajectory_sha256"] == fingerprints.get(key):
                result["samples"].setdefault(key, saved)

        pending = []
        for source_name, index, trajectory, sample_key in samples:
            if sample_key not in result["samples"] and sample_key.replace("/", "\\") in result["samples"]:
                sample_key = sample_key.replace("/", "\\")
            fingerprint = fingerprints[sample_key.replace("\\", "/")]
            legacy = legacy_samples.get(sample_key.replace("\\", "/"), {})
            legacy_fingerprint = legacy.get("trajectory_sha256") if isinstance(legacy, dict) else None
            if should_run(result["samples"].get(sample_key), context_length, fingerprint, legacy_fingerprint):
                pending.append((source_name, index, trajectory, sample_key))
        total_pending += len(pending)
        cached_ranges = {}
        if attribution_name == "all_at_once" and slicing_class in (C99Slice, TextTilingSlice):
            slice_cache = load_slice_cache(slicing_name, params)
            for _, _, trajectory, sample_key in pending:
                ranges = cached_slice_ranges(slice_cache, sample_key, trajectory, bool(params.get("extra_context")))
                if ranges is not None:
                    cached_ranges[sample_key] = ranges
        if dryrun:
            print(f"{config_id}: {len(samples) - len(pending)} already done, {len(pending)} pending, {len(cached_ranges)} slices cached", flush=True)
            continue
        if not pending:
            failed_samples += sum(sample.get("status") == "failed" for sample in result["samples"].values())
            print(f"{config_id}: {len(samples)}/{len(samples)} done, 0 pending", flush=True)
            continue

        config_entry["context_length"] = context_length
        result["config"]["context_length"] = context_length
        _write_json_atomic(result_path, result)
        _write_json_atomic(index_path, manifest)

        slicing_params = params.copy()
        if slicing_params.get("tokenizer") == "bow":
            slicing_params["tokenizer"] = BOW()
        method = method_class(
            model_name=model_name,
            slicing_method=slicing_class(**slicing_params) if slicing_class else None,
        )
        already_done = len(samples) - len(pending)
        print(f"{config_id}: {already_done}/{len(samples)} done, {len(pending)} pending", flush=True)
        for position, (source_name, index, trajectory, sample_key) in enumerate(pending, start=already_done + 1):
            print(f"{config_id}: starting {position}/{len(samples)} {sample_key}", flush=True)
            started_at = time.monotonic()
            sample = {
                "source": source_name, "index": index, "context_length": context_length,
                "trajectory_sha256": fingerprints[sample_key.replace("\\", "/")],
            }
            try:
                if attribution_name == "all_at_once":
                    sample["slice_cache_used"] = sample_key in cached_ranges
                    prediction = method.predict(trajectory, precomputed_slice_ranges=cached_ranges.get(sample_key))
                else:
                    prediction = method.predict(trajectory)
                sample["prediction"] = prediction.model_dump()
                sample["metrics"] = eval(trajectory, prediction, index)
                sample["status"] = "complete"
            except Exception as error:  # Isolate and save each sample failure.
                error_info = {"type": type(error).__name__, "message": str(error)}
                if openai_api and getattr(error, "status_code", None) in {401, 402, 403, 429}:
                    raise RuntimeError(f"API request failed (HTTP {error.status_code}), checkpoint preserved") from None
                token_limit_exceeded = getattr(error, "status_code", None) == 413 or is_token_limit_error(error_info)
                if not token_limit_exceeded and (isinstance(error, APIError) or is_service_error(error)):
                    raise RuntimeError(f"Model service failed for {model_name}, checkpoint preserved") from error
                sample["status"] = "token_limit_exceeded" if token_limit_exceeded else "failed"
                sample["prediction"] = None
                sample["metrics"] = {"step_accuracy": 0, "agent_accuracy": 0} if sample["status"] == "token_limit_exceeded" else None
                sample["error"] = error_info
            try:
                sample["slice_ranges"] = _slice_ranges(method, trajectory)
            except Exception as error:
                sample["slice_ranges"] = []
                sample["slice_ranges_error"] = {"type": type(error).__name__, "message": str(error)}
            result["samples"][sample_key] = sample
            _write_json_atomic(result_path, result)
            _write_json_atomic(index_path, manifest)
            elapsed = time.monotonic() - started_at
            print(
                f"{config_id}: {position}/{len(samples)} {sample['status']} "
                f"{sample_key} ({elapsed:.1f}s)",
                flush=True,
            )
        failed_samples += sum(sample.get("status") == "failed" for sample in result["samples"].values())
        print(f"Saved {len(pending)} samples to {result_path}")

    if dryrun:
        print(f"Total: {total_pending} pending model/config/sample runs")
        return
    if failed_samples:
        raise SystemExit(f"Finished with {failed_samples} failed samples; rerun to retry them")


if __name__ == "__main__":
    main()
