"""Run attribution and slicing through an OpenAI-compatible Chat Completions API."""

import argparse

from core.chat_models import configure_openai
from core.settings import config
from run_local import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("model", nargs="?", help="Model ID accepted by the endpoint")
    model.add_argument("--model_name", "--model-name")
    parser.add_argument("--base_url", "--base-url", "--url", default="https://api.openai.com/v1")
    parser.add_argument("--api-key", help="Defaults to OPENROUTER_API_KEY for OpenRouter, otherwise OPENAI_API_KEY")
    args = parser.parse_args()
    model_name = args.model_name or args.model
    base_url = args.base_url.rstrip("/")
    openrouter = base_url == "https://openrouter.ai/api/v1"
    api_key = args.api_key or (config.openrouter_api_key if openrouter else config.openai_api_key)
    if not api_key:
        key_name = "OPENROUTER_API_KEY" if openrouter else "OPENAI_API_KEY"
        parser.error(f"Set {key_name} or pass --api-key")
    configure_openai(model_name=model_name, base_url=base_url, api_key=api_key)
    run_experiment(model_name, base_url, openai_api=True)


if __name__ == "__main__":
    main()
