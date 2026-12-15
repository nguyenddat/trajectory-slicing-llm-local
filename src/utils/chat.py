"""Shared model calls and cost accounting for attribution and slicing."""

import time

from langchain_classic.output_parsers.fix import NAIVE_FIX_PROMPT
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate


def get_chat_completion(model, prompt_template, parser, prompt_params):
    instructions = parser.get_format_instructions()
    prompt = ChatPromptTemplate.from_messages([
        ("human", prompt_template + "\n{format_instructions}"),
    ]).partial(format_instructions=instructions).invoke(prompt_params.model_dump())
    cost = {"latency": 0.0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "usage_missing_calls": 0}
    for attempt in range(2):
        started = time.perf_counter()
        message = model.invoke(prompt)
        cost["latency"] += time.perf_counter() - started
        usage = message.usage_metadata or {}
        metadata = message.response_metadata or {}
        token_usage = metadata.get("token_usage") or {}
        input_tokens = usage.get("input_tokens")
        if input_tokens is None:
            input_tokens = token_usage.get("prompt_tokens", metadata.get("prompt_eval_count"))
        output_tokens = usage.get("output_tokens")
        if output_tokens is None:
            output_tokens = token_usage.get("completion_tokens", metadata.get("eval_count"))
        cached_tokens = (usage.get("input_token_details") or {}).get("cache_read")
        if cached_tokens is None:
            cached_tokens = (token_usage.get("prompt_tokens_details") or {}).get(
                "cached_tokens", metadata.get("prompt_eval_cached_count", 0)
            )
        cost["input_tokens"] += input_tokens or 0
        cost["output_tokens"] += output_tokens or 0
        cost["cached_tokens"] += cached_tokens or 0
        cost["usage_missing_calls"] += int(input_tokens is None or output_tokens is None)
        try:
            return parser.invoke(message).model_dump(), cost
        except OutputParserException as error:
            if attempt:
                raise
            prompt = NAIVE_FIX_PROMPT.invoke({
                "instructions": instructions, "completion": message.content, "error": repr(error),
            })
