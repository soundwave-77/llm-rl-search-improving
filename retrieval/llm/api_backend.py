from collections.abc import Mapping, Sequence
from typing import Any

from openai import OpenAI
from tqdm.auto import tqdm

from retrieval.config import APILLMConfig, GenerationConfig


def generate_api_outputs(
    messages: Sequence[list[dict[str, str]]],
    api_config: APILLMConfig,
    generation: GenerationConfig,
    sampling_overrides: Mapping[str, Any] | None = None,
    show_progress: bool = True,
) -> list[str]:
    if not api_config.model_name:
        raise ValueError("api_llm.model_name must be set")

    if not api_config.api_key:
        raise RuntimeError("api_llm.api_key must be set before running API evaluation")

    client = OpenAI(
        api_key=api_config.api_key,
        base_url=api_config.base_url,
        timeout=api_config.timeout_seconds,
        max_retries=api_config.max_retries,
    )
    sampling_options = generation.sampling.as_dict()
    if sampling_overrides:
        sampling_options.update(dict(sampling_overrides))
    sampling_options = _api_sampling_options(sampling_options)

    outputs: list[str] = []
    iterator = tqdm(list(messages), desc="API generation") if show_progress else messages
    for request_messages in iterator:
        response = client.chat.completions.create(
            model=api_config.model_name,
            messages=request_messages,
            max_completion_tokens=generation.max_completion_tokens,
            **sampling_options,
        )
        outputs.append((response.choices[0].message.content or "").strip())
    return outputs


def _api_sampling_options(options: Mapping[str, Any]) -> dict[str, Any]:
    allowed = ("temperature", "top_p", "presence_penalty", "frequency_penalty", "seed", "stop")
    return {key: options[key] for key in allowed if options.get(key) is not None}
