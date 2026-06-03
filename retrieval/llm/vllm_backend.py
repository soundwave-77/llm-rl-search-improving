from collections.abc import Mapping, Sequence
from typing import Any

import torch
from vllm import LLM, SamplingParams

from retrieval.config import GenerationConfig, LLMConfig


def build_vllm_model(config: LLMConfig, extra_kwargs: Mapping[str, Any] | None = None) -> Any:
    if not torch.cuda.is_available():
        raise RuntimeError("vLLM requires CUDA. Use a CUDA-enabled server to build the model.")

    llm_kwargs: dict[str, Any] = {
        "model": config.model_name,
        "dtype": config.resolved_dtype,
    }
    if config.max_model_len is not None:
        llm_kwargs["max_model_len"] = config.max_model_len
    if config.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = config.max_num_seqs
    if config.gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = config.gpu_memory_utilization
    if extra_kwargs:
        llm_kwargs.update(dict(extra_kwargs))
    return LLM(**llm_kwargs)


def generate_vllm_outputs(
    model: Any,
    messages: Sequence[list[dict[str, str]]],
    generation: GenerationConfig,
    sampling_overrides: Mapping[str, Any] | None = None,
    enable_thinking: bool | None = None,
    lora_request: Any | None = None,
) -> list[str]:
    sampling_options = generation.sampling.as_dict()
    if sampling_overrides:
        sampling_options.update(dict(sampling_overrides))

    generate_kwargs: dict[str, Any] = {
        "sampling_params": SamplingParams(
            max_tokens=generation.max_completion_tokens,
            skip_special_tokens=True,
            **sampling_options,
        ),
        "use_tqdm": True,
    }
    resolved_enable_thinking = generation.enable_thinking if enable_thinking is None else enable_thinking
    if resolved_enable_thinking is not None:
        generate_kwargs["chat_template_kwargs"] = {"enable_thinking": resolved_enable_thinking}
    if lora_request is not None:
        generate_kwargs["lora_request"] = lora_request

    outputs = model.chat(list(messages), **generate_kwargs)
    return [(output.outputs[0].text if output.outputs else "").strip() for output in outputs]
