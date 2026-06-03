from collections.abc import Mapping, Sequence
from typing import Any

import torch

from retrieval.config import GenerationConfig


def generate_hf_outputs(
    model: Any,
    tokenizer: Any,
    messages: Sequence[list[dict[str, str]]],
    generation: GenerationConfig,
    sampling_overrides: Mapping[str, Any] | None = None,
) -> list[str]:
    template_kwargs: dict[str, Any] = {}
    if generation.enable_thinking is not None:
        template_kwargs["enable_thinking"] = generation.enable_thinking

    encoded = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        padding=True,
        truncation=True,
        **template_kwargs,
    )
    if isinstance(encoded, dict):
        model_inputs = {k: v.to(model.device) for k, v in encoded.items()}
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs.get("attention_mask")
    else:
        input_ids = encoded.to(model.device)
        attention_mask = None
        model_inputs = {"input_ids": input_ids}

    sampling = generation.sampling.as_dict()
    if sampling_overrides:
        sampling.update(dict(sampling_overrides))
    temperature = float(sampling.get("temperature", 0.0))

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": generation.max_completion_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": temperature > 0.0,
    }
    if attention_mask is not None:
        generation_kwargs["attention_mask"] = attention_mask
    if temperature > 0.0:
        generation_kwargs["temperature"] = temperature
        for key, cast in (("top_p", float), ("top_k", int), ("min_p", float)):
            if key in sampling:
                generation_kwargs[key] = cast(sampling[key])

    was_training = model.training
    model.eval()
    with torch.inference_mode():
        generated = model.generate(**model_inputs, **generation_kwargs)
    if was_training:
        model.train()

    prompt_lengths = (
        attention_mask.sum(dim=1).tolist()
        if attention_mask is not None
        else [input_ids.shape[1]] * generated.shape[0]
    )
    return [
        tokenizer.decode(generated[i, int(n):], skip_special_tokens=True).strip()
        for i, n in enumerate(prompt_lengths)
    ]
