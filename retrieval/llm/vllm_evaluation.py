from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from retrieval.config import GenerationConfig
from retrieval.llm.evaluation import _evaluate_outputs
from retrieval.llm.prompting import build_chat_messages
from retrieval.llm.vllm_backend import generate_vllm_outputs
from retrieval.models import QueryGroup
from retrieval.retrievers import Retriever


def evaluate_vllm_rewrites(
    query_groups: Sequence[QueryGroup],
    retriever: Retriever,
    model: Any,
    generation: GenerationConfig,
    top_k: int | None = None,
    sampling_overrides: Mapping[str, Any] | None = None,
    enable_thinking: bool | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    query_group_list = list(query_groups)
    messages = [build_chat_messages(group.query, generation.system_prompt) for group in query_group_list]
    outputs = generate_vllm_outputs(
        model=model,
        messages=messages,
        generation=generation,
        sampling_overrides=sampling_overrides,
        enable_thinking=enable_thinking,
    )
    return _evaluate_outputs(
        query_groups=query_group_list,
        outputs=outputs,
        retriever=retriever,
        top_k=top_k,
        progress_desc="LLM retrieval evaluation",
    )
