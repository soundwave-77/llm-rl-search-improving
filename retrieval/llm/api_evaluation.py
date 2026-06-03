from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from retrieval.config import APILLMConfig, GenerationConfig
from retrieval.llm.api_backend import generate_api_outputs
from retrieval.llm.evaluation import _evaluate_outputs
from retrieval.llm.prompting import build_chat_messages
from retrieval.models import QueryGroup
from retrieval.retrievers import Retriever


def evaluate_api_rewrites(
    query_groups: Sequence[QueryGroup],
    retriever: Retriever,
    api_config: APILLMConfig,
    generation: GenerationConfig,
    top_k: int | None = None,
    sampling_overrides: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    groups = list(query_groups)
    messages = [build_chat_messages(group.query, generation.system_prompt) for group in groups]
    outputs = generate_api_outputs(
        messages=messages,
        api_config=api_config,
        generation=generation,
        sampling_overrides=sampling_overrides,
    )
    return _evaluate_outputs(
        query_groups=groups,
        outputs=outputs,
        retriever=retriever,
        top_k=top_k,
        progress_desc="API retrieval evaluation",
    )
