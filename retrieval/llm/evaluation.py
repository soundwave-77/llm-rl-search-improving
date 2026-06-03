from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from retrieval.config import GenerationConfig
from retrieval.evaluation import evaluate_query_groups
from retrieval.llm.hf_backend import generate_hf_outputs
from retrieval.llm.parsing import parse_model_output
from retrieval.llm.prompting import build_chat_messages
from retrieval.models import QueryGroup
from retrieval.retrievers import Retriever
from retrieval.text import build_expanded_search_query, strip_original_query_prefix


def _rewrite_records(
    query_groups: Sequence[QueryGroup],
    outputs: Sequence[str],
) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = []
    retrieval_queries: list[str] = []

    for group, output in zip(query_groups, outputs, strict=True):
        parsed = parse_model_output(output)
        generated_query = ""
        retrieval_query = ""
        if parsed.query_json_ok:
            generated_query = strip_original_query_prefix(group.query, parsed.expanded_query)
            retrieval_query = build_expanded_search_query(group.query, generated_query)
        retrieval_queries.append(retrieval_query)
        rows.append(
            {
                "query": group.query,
                "source": group.source,
                "model_output": output,
                "generated_query": generated_query,
                "retrieval_query": retrieval_query,
                "format_ok": parsed.format_ok,
                "query_json_ok": parsed.query_json_ok,
            }
        )
    return rows, retrieval_queries


def _result_frame(query_groups: Sequence[QueryGroup], outputs: Sequence[str]) -> pd.DataFrame:
    rows, _ = _rewrite_records(query_groups, outputs)
    return pd.DataFrame.from_records(rows)


def _evaluate_outputs(
    query_groups: Sequence[QueryGroup],
    outputs: Sequence[str],
    retriever: Retriever,
    top_k: int | None,
    progress_desc: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rows, retrieval_queries = _rewrite_records(query_groups, outputs)
    result_df = pd.DataFrame.from_records(rows)
    details_df, summary = evaluate_query_groups(
        query_groups,
        retriever=retriever,
        top_k=top_k,
        query_texts=retrieval_queries,
        progress_desc=progress_desc,
    )
    return result_df.merge(details_df, on=["query", "source"], how="left"), summary


def evaluate_hf_rewrites(
    query_groups: Sequence[QueryGroup],
    retriever: Retriever,
    model: Any,
    tokenizer: Any,
    generation: GenerationConfig,
    top_k: int | None = None,
    sampling_overrides: Mapping[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    groups = list(query_groups)
    messages = [build_chat_messages(group.query, generation.system_prompt) for group in groups]
    outputs = generate_hf_outputs(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        generation=generation,
        sampling_overrides=sampling_overrides,
    )
    return _evaluate_outputs(groups, outputs, retriever, top_k, "HF retrieval evaluation")
