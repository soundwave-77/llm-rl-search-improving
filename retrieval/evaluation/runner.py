from collections.abc import Sequence

import pandas as pd
from tqdm.auto import tqdm

from retrieval.evaluation.metrics import METRIC_COLUMNS, compute_metrics, zero_metrics
from retrieval.models import QueryGroup
from retrieval.retrievers import BM25Retriever, Retriever
from retrieval.text import normalize_for_search


def evaluate_query(
    query_text: str, query_group: QueryGroup, retriever: Retriever, top_k: int | None = None,
) -> dict[str, float]:
    k = retriever.default_top_k if top_k is None else top_k
    retrieved = retriever.search(normalize_for_search(query_text), k)
    return compute_metrics(retrieved, query_group.gain_by_product_id, query_group.label_by_product_id, k)


def compute_bm25_score_reward(
    query_text: str,
    query_group: QueryGroup,
    retriever: BM25Retriever,
    top_k: int | None = None,
) -> float:
    k = retriever.default_top_k if top_k is None else top_k
    hits = retriever.search_with_scores(normalize_for_search(query_text), k)
    max_gain = max(query_group.gain_by_product_id.values(), default=0.0)
    if not hits or max_gain <= 0.0:
        return 0.0

    total_score = 0.0
    relevant_score = 0.0
    for product_id, score in hits:
        clipped = max(float(score), 0.0)
        if clipped <= 0.0:
            continue
        total_score += clipped
        relevant_score += clipped * max(query_group.gain_by_product_id.get(product_id, 0.0), 0.0) / max_gain

    return relevant_score / total_score if total_score > 0.0 else 0.0


def evaluate_query_groups(
    query_groups: Sequence[QueryGroup],
    retriever: Retriever,
    top_k: int | None = None,
    query_texts: Sequence[str] | None = None,
    show_progress: bool = True,
    progress_desc: str = "Evaluate retrieval",
) -> tuple[pd.DataFrame, dict[str, float]]:
    groups = list(query_groups)
    if not groups:
        return pd.DataFrame(), zero_metrics()

    queries = [g.query for g in groups] if query_texts is None else list(query_texts)
    if len(queries) != len(groups):
        raise ValueError("query_texts length must match query_groups length")
    normalized_queries = [normalize_for_search(query) for query in queries]

    k = retriever.default_top_k if top_k is None else top_k
    batch_size = max(1, retriever.query_batch_size)
    batch_starts = range(0, len(groups), batch_size)
    if show_progress:
        total = (len(groups) + batch_size - 1) // batch_size
        batch_starts = tqdm(batch_starts, total=total, desc=progress_desc)

    records: list[dict[str, object]] = []
    for start in batch_starts:
        end = min(start + batch_size, len(groups))
        batch_queries = normalized_queries[start:end]
        for offset, retrieved in enumerate(retriever.search_batch(batch_queries, k)):
            group = groups[start + offset]
            records.append({
                "query": group.query,
                "source": group.source,
                "input_query": batch_queries[offset],
                **compute_metrics(retrieved, group.gain_by_product_id, group.label_by_product_id, k),
            })

    details_df = pd.DataFrame.from_records(records)
    summary = zero_metrics() if details_df.empty else details_df[list(METRIC_COLUMNS)].mean().to_dict()
    return details_df, summary
