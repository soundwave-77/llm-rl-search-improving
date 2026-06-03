from collections.abc import Mapping

import pandas as pd

from retrieval.config import DatasetConfig
from retrieval.models import ProductDocument, QueryGroup
from retrieval.text import normalize_query

REQUIRED_COLUMNS = frozenset({"qid", "product_id", "query", "text", "rel"})
TEXT_COLUMNS = ("qid", "query", "product_id", "text")
GAIN_BY_REL = {
    0: 0.0,
    1: 0.01,
    2: 0.1,
    3: 1.0,
}


def validate_input_frame(df: pd.DataFrame, frame_name: str) -> None:
    missing_columns = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_columns:
        raise ValueError(f"{frame_name} is missing columns: {missing_columns}")

    for column in TEXT_COLUMNS:
        if df[column].isna().any() or (df[column].astype(str).str.strip() == "").any():
            raise ValueError(f"{frame_name} contains empty {column} values")

    if not pd.api.types.is_numeric_dtype(df["rel"]):
        raise TypeError(f"{frame_name}.rel must be numeric")


def load_dataset_frames(config: DatasetConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)
    validate_input_frame(train_df, "train_df")
    validate_input_frame(test_df, "test_df")

    train_qids = set(train_df["qid"].astype(str).str.strip())
    test_qids = set(test_df["qid"].astype(str).str.strip())
    overlap = train_qids & test_qids
    if overlap:
        raise ValueError(f"qid overlap between train and test: {len(overlap)}")
    return train_df, test_df


def build_document_text(row: Mapping[str, object]) -> str:
    value = row.get("text", "")
    if value is None or pd.isna(value):
        return ""

    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return normalize_query(text)


def gain_from_rel(rel: object) -> float:
    rel_float = float(rel)
    rel_value = int(rel_float)
    if rel_float != rel_value:
        raise ValueError(f"Unknown rel value for gain mapping: {rel!r}")
    if rel_value not in GAIN_BY_REL:
        raise ValueError(f"Unknown rel value for gain mapping: {rel!r}")
    return GAIN_BY_REL[rel_value]


def build_product_catalog(train_df: pd.DataFrame, test_df: pd.DataFrame) -> list[ProductDocument]:
    product_catalog = pd.concat([train_df, test_df], ignore_index=True)

    text_by_product_id: dict[str, set[str]] = {}
    empty_product_ids: list[str] = []
    records: list[tuple[str, str]] = []

    for row in product_catalog.to_dict(orient="records"):
        product_id = str(row["product_id"])
        text = build_document_text(row)
        records.append((product_id, text))
        text_by_product_id.setdefault(product_id, set()).add(text)
        if not text:
            empty_product_ids.append(product_id)

    conflicting = [product_id for product_id, texts in text_by_product_id.items() if len(texts) > 1]
    if conflicting:
        sample = ", ".join(conflicting[:5])
        raise ValueError(
            "Product catalog contains conflicting text values for the same product_id. "
            f"Found {len(conflicting)} conflicting products; sample product_id values: {sample}"
        )

    if empty_product_ids:
        sample = ", ".join(empty_product_ids[:5])
        raise ValueError(
            "Product catalog contains documents with empty text. "
            f"Found {len(empty_product_ids)} products without indexable fields; sample product_id values: {sample}"
        )

    catalog: list[ProductDocument] = []
    seen_product_ids: set[str] = set()
    for product_id, text in records:
        if product_id in seen_product_ids:
            continue
        seen_product_ids.add(product_id)
        catalog.append(ProductDocument(product_id=product_id, text=text))

    return catalog


def build_query_groups(df: pd.DataFrame) -> list[QueryGroup]:
    query_groups: list[QueryGroup] = []
    for qid, group in df.groupby("qid", sort=True):
        product_rows = group.sort_values("rel", ascending=False).drop_duplicates("product_id")
        gain_by_product_id: dict[str, float] = {}
        label_by_product_id: dict[str, str] = {}

        for row in product_rows.itertuples(index=False):
            product_id = str(row.product_id)
            gain_by_product_id[product_id] = gain_from_rel(row.rel)
            label_by_product_id[product_id] = str(row.rel)

        queries = sorted({str(query).strip() for query in group["query"]})
        if len(queries) != 1:
            raise ValueError(f"qid={qid!r} contains multiple query values: {queries[:5]}")

        query_groups.append(
            QueryGroup(
                query=queries[0],
                source=str(qid),
                gain_by_product_id=gain_by_product_id,
                label_by_product_id=label_by_product_id,
            )
        )

    return query_groups
