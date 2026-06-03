import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import bm25s
from bm25s.tokenization import Tokenized

from retrieval.config import CoreExperimentConfig
from retrieval.models import ProductDocument
from retrieval.text import normalize_for_search

PRODUCT_IDS_FILENAME = "product_ids.json"
DOCUMENTS_FILENAME = "documents.json"


class BM25Retriever:
    def __init__(self, index_dir: str | Path, default_top_k: int = 10, query_batch_size: int = 128) -> None:
        self.index_dir = Path(index_dir)
        self.default_top_k = default_top_k
        self.query_batch_size = query_batch_size
        self._retriever: Any | None = None
        self._product_ids: list[str] = []
        self._documents_by_id: dict[str, ProductDocument] = {}

    def build_index(self, documents: Sequence[ProductDocument], recreate: bool = False) -> None:
        if not documents:
            raise ValueError("documents are empty")

        records = _document_records(documents)
        if self.index_dir.exists():
            should_recreate = recreate or not self._stored_documents_match(records)
            if should_recreate:
                self._clear_loaded_state()
                shutil.rmtree(self.index_dir)
            else:
                self._load_index()
                return

        product_ids = [str(record["product_id"]) for record in records]
        texts = [str(record["text"]) for record in records]

        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(texts))

        self.index_dir.mkdir(parents=True, exist_ok=True)
        retriever.save(str(self.index_dir))
        (self.index_dir / PRODUCT_IDS_FILENAME).write_text(json.dumps(product_ids, ensure_ascii=True), encoding="utf-8")
        (self.index_dir / DOCUMENTS_FILENAME).write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

        self._retriever = retriever
        self._product_ids = product_ids
        self._documents_by_id = {
            product_id: ProductDocument(product_id=product_id, text=text)
            for product_id, text in zip(product_ids, texts, strict=True)
        }

    def search(self, query: str, top_k: int | None = None) -> list[str]:
        return [product_id for product_id, _ in self.search_with_scores(query, top_k)]

    def search_documents(self, query: str, top_k: int | None = None) -> list[ProductDocument]:
        return [document for document, _ in self.search_documents_with_scores(query, top_k)]

    def search_with_scores(self, query: str, top_k: int | None = None) -> list[tuple[str, float]]:
        normalized_query = normalize_for_search(query)
        if not normalized_query:
            return []

        self._ensure_loaded()
        tokenized = bm25s.tokenize([normalized_query], show_progress=False)
        if not tokenized.ids[0]:
            return []

        rows, scores = self._retriever.retrieve(tokenized, k=self._resolve_top_k(top_k))
        return self._resolve_hits(rows[0], scores[0])

    def search_documents_with_scores(self, query: str, top_k: int | None = None) -> list[tuple[ProductDocument, float]]:
        return [(self.get_document(product_id), score) for product_id, score in self.search_with_scores(query, top_k)]

    def get_document(self, product_id: str) -> ProductDocument:
        self._ensure_loaded()
        document = self._documents_by_id.get(str(product_id))
        if document is None:
            raise KeyError(f"Unknown product_id: {product_id}")
        return document

    def get_documents(self, product_ids: Sequence[str]) -> list[ProductDocument]:
        return [self.get_document(product_id) for product_id in product_ids]

    def search_batch(self, queries: Sequence[str], top_k: int | None = None) -> list[list[str]]:
        return [[product_id for product_id, _ in hits] for hits in self.search_batch_with_scores(queries, top_k)]

    def search_batch_with_scores(self, queries: Sequence[str], top_k: int | None = None) -> list[list[tuple[str, float]]]:
        query_list = list(queries)
        if not query_list:
            return []

        self._ensure_loaded()
        normalized_queries = [normalize_for_search(query) for query in query_list]
        results: list[list[tuple[str, float]]] = [[] for _ in normalized_queries]
        tokenized = bm25s.tokenize(normalized_queries, show_progress=False)

        populated = [(index, ids) for index, ids in enumerate(tokenized.ids) if ids]
        if not populated:
            return results

        positions = [index for index, _ in populated]
        populated_tokenized = Tokenized(ids=[ids for _, ids in populated], vocab=tokenized.vocab)
        rows, scores = self._retriever.retrieve(populated_tokenized, k=self._resolve_top_k(top_k))

        for result_index, row, score_row in zip(positions, rows, scores, strict=True):
            results[result_index] = self._resolve_hits(row, score_row)
        return results

    def _resolve_top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self.default_top_k
        return top_k

    def _ensure_loaded(self) -> None:
        if self._retriever is not None and self._product_ids:
            return
        if not self.index_dir.exists():
            raise RuntimeError(f"BM25 index is missing at {self.index_dir}. Run build_index(...) first.")
        try:
            self._load_index()
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f"BM25 index at {self.index_dir} is invalid or incomplete. Rebuild it with recreate=True."
            ) from exc

    def _load_index(self) -> None:
        self._retriever = bm25s.BM25.load(str(self.index_dir), load_corpus=False, mmap=True)
        self._product_ids = [
            str(product_id)
            for product_id in json.loads((self.index_dir / PRODUCT_IDS_FILENAME).read_text(encoding="utf-8"))
        ]

        documents = json.loads((self.index_dir / DOCUMENTS_FILENAME).read_text(encoding="utf-8"))
        self._documents_by_id = {
            str(document["product_id"]): ProductDocument(
                product_id=str(document["product_id"]),
                text=str(document["text"]),
            )
            for document in documents
        }

    def _stored_documents_match(self, records: list[dict[str, str]]) -> bool:
        documents_path = self.index_dir / DOCUMENTS_FILENAME
        if not documents_path.exists():
            return False
        try:
            saved_records = json.loads(documents_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False
        return saved_records == records

    def _clear_loaded_state(self) -> None:
        self._retriever = None
        self._product_ids = []
        self._documents_by_id = {}

    def _resolve_hits(self, row: Any, score_row: Any) -> list[tuple[str, float]]:
        indexes = row.tolist() if hasattr(row, "tolist") else list(row)
        scores = score_row.tolist() if hasattr(score_row, "tolist") else list(score_row)

        hits: list[tuple[str, float]] = []
        for index, score in zip(indexes, scores, strict=True):
            if index is None or score is None:
                continue
            if isinstance(index, float) and math.isnan(index):
                continue
            if isinstance(score, float) and math.isnan(score):
                continue
            doc_index = int(index)
            if 0 <= doc_index < len(self._product_ids):
                hits.append((self._product_ids[doc_index], float(score)))
        return hits


def create_bm25_retriever(config: CoreExperimentConfig) -> BM25Retriever:
    return BM25Retriever(
        index_dir=config.artifacts.bm25_index_dir,
        default_top_k=config.retrieval.top_k,
        query_batch_size=config.retrieval.query_batch_size,
    )


def _document_records(documents: Sequence[ProductDocument]) -> list[dict[str, str]]:
    return [
        {"product_id": str(doc.product_id), "text": normalize_for_search(doc.text)}
        for doc in documents
    ]
