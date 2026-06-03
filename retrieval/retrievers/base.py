from collections.abc import Sequence
from typing import Protocol

from retrieval.models import ProductDocument


class Retriever(Protocol):
    default_top_k: int
    query_batch_size: int

    def build_index(self, documents: Sequence[ProductDocument], recreate: bool = False) -> None:
        ...

    def search(self, query: str, top_k: int | None = None) -> list[str]:
        ...

    def search_batch(self, queries: Sequence[str], top_k: int | None = None) -> list[list[str]]:
        ...
