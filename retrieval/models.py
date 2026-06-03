from dataclasses import dataclass


@dataclass(slots=True)
class ProductDocument:
    product_id: str
    text: str


@dataclass(slots=True)
class QueryGroup:
    query: str
    source: str
    gain_by_product_id: dict[str, float]
    label_by_product_id: dict[str, str]


@dataclass(slots=True, frozen=True)
class ParsedModelOutput:
    format_ok: bool
    expanded_query: str
    query_json_ok: bool = False

    @property
    def query(self) -> str:
        return self.expanded_query
