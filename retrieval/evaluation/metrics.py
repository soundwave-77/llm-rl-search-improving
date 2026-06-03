from sklearn.metrics import ndcg_score

METRIC_COLUMNS = ("ndcg", "recall", "average_precision")
RELEVANT_LABELS = frozenset({"E", "S"})
ESSENTIAL_LABEL = "E"
ESSENTIAL_REL = 3.0
MIN_RELEVANT_REL = 2.0


def zero_metrics() -> dict[str, float]:
    return {name: 0.0 for name in METRIC_COLUMNS}


def _unique_top_k(retrieved_ids: list[str], top_k: int) -> list[str]:
    if top_k <= 0:
        return []

    ranked_ids: list[str] = []
    seen_ids: set[str] = set()
    for product_id in retrieved_ids:
        if product_id in seen_ids:
            continue
        ranked_ids.append(product_id)
        seen_ids.add(product_id)
        if len(ranked_ids) == top_k:
            break
    return ranked_ids


def _numeric_label(label: object) -> float | None:
    if isinstance(label, str):
        normalized = label.strip()
        try:
            return float(normalized)
        except ValueError:
            return None

    try:
        return float(label)
    except (TypeError, ValueError):
        return None


def is_relevant_label(label: object) -> bool:
    if isinstance(label, str) and label.strip() in RELEVANT_LABELS:
        return True

    value = _numeric_label(label)
    return value is not None and value >= MIN_RELEVANT_REL


def is_essential_label(label: object) -> bool:
    if isinstance(label, str) and label.strip() == ESSENTIAL_LABEL:
        return True

    value = _numeric_label(label)
    return value is not None and value == ESSENTIAL_REL


def _relevant_product_ids(label_map: dict[str, str]) -> set[str]:
    return {product_id for product_id, label in label_map.items() if is_relevant_label(label)}


def compute_recall_at_k(retrieved_ids: list[str], label_map: dict[str, str], top_k: int) -> float:
    relevant_ids = _relevant_product_ids(label_map)
    if not relevant_ids:
        return 0.0
    return len(relevant_ids.intersection(_unique_top_k(retrieved_ids, top_k))) / len(relevant_ids)


def compute_ndcg_at_k(retrieved_ids: list[str], gain_map: dict[str, float], top_k: int) -> float:
    if top_k <= 0 or not gain_map:
        return 0.0

    ranked_ids = _unique_top_k(retrieved_ids, top_k)
    seen_ids = set(ranked_ids)

    gains = [gain_map.get(product_id, 0.0) for product_id in ranked_ids]
    gains.extend([0.0] * (top_k - len(gains)))
    gains.extend(gain for product_id, gain in gain_map.items() if product_id not in seen_ids)

    if max(gains, default=0.0) <= 0.0:
        return 0.0

    y_true = [gains]
    y_score = [[float(len(gains) - index) for index in range(len(gains))]]
    return float(ndcg_score(y_true, y_score, k=top_k, ignore_ties=True))


def compute_average_precision_at_k(retrieved_ids: list[str], label_map: dict[str, str], top_k: int) -> float:
    if top_k <= 0:
        return 0.0

    relevant_ids = _relevant_product_ids(label_map)
    if not relevant_ids:
        return 0.0

    relevant_hits = 0
    precision_sum = 0.0
    for rank, product_id in enumerate(_unique_top_k(retrieved_ids, top_k), start=1):
        if product_id in relevant_ids:
            relevant_hits += 1
            precision_sum += relevant_hits / rank

    return precision_sum / len(relevant_ids)


def compute_metrics(
    retrieved_ids: list[str],
    gain_map: dict[str, float],
    label_map: dict[str, str],
    top_k: int,
) -> dict[str, float]:
    return {
        "ndcg": compute_ndcg_at_k(retrieved_ids, gain_map, top_k),
        "recall": compute_recall_at_k(retrieved_ids, label_map, top_k),
        "average_precision": compute_average_precision_at_k(retrieved_ids, label_map, top_k),
    }
