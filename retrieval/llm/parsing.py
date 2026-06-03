import json
import re

from retrieval.models import ParsedModelOutput

MODEL_OUTPUT_RE = re.compile(
    r"\A\s*<think>\s*(?P<think>.*?)\s*</think>\s*<answer>\s*(?P<answer>.*?)\s*</answer>\s*\Z",
    re.DOTALL | re.IGNORECASE,
)


def _json_expanded_query_value(raw_text: str) -> str | None:
    try:
        parsed = json.loads(raw_text.strip())
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and set(parsed) == {"expanded_query"}:
        value = parsed.get("expanded_query", "")
        return "" if value is None else str(value).strip()
    return None


def parse_model_output(text: str | None) -> ParsedModelOutput:
    stripped = "" if text is None else str(text).strip()
    match = MODEL_OUTPUT_RE.fullmatch(stripped)
    if match is None:
        return ParsedModelOutput(format_ok=False, expanded_query="")

    if not match.group("think").strip():
        return ParsedModelOutput(format_ok=False, expanded_query="")

    answer = match.group("answer").strip()
    expanded_query = _json_expanded_query_value(answer)
    if expanded_query is None:
        return ParsedModelOutput(format_ok=False, expanded_query="")
    return ParsedModelOutput(format_ok=True, expanded_query=expanded_query, query_json_ok=True)
