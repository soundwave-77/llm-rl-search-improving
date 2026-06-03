from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_SYSTEM_PROMPT = """
Following is a product search query. Please expand this query to improve BM25 retrieval performance.
Do this by anticipating similar product names or keywords that could be relevant
to the product search query.
Keep any reasoning brief so the answer is always generated.

Example:
query 'peplum top'
<answer>
{"expanded_query":"Women's Vintage Stretchy Shoulder Pad Peplum Blouse Top Women's V Neck Long Sleeve Peplum Top"}
</answer>

Output only the final answer in this exact format:
<answer>
{"expanded_query":"..."}
</answer>
""".strip()

DEFAULT_USER_PROMPT_TEMPLATE = """
query {query}
""".strip()

DTYPE_ALIASES: dict[str, str] = {"fp16": "float16", "bf16": "bfloat16"}


@dataclass(slots=True, frozen=True)
class DatasetConfig:
    train_path: Path
    test_path: Path


@dataclass(slots=True, frozen=True)
class ArtifactsConfig:
    root_dir: Path
    bm25_index_dir: Path
    results_dir: Path


@dataclass(slots=True, frozen=True)
class RetrievalConfig:
    top_k: int = 10
    query_batch_size: int = 128


@dataclass(slots=True, frozen=True)
class RuntimeConfig:
    cache_root: Path = Path("/var/local/vekirienko/.cache")


@dataclass(slots=True, frozen=True)
class LLMConfig:
    model_name: str
    dtype: str = "auto"
    max_model_len: int | None = None
    max_num_seqs: int | None = None
    gpu_memory_utilization: float | None = None
    fast_inference: bool = False

    @property
    def resolved_dtype(self) -> str:
        return DTYPE_ALIASES.get(self.dtype, self.dtype)


@dataclass(slots=True, frozen=True)
class APILLMConfig:
    model_name: str = ""
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    timeout_seconds: float = 60.0
    max_retries: int = 2


@dataclass(slots=True, frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        values: dict[str, Any] = {"temperature": self.temperature}
        if self.top_p is not None:
            values["top_p"] = self.top_p
        if self.top_k is not None:
            values["top_k"] = self.top_k
        if self.min_p is not None:
            values["min_p"] = self.min_p
        values.update(self.extra_options)
        return values


@dataclass(slots=True, frozen=True)
class GenerationConfig:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_completion_tokens: int = 1024
    enable_thinking: bool | None = None
    sampling: SamplingConfig = field(default_factory=SamplingConfig)


@dataclass(slots=True, frozen=True)
class CoreExperimentConfig:
    dataset: DatasetConfig
    artifacts: ArtifactsConfig
    retrieval: RetrievalConfig
    runtime: RuntimeConfig
    llm: LLMConfig
    training_llm: LLMConfig
    inference_llm: LLMConfig
    generation: GenerationConfig
    api_llm: APILLMConfig = field(default_factory=APILLMConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping in config file {path}, got {type(payload).__name__}")
    return payload


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path).expanduser()
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _as_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected mapping for {field_name!r}, got {type(value).__name__}")
    return value


def _build_llm_config(data: dict[str, Any]) -> LLMConfig:
    max_model_len = data.get("max_model_len")
    if max_model_len is None:
        max_model_len = data.get("max_seq_length")

    return LLMConfig(
        model_name=str(data["model_name"]),
        dtype=str(data.get("dtype", "auto")),
        max_model_len=max_model_len,
        max_num_seqs=data.get("max_num_seqs"),
        gpu_memory_utilization=data.get("gpu_memory_utilization"),
        fast_inference=bool(data.get("fast_inference", False)),
    )


def _merge_llm(base: dict[str, Any], override: dict[str, Any]) -> LLMConfig:
    merged = dict(base)
    merged.update(override)
    return _build_llm_config(merged)


def _build_sampling_config(data: dict[str, Any]) -> SamplingConfig:
    known = {"temperature", "top_p", "top_k", "min_p"}
    extra = {k: v for k, v in data.items() if k not in known}
    return SamplingConfig(
        temperature=float(data.get("temperature", 0.0)),
        top_p=data.get("top_p"),
        top_k=data.get("top_k"),
        min_p=data.get("min_p"),
        extra_options=extra,
    )


def _build_generation_config(data: dict[str, Any]) -> GenerationConfig:
    return GenerationConfig(
        system_prompt=str(data.get("system_prompt", DEFAULT_SYSTEM_PROMPT)),
        max_completion_tokens=int(data.get("max_completion_tokens", 1024)),
        enable_thinking=data.get("enable_thinking"),
        sampling=_build_sampling_config(_as_mapping(data.get("sampling"), "generation.sampling")),
    )


def _build_retrieval_config(data: dict[str, Any]) -> RetrievalConfig:
    return RetrievalConfig(
        top_k=int(data.get("top_k", 10)),
        query_batch_size=int(data.get("query_batch_size", 128)),
    )


def _build_runtime_config(data: dict[str, Any]) -> RuntimeConfig:
    default_cache_root = RuntimeConfig().cache_root
    return RuntimeConfig(cache_root=Path(data.get("cache_root", default_cache_root)).expanduser())


def _build_api_llm_config(data: dict[str, Any]) -> APILLMConfig:
    return APILLMConfig(
        model_name=str(data.get("model_name", "")),
        base_url=str(data.get("base_url", "https://api.openai.com/v1")),
        api_key=str(data.get("api_key", "")),
        timeout_seconds=float(data.get("timeout_seconds", 60.0)),
        max_retries=int(data.get("max_retries", 2)),
    )


def load_core_config(path: str | Path) -> CoreExperimentConfig:
    config_path = Path(path).expanduser().resolve()
    payload = _load_yaml(config_path)
    base_dir = config_path.parent

    dataset_data = _as_mapping(payload.get("dataset"), "dataset")
    artifacts_data = _as_mapping(payload.get("artifacts"), "artifacts")
    retrieval_data = _as_mapping(payload.get("retrieval"), "retrieval")
    runtime_data = _as_mapping(payload.get("runtime"), "runtime")
    llm_data = _as_mapping(payload.get("llm"), "llm")
    training_llm_data = _as_mapping(payload.get("training_llm_params"), "training_llm_params")
    inference_llm_data = _as_mapping(payload.get("inference_llm_params"), "inference_llm_params")
    generation_data = _as_mapping(payload.get("generation"), "generation")
    api_llm_data = _as_mapping(payload.get("api_llm"), "api_llm")

    dataset = DatasetConfig(
        train_path=_resolve_path(base_dir, str(dataset_data["train_path"])),
        test_path=_resolve_path(base_dir, str(dataset_data["test_path"])),
    )

    root_dir = _resolve_path(base_dir, str(artifacts_data.get("root_dir", "artifacts")))
    artifacts = ArtifactsConfig(
        root_dir=root_dir,
        bm25_index_dir=_resolve_path(
            base_dir,
            str(artifacts_data.get("bm25_index_dir", root_dir / "indexes" / "bm25")),
        ),
        results_dir=_resolve_path(base_dir, str(artifacts_data.get("results_dir", root_dir / "results"))),
    )

    llm = _build_llm_config(llm_data)

    return CoreExperimentConfig(
        dataset=dataset,
        artifacts=artifacts,
        retrieval=_build_retrieval_config(retrieval_data),
        runtime=_build_runtime_config(runtime_data),
        llm=llm,
        training_llm=_merge_llm(llm_data, training_llm_data),
        inference_llm=_merge_llm(llm_data, inference_llm_data),
        generation=_build_generation_config(generation_data),
        api_llm=_build_api_llm_config(api_llm_data),
    )
