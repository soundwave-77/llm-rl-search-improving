import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unsloth import FastLanguageModel

import torch
from datasets import Dataset
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from trl import GRPOConfig, GRPOTrainer

from retrieval.config.experimental import (
    FORMAT_REWARD_METRIC,
    ExperimentalConfig,
    load_experimental_config,
)
from retrieval.data import build_product_catalog, build_query_groups, load_dataset_frames
from retrieval.evaluation.metrics import compute_metrics
from retrieval.llm.parsing import parse_model_output
from retrieval.llm.prompting import build_chat_messages
from retrieval.models import QueryGroup
from retrieval.retrievers.bm25 import create_bm25_retriever
from retrieval.text import build_expanded_search_query, normalize_for_search

TRAIN_VAL_SPLIT_SEED = 42
DEFAULT_MAX_SEQ_LENGTH = 2048


class SaveBestTrainRewardCallback(TrainerCallback):
    def __init__(
        self,
        metric_name: str = "reward",
        greater_is_better: bool = True,
        min_step: int = 0,
    ) -> None:
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.min_step = min_step
        self.best: float | None = None

    def _is_better(self, value: float) -> bool:
        if self.best is None:
            return True
        if self.greater_is_better:
            return value > self.best
        return value < self.best

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        logs = logs or {}
        if self.metric_name not in logs or state.global_step < self.min_step:
            return control

        value = float(logs[self.metric_name])
        if not math.isfinite(value) or not self._is_better(value):
            return control

        self.best = value
        checkpoint_dir = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
        state.best_metric = value
        state.best_model_checkpoint = checkpoint_dir
        control.should_save = True

        if getattr(state, "is_world_process_zero", False):
            print(f"\nNew best train {self.metric_name}: {value:.6f} at step {state.global_step}")

        return control


@dataclass(slots=True)
class TrainingRunResult:
    config: ExperimentalConfig
    trainer_config: Any
    trainer: Any
    train_result: Any
    model: Any
    tokenizer: Any
    retriever: Any
    train_dataset: Any
    eval_dataset: Any
    train_groups: list[QueryGroup]
    test_groups: list[QueryGroup]


def _build_training_dataset(query_groups: list[QueryGroup], system_prompt: str) -> Any:
    return Dataset.from_list(
        [
            {
                "prompt": build_chat_messages(group.query, system_prompt=system_prompt),
                "anchor_query": group.query,
                "anchor_source": group.source,
            }
            for group in query_groups
        ]
    )


def _resolve_training_seed(config: ExperimentalConfig) -> int:
    return int(config.trainer_kwargs.get("seed", TRAIN_VAL_SPLIT_SEED))


def _build_trainer_kwargs(config: ExperimentalConfig) -> dict[str, Any]:
    trainer_kwargs = dict(config.trainer_kwargs)
    sampling = config.core.generation.sampling.as_dict()
    for key, value in sampling.items():
        trainer_kwargs.setdefault(key, value)
    return trainer_kwargs


def _build_best_train_reward_callback(config: ExperimentalConfig) -> SaveBestTrainRewardCallback | None:
    if config.best_train_reward.metric_name is None:
        return None
    return SaveBestTrainRewardCallback(
        metric_name=config.best_train_reward.metric_name,
        greater_is_better=config.best_train_reward.greater_is_better,
        min_step=config.best_train_reward.min_step,
    )


def _build_reward_weights(config: ExperimentalConfig) -> list[float] | None:
    if not config.reward_weights:
        return None
    return [config.reward_weights.get(metric_name, 1.0) for metric_name in config.reward_metrics]


def _report_targets_include_trackio(report_to: Any) -> bool:
    if report_to is None:
        return False
    if isinstance(report_to, str):
        return "trackio" in {part.strip().lower() for part in report_to.split(",")}
    if isinstance(report_to, (list, tuple, set)):
        return any(str(item).strip().lower() == "trackio" for item in report_to)
    return False


def _slugify_for_run_name(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "run"


def _default_trackio_run_name(config: ExperimentalConfig) -> str:
    loss_type = _slugify_for_run_name(str(config.trainer_kwargs.get("loss_type", "default")))
    importance_sampling = _slugify_for_run_name(str(config.trainer_kwargs.get("importance_sampling_level", "default")))
    lora_suffix = f"lora-rank-{config.lora.rank}"
    modules_suffix = "-".join(
        _slugify_for_run_name(module.removesuffix("_proj")) for module in config.lora.target_modules
    ) or "none"
    metrics_suffix = "-".join(_slugify_for_run_name(metric) for metric in config.reward_metrics) or "none"
    ndcg_suffix = config.ndcg_reward_mode if "ndcg" in config.reward_metrics else "na"
    return f"esci-{loss_type}-{importance_sampling}-{lora_suffix}-{modules_suffix}-{metrics_suffix}-{ndcg_suffix}"


def _append_run_name_to_trainer_dirs(trainer_kwargs: dict[str, Any], run_name: str) -> None:
    for key in ("output_dir", "logging_dir"):
        path = trainer_kwargs.get(key)
        if path is None:
            continue
        trainer_kwargs[key] = str(Path(path) / run_name)


def _load_model(config: ExperimentalConfig) -> tuple[Any, Any]:
    seed = _resolve_training_seed(config)
    llm = config.core.training_llm
    torch_dtype = None if llm.resolved_dtype == "auto" else getattr(torch, llm.resolved_dtype)
    max_seq_length = llm.max_model_len or DEFAULT_MAX_SEQ_LENGTH
    torch.manual_seed(seed)

    model_kwargs: dict[str, Any] = {
        "model_name": llm.model_name,
        "max_seq_length": max_seq_length,
        "dtype": torch_dtype,
        "load_in_4bit": False,
        "fast_inference": llm.fast_inference,
        "max_lora_rank": config.lora.rank,
    }
    if llm.gpu_memory_utilization is not None:
        model_kwargs["gpu_memory_utilization"] = llm.gpu_memory_utilization

    model, tokenizer = FastLanguageModel.from_pretrained(**model_kwargs)
    if hasattr(model, "config"):
        model.config.use_cache = False
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gradient_checkpointing = "unsloth" if config.trainer_kwargs.get("gradient_checkpointing") else False
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora.rank,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=list(config.lora.target_modules) or None,
        bias="none",
        use_gradient_checkpointing=gradient_checkpointing,
        random_state=seed,
        max_seq_length=max_seq_length,
    )
    return model, tokenizer


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[0], dict):
        return str(completion[0].get("content", ""))
    return ""


def _matches_required_output_format(completion: Any) -> bool:
    return parse_model_output(_completion_text(completion)).query_json_ok


def _original_ndcg(
    group: QueryGroup,
    retriever: Any,
    top_k: int,
    original_ndcg_by_source: dict[str, float],
) -> float:
    baseline = original_ndcg_by_source.get(group.source)
    if baseline is None:
        metrics = compute_metrics(
            retriever.search(normalize_for_search(group.query), top_k),
            group.gain_by_product_id,
            group.label_by_product_id,
            top_k,
        )
        baseline = float(metrics["ndcg"])
        original_ndcg_by_source[group.source] = baseline
    return baseline


def _compute_metric_reward(
    metric_name: str,
    completion: Any,
    group: QueryGroup,
    retriever: Any,
    top_k: int,
    ndcg_reward_mode: str,
    original_ndcg_by_source: dict[str, float],
) -> float:
    parsed = parse_model_output(_completion_text(completion))
    if not parsed.query_json_ok:
        if metric_name == "ndcg" and ndcg_reward_mode == "diff":
            return -_original_ndcg(group, retriever, top_k, original_ndcg_by_source)
        return 0.0

    retrieval_query = build_expanded_search_query(group.query, parsed.expanded_query)
    metrics = compute_metrics(
        retriever.search(retrieval_query, top_k),
        group.gain_by_product_id,
        group.label_by_product_id,
        top_k,
    )
    reward = float(metrics[metric_name])
    if metric_name == "ndcg" and ndcg_reward_mode == "diff":
        reward -= _original_ndcg(group, retriever, top_k, original_ndcg_by_source)
    return reward


def _build_reward_functions(
    query_groups: list[QueryGroup],
    retriever: Any,
    reward_metrics: tuple[str, ...],
    top_k: int,
    ndcg_reward_mode: str = "absolute",
) -> list[Any]:
    group_by_source = {group.source: group for group in query_groups}
    original_ndcg_by_source: dict[str, float] = {}

    def reward_format(prompts: list[Any], completions: list[Any], **kwargs: Any) -> list[float]:
        return [float(_matches_required_output_format(completion)) for completion in completions]

    reward_format.__name__ = f"reward_{FORMAT_REWARD_METRIC}"

    def make_metric_reward(metric_name: str) -> Any:
        def reward_metric(
            prompts: list[Any],
            completions: list[Any],
            anchor_source: list[str],
            **kwargs: Any,
        ) -> list[float]:
            rewards: list[float] = []
            for completion, source in zip(completions, anchor_source, strict=True):
                group = group_by_source.get(source)
                if group is None:
                    rewards.append(0.0)
                    continue
                rewards.append(
                    _compute_metric_reward(
                        metric_name=metric_name,
                        completion=completion,
                        group=group,
                        retriever=retriever,
                        top_k=top_k,
                        ndcg_reward_mode=ndcg_reward_mode,
                        original_ndcg_by_source=original_ndcg_by_source,
                    )
                )
            return rewards

        reward_metric.__name__ = f"reward_{metric_name}"
        return reward_metric

    reward_funcs: list[Any] = []
    for metric_name in reward_metrics:
        if metric_name == FORMAT_REWARD_METRIC:
            reward_funcs.append(reward_format)
        else:
            reward_funcs.append(make_metric_reward(metric_name))
    return reward_funcs


def _configure_trackio_args(config: ExperimentalConfig, trainer_kwargs: dict[str, Any]) -> None:
    trackio_project = config.trackio.project
    run_name = str(trainer_kwargs.setdefault("run_name", config.trackio.run_name or _default_trackio_run_name(config)))
    _append_run_name_to_trainer_dirs(trainer_kwargs, run_name)
    trainer_kwargs.setdefault("project", trackio_project)
    trainer_kwargs.setdefault("trackio_space_id", None)
    os.environ["TRACKIO_PROJECT"] = trackio_project
    os.environ["TRACKIO_PROJECT_NAME"] = config.trackio.project_name or trackio_project
    os.environ.pop("TRACKIO_SPACE_ID", None)


def resolve_training_run_dir(config: ExperimentalConfig) -> Path:
    trainer_kwargs = _build_trainer_kwargs(config)
    base_dir = trainer_kwargs.get("output_dir") or trainer_kwargs.get("logging_dir")
    run_name = trainer_kwargs.get("run_name")

    if _report_targets_include_trackio(trainer_kwargs.get("report_to")):
        run_name = run_name or config.trackio.run_name or _default_trackio_run_name(config)

    if base_dir is None:
        return Path("runs") / str(run_name or "run")
    if run_name is None:
        return Path(base_dir)
    return Path(base_dir) / str(run_name)


def _run_policy_training(config: ExperimentalConfig, retriever: Any) -> TrainingRunResult:
    if not config.reward_metrics:
        raise ValueError("reward_metrics must not be empty")

    train_df, test_df = load_dataset_frames(config.core.dataset)
    catalog = build_product_catalog(train_df, test_df)
    train_groups = build_query_groups(train_df)
    test_groups = build_query_groups(test_df)
    retriever.build_index(catalog, recreate=False)

    train_dataset = _build_training_dataset(train_groups, config.core.generation.system_prompt)
    eval_dataset = _build_training_dataset(test_groups, config.core.generation.system_prompt)
    model, tokenizer = _load_model(config)

    reward_kwargs: dict[str, Any] = {
        "retriever": retriever,
        "reward_metrics": config.reward_metrics,
        "top_k": config.core.retrieval.top_k,
    }
    if config.ndcg_reward_mode != "absolute":
        reward_kwargs["ndcg_reward_mode"] = config.ndcg_reward_mode
    reward_funcs = _build_reward_functions([*train_groups, *test_groups], **reward_kwargs)

    trainer_kwargs = _build_trainer_kwargs(config)
    best_train_reward_callback = _build_best_train_reward_callback(config)
    if _report_targets_include_trackio(trainer_kwargs.get("report_to")):
        _configure_trackio_args(config, trainer_kwargs)
    reward_weights = _build_reward_weights(config)
    if reward_weights is not None:
        trainer_kwargs.setdefault("reward_weights", reward_weights)
    trainer_config = GRPOConfig(**trainer_kwargs)
    trainer_args = {
        "model": model,
        "reward_funcs": reward_funcs,
        "args": trainer_config,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
    }
    if best_train_reward_callback is not None:
        trainer_args["callbacks"] = [best_train_reward_callback]
    trainer = GRPOTrainer(**trainer_args)
    train_result = trainer.train()

    return TrainingRunResult(
        config=config,
        trainer_config=trainer_config,
        trainer=trainer,
        train_result=train_result,
        model=model,
        tokenizer=tokenizer,
        retriever=retriever,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        train_groups=train_groups,
        test_groups=test_groups,
    )


def run_sparse_policy_training(config_path: str | Path) -> TrainingRunResult:
    config = load_experimental_config(config_path)
    print("Config:", config)
    return _run_policy_training(config, create_bm25_retriever(config.core))
