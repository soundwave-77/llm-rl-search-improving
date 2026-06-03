from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from retrieval.config.core import CoreExperimentConfig, _as_mapping, _load_yaml, load_core_config

FORMAT_REWARD_METRIC = "format"
VALID_NDCG_REWARD_MODES = frozenset({"absolute", "diff"})
VALID_REWARD_METRICS = frozenset((FORMAT_REWARD_METRIC, "ndcg"))


@dataclass(slots=True, frozen=True)
class LoRAConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = ()


@dataclass(slots=True, frozen=True)
class TrackioConfig:
    project: str = "deep_retrieval"
    project_name: str | None = None
    run_name: str | None = None


@dataclass(slots=True, frozen=True)
class BestTrainRewardConfig:
    metric_name: str | None = None
    min_step: int = 0
    greater_is_better: bool = True


@dataclass(slots=True, frozen=True)
class ExperimentalConfig:
    core: CoreExperimentConfig
    reward_metrics: tuple[str, ...] = ()
    reward_weights: dict[str, float] = field(default_factory=dict)
    ndcg_reward_mode: str = "absolute"
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    trackio: TrackioConfig = field(default_factory=TrackioConfig)
    best_train_reward: BestTrainRewardConfig = field(default_factory=BestTrainRewardConfig)
    trainer_kwargs: dict[str, Any] = field(default_factory=dict)


def _raise_if_removed_keys(payload: dict[str, Any]) -> None:
    if "training" in payload:
        raise ValueError("Legacy 'training' section is no longer supported; move training keys to top level.")
    if "use_qlora" in payload:
        raise ValueError("Unsupported key 'use_qlora'. QLoRA support was removed from the experimental runner.")


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _load_reward_metrics(payload: dict[str, Any]) -> tuple[str, ...]:
    reward_metrics = payload.get("reward_metrics", ())
    if not isinstance(reward_metrics, (list, tuple)):
        raise TypeError(f"Expected sequence for 'reward_metrics', got {type(reward_metrics).__name__}")
    metrics = tuple(str(name) for name in reward_metrics)
    unknown = sorted(set(metrics) - VALID_REWARD_METRICS)
    if unknown:
        raise ValueError(f"Unknown reward_metrics values: {unknown}")
    return metrics


def _load_reward_weights(payload: dict[str, Any], reward_metrics: tuple[str, ...]) -> dict[str, float]:
    reward_weights = _as_mapping(payload.get("reward_weights"), "reward_weights")
    weights = {str(name): float(weight) for name, weight in reward_weights.items()}
    unknown = sorted(set(weights) - set(reward_metrics))
    if unknown:
        raise ValueError(f"Unknown reward_weights keys: {unknown}")
    return weights


def _load_ndcg_reward_mode(payload: dict[str, Any]) -> str:
    mode = str(payload.get("ndcg_reward_mode", "absolute"))
    if mode not in VALID_NDCG_REWARD_MODES:
        raise ValueError(f"Unknown ndcg_reward_mode: {mode!r}")
    return mode


def _load_lora(payload: dict[str, Any]) -> LoRAConfig:
    lora = _as_mapping(payload.get("lora"), "lora")
    return LoRAConfig(
        rank=int(lora.get("rank", 16)),
        alpha=int(lora.get("alpha", 32)),
        dropout=float(lora.get("dropout", 0.05)),
        target_modules=tuple(str(module) for module in lora.get("target_modules", ())),
    )


def _load_trackio(payload: dict[str, Any]) -> TrackioConfig:
    trackio = _as_mapping(payload.get("trackio"), "trackio")
    return TrackioConfig(
        project=str(trackio.get("project", "deep_retrieval")),
        project_name=_optional_str(trackio.get("project_name")),
        run_name=_optional_str(trackio.get("run_name")),
    )


def _load_best_train_reward(payload: dict[str, Any]) -> BestTrainRewardConfig:
    best_train_reward = _as_mapping(payload.get("best_train_reward"), "best_train_reward")
    return BestTrainRewardConfig(
        metric_name=_optional_str(best_train_reward.get("metric_name")),
        min_step=int(best_train_reward.get("min_step", 0)),
        greater_is_better=bool(best_train_reward.get("greater_is_better", True)),
    )


def load_experimental_config(path: str | Path) -> ExperimentalConfig:
    config_path = Path(path).expanduser().resolve()
    payload = _load_yaml(config_path)
    _raise_if_removed_keys(payload)

    trainer_kwargs = _as_mapping(payload.get("trainer_kwargs"), "trainer_kwargs")

    reward_metrics = _load_reward_metrics(payload)

    return ExperimentalConfig(
        core=load_core_config(config_path),
        reward_metrics=reward_metrics,
        reward_weights=_load_reward_weights(payload, reward_metrics),
        ndcg_reward_mode=_load_ndcg_reward_mode(payload),
        lora=_load_lora(payload),
        trackio=_load_trackio(payload),
        best_train_reward=_load_best_train_reward(payload),
        trainer_kwargs=dict(trainer_kwargs),
    )
