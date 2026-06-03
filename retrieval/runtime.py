import os
from pathlib import Path

DEFAULT_CACHE_ROOT = Path("/var/local/vekirienko/.cache")


def configure_runtime_environment(cache_root: str | Path = DEFAULT_CACHE_ROOT) -> dict[str, str]:
    resolved_root = Path(cache_root)
    hf_home = resolved_root / "hf"
    vllm_home = resolved_root / "vllm"
    cache_dirs = {
        "HF_HOME": hf_home,
        "HF_HUB_CACHE": hf_home / "hub",
        "SENTENCE_TRANSFORMERS_HOME": resolved_root / "sentence_transformers",
        "FASTEMBED_CACHE_PATH": resolved_root / "fastembed",
        "VLLM_CACHE_ROOT": vllm_home,
        "VLLM_ASSETS_CACHE": vllm_home / "assets",
        "VLLM_XLA_CACHE_PATH": vllm_home / "xla_cache",
    }

    for env_name, directory in cache_dirs.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(env_name, str(directory))

    return {env_name: str(directory) for env_name, directory in cache_dirs.items()}
