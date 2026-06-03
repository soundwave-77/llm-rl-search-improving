import argparse
import contextlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retrieval.runtime import configure_runtime_environment  # noqa: E402

configure_runtime_environment()

from retrieval.config.experimental import load_experimental_config  # noqa: E402
from retrieval.experimental import run_sparse_policy_training  # noqa: E402
from retrieval.experimental.grpo_runner import resolve_training_run_dir  # noqa: E402

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GRPO training from a YAML config.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to training config. Defaults to {DEFAULT_CONFIG_PATH}.",
    )
    parser.add_argument(
        "--log-name",
        default="train.log",
        help="Log filename inside the run output directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.expanduser().resolve()
    config = load_experimental_config(config_path)
    run_dir = resolve_training_run_dir(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / args.log_name

    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
            print(f"Logging to: {log_path}")
            run = run_sparse_policy_training(config_path)
            print("Training result:", run.train_result)


if __name__ == "__main__":
    main()
