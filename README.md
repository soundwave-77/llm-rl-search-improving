# retrieval-llm-rl

Research-проект для BM25 baseline, LLM query rewriting и RL-обучения LoRA-политик для улучшения retrieval.

Основной код лежит в пакете `retrieval`. Ноутбуки в `notebooks/` используются как воспроизводимые workflow поверх package API.

## Структура

- `configs/config.yaml` — единый YAML-конфиг для данных, артефактов, модели, генерации и обучения.
- `retrieval/config` — загрузка YAML в dataclass-конфиги.
- `retrieval/data` — валидация parquet-файлов, сбор каталога документов и query groups.
- `retrieval/retrievers` — BM25 retriever.
- `retrieval/evaluation` — retrieval-метрики и batch evaluation.
- `retrieval/llm` — prompting, parsing, vLLM/API/HF generation и evaluation rewritten queries.
- `retrieval/experimental` — GRPO/LoRA training runner.
- `scripts/train_grpo.py` — запуск обучения из YAML-конфига.
- `scripts/analyze_experiment_runs.py` — агрегация CSV-результатов из `runs/` в таблицы, графики и отчёт.

## Как конфигурировать эксперименты

Базовый конфиг: `configs/config.yaml`.

Пути в секциях `dataset` и `artifacts` разрешаются относительно файла конфига:

```yaml
dataset:
  train_path: ../data/esci_train.parquet
  test_path: ../data/esci_test.parquet

artifacts:
  root_dir: ../artifacts
  bm25_index_dir: ../artifacts/indexes/bm25
  results_dir: ../artifacts/results
```

Основные секции:

- `retrieval.top_k` — размер выдачи по умолчанию для обучения и оценки.
- `retrieval.query_batch_size` — batch size для retrieval evaluation.
- `llm` — базовая модель и dtype.
- `training_llm_params` — overrides для обучения через Unsloth.
- `inference_llm_params` — overrides для vLLM evaluation.
- `api_llm` — OpenAI-compatible API для внешней LLM evaluation.
- `generation` — prompt/generation параметры для query rewriting.
- `lora` — rank, alpha, dropout и target modules.
- `reward_metrics` — список reward-функций, сейчас ожидаются `format` и/или `ndcg`.
- `reward_weights` — веса reward-функций в том же пространстве имён.
- `ndcg_reward_mode` — `absolute` или `diff`.
- `trackio` — настройки логирования run-ов.
- `best_train_reward` — метрика, по которой callback помечает лучший train checkpoint.
- `trainer_kwargs` — параметры, которые напрямую передаются в `GRPOConfig`.

Для нового эксперимента обычно достаточно скопировать `configs/config.yaml` и изменить:

```yaml
reward_metrics:
  - format
  - ndcg
reward_weights:
  format: 0.1
  ndcg: 0.9
ndcg_reward_mode: diff

trainer_kwargs:
  output_dir: /path/to/runs
  logging_dir: /path/to/runs
  loss_type: grpo
  importance_sampling_level: sequence
  max_steps: 5000
```

Имя run-а строится автоматически из `loss_type`, `importance_sampling_level`, LoRA-настроек, reward-метрик и `ndcg_reward_mode`, если `trackio.run_name` или `trainer_kwargs.run_name` не заданы явно.

## Как запускать эксперименты

Запуск обучения:

```bash
python scripts/train_grpo.py --config configs/config.yaml
```

Скрипт:

1. Загружает YAML через `load_experimental_config`.
2. Создаёт директорию run-а через `resolve_training_run_dir`.
3. Пишет stdout/stderr в `train.log` внутри run directory.
4. Запускает `run_sparse_policy_training`.

Имя log-файла можно переопределить:

```bash
python scripts/train_grpo.py --config configs/config.yaml --log-name train_grpo.log
```

То же самое из Python:

```python
from retrieval.experimental import run_sparse_policy_training

run = run_sparse_policy_training("configs/config.yaml")
print(run.train_result)
```

## Как считать метрики для бейзлайна

Baseline — это BM25 по исходному query без LLM rewrite.

Минимальный код:

```python
from retrieval import (
    build_product_catalog,
    build_query_groups,
    create_bm25_retriever,
    evaluate_query_groups,
    load_core_config,
    load_dataset_frames,
)

config = load_core_config("configs/config.yaml")
train_df, test_df = load_dataset_frames(config.dataset)

catalog = build_product_catalog(train_df, test_df)
test_groups = build_query_groups(test_df)

retriever = create_bm25_retriever(config)
retriever.build_index(catalog)

details_df, summary = evaluate_query_groups(
    test_groups,
    retriever,
    top_k=config.retrieval.top_k,
)

print(summary)
```

Чтобы считать метрики сразу для нескольких `k`, используйте один и тот же retriever:

```python
for k in [10, 100, 1000]:
    details_df, summary = evaluate_query_groups(test_groups, retriever, top_k=k)
    print(k, summary)
```

`summary` содержит средние `ndcg`, `recall`, `average_precision`. `details_df` содержит те же метрики по каждому query group.

## Как считать метрики для обученных чекпоинтов

Обучение сохраняет LoRA adapter checkpoint-ы в директории run-а. Для оценки нужно:

1. Поднять base model во vLLM с `enable_lora=True`.
2. Сгенерировать rewritten queries через LoRA adapter.
3. Прогнать rewritten queries через BM25 retriever.
4. Посчитать те же метрики, что и для baseline.

Пример:

```python
from pathlib import Path

from vllm.lora.request import LoRARequest

from retrieval import (
    build_product_catalog,
    build_query_groups,
    create_bm25_retriever,
    evaluate_query_groups,
    load_core_config,
    load_dataset_frames,
    parse_model_output,
)
from retrieval.config.experimental import load_experimental_config
from retrieval.llm.prompting import build_chat_messages
from retrieval.llm.vllm_backend import build_vllm_model, generate_vllm_outputs
from retrieval.text import build_expanded_search_query, strip_original_query_prefix

config = load_core_config("configs/config.yaml")
experiment_config = load_experimental_config("configs/config.yaml")
train_df, test_df = load_dataset_frames(config.dataset)
catalog = build_product_catalog(train_df, test_df)
test_groups = build_query_groups(test_df)

retriever = create_bm25_retriever(config)
retriever.build_index(catalog)

run_name = "esci-grpo-sequence-lora-rank-16-q-k-v-o-gate-up-down-format-ndcg-diff"
checkpoint = "checkpoint-4900"
adapter_dir = Path("/path/to/runs") / run_name / checkpoint

model = build_vllm_model(
    config.inference_llm,
    extra_kwargs={
        "enable_lora": True,
        "max_lora_rank": experiment_config.lora.rank,
    },
)

messages = [build_chat_messages(group.query, config.generation.system_prompt) for group in test_groups]
outputs = generate_vllm_outputs(
    model=model,
    messages=messages,
    generation=config.generation,
    lora_request=LoRARequest(adapter_dir.name, 1, str(adapter_dir)),
)

retrieval_queries = []
for group, output in zip(test_groups, outputs, strict=True):
    parsed = parse_model_output(output)
    retrieval_query = ""
    if parsed.query_json_ok:
        generated_query = strip_original_query_prefix(group.query, parsed.expanded_query)
        retrieval_query = build_expanded_search_query(group.query, generated_query)
    retrieval_queries.append(retrieval_query)

details_df, summary = evaluate_query_groups(
    test_groups,
    retriever,
    top_k=config.retrieval.top_k,
    query_texts=retrieval_queries,
)

print(summary)
```

Для дипломных таблиц используются метрики по `k = 10, 100, 1000` и два CSV на эксперимент:

- `runs/<run_name>_summary_by_k.csv` — одна строка baseline и одна строка обученного run-а.
- `runs/<run_name>_per_example_by_k.csv` — per-query метрики baseline и обученного run-а.

Готовый workflow для оценки LoRA checkpoint-а см. в `notebooks/03_lora_adapter_evaluation.ipynb`.

После того как CSV для всех экспериментов лежат в `runs/`, агрегируйте результаты:

```bash
python scripts/analyze_experiment_runs.py
```

Скрипт создаёт:

- `artifacts/experiment_analysis/experiment_analysis_report.md`
- `artifacts/experiment_analysis/experiment_analysis.xlsx`
- `artifacts/experiment_analysis/tables/`
- `artifacts/experiment_analysis/figures/`

## API rewrite evaluation

Если нужно оценить внешний OpenAI-compatible API без обучения:

```python
from retrieval import evaluate_api_rewrites, load_core_config

config = load_core_config("configs/config.yaml")
details_df, summary = evaluate_api_rewrites(
    query_groups=test_groups,
    retriever=retriever,
    api_config=config.api_llm,
    generation=config.generation,
)
```

`api_llm.api_key` должен быть задан в конфиге или подставлен перед запуском.

## Ноутбуки

- `notebooks/00_data_preparation.ipynb` — подготовка train/test parquet.
- `notebooks/01_bm25_baseline.ipynb` — baseline BM25 evaluation.
- `notebooks/02_api_deep_retrieval_evaluation.ipynb` — API rewrite evaluation.
- `notebooks/03_lora_adapter_evaluation.ipynb` — evaluation обученного LoRA checkpoint-а и сохранение CSV.
- `notebooks/grpo_gspo_training.ipynb` — запуск GRPO/GSPO/DAPO обучения.
