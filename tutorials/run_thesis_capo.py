"""Thesis runner for CAPO and CAPO-jDE on Urdu and Roman Urdu datasets."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if TYPE_CHECKING:  # pragma: no cover
    from promptolution.llms import APILLM
    from promptolution.predictors import FirstOccurrencePredictor
    from promptolution.tasks import ClassificationTask
    from promptolution.utils.prompt import Prompt

from tutorials.thesis_prompt_assets import get_prompt_assets

WORKSPACE_ROOT = PROJECT_ROOT.parent
SHARED_DATA_ROOT = WORKSPACE_ROOT / "shared-data"
RESULTS_ROOT = WORKSPACE_ROOT / "results"


def load_registry() -> Dict[str, dict]:
    manifest_path = SHARED_DATA_ROOT / "manifests" / "thesis_datasets.json"
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def ensure_serializable(value: Any) -> Any:
    """Convert NumPy/Pandas objects into JSON-serializable Python values."""
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {str(k): ensure_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [ensure_serializable(v) for v in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(ensure_serializable(payload), handle, ensure_ascii=False, indent=2)


def create_run_dir(run_name: str, dataset: str, regime: str, timestamp: str) -> Path:
    run_dir = RESULTS_ROOT / run_name / dataset / regime / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def create_run_logger(run_dir: Path, run_id: str) -> logging.Logger:
    logger = logging.getLogger(f"thesis_run.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def load_split(dataset: str, split: str) -> pd.DataFrame:
    split_path = SHARED_DATA_ROOT / "splits" / dataset / f"{split}.jsonl"
    df = pd.read_json(split_path, lines=True)
    df = df.rename(columns={"text": "x", "label": "y"})
    df["x"] = df["x"].astype(str)
    df["y"] = df["y"].astype(str).str.lower()
    return df[["x", "y"]]


def load_exemplars(dataset: str, k: int) -> List[str]:
    from promptolution.utils.templates import CAPO_FEWSHOT_TEMPLATE

    exemplar_path = SHARED_DATA_ROOT / "exemplars" / dataset / f"{k}.jsonl"
    df = pd.read_json(exemplar_path, lines=True)
    df["label"] = df["label"].astype(str).str.lower()
    return [
        CAPO_FEWSHOT_TEMPLATE.replace("<input>", str(row["text"])).replace("<output>", str(row["label"]))
        for _, row in df.iterrows()
    ]


def build_task(dataset: str, split: str, registry_entry: dict) -> "ClassificationTask":
    from promptolution.tasks import ClassificationTask

    df = load_split(dataset, split)
    return ClassificationTask(
        df=df,
        x_column="x",
        y_column="y",
        task_description=registry_entry["task_description"],
        n_subsamples=30,
        eval_strategy="sequential_block",
    )


def build_predictor(llm: "APILLM", dataset: str, registry_entry: dict) -> "FirstOccurrencePredictor":
    from promptolution.predictors import FirstOccurrencePredictor

    predictor = FirstOccurrencePredictor(
        llm=llm,
        classes=registry_entry["labels"],
    )
    predictor.extraction_description = get_prompt_assets(dataset)["extraction_description"]
    return predictor


def build_baseline_prompt(dataset: str, regime: str) -> "Prompt":
    from promptolution.utils.prompt import Prompt

    assets = get_prompt_assets(dataset)
    instruction = assets["baseline"][regime]
    few_shots = load_exemplars(dataset, 4) if regime == "few-shot-k=4" else []
    return Prompt(instruction, few_shots)


def build_optimizer(
    optimizer_name: str,
    dataset: str,
    regime: str,
    llm: "APILLM",
    registry_entry: dict,
    callbacks: List[Any] | None = None,
):
    from promptolution.optimizers import CAPO, CAPOjDE

    assets = get_prompt_assets(dataset)
    task = build_task(dataset, split="dev", registry_entry=registry_entry)
    predictor = build_predictor(llm, dataset, registry_entry)
    few_shot_pool = load_split(dataset, "train")
    fixed_shots = 0 if regime == "zero-shot" else 4
    common_kwargs = dict(
        predictor=predictor,
        task=task,
        meta_llm=llm,
        initial_prompts=assets["optimization_seed_prompts"],
        df_few_shots=few_shot_pool,
        upper_shots=max(4, fixed_shots),
        fixed_shots=fixed_shots,
        crossovers_per_iter=4,
        max_n_blocks_eval=10,
        length_penalty=0.05,
        crossover_template=assets["meta_templates"]["crossover"],
        mutation_template=assets["meta_templates"]["mutation"],
        callbacks=callbacks,
    )
    if optimizer_name == "capo_jde":
        return CAPOjDE(
            **common_kwargs,
            jde_template=assets["meta_templates"]["jde"],
        )
    return CAPO(**common_kwargs)


def compute_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, fbeta_score, precision_recall_fscore_support

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    macro_f2 = fbeta_score(y_true, y_pred, labels=labels, average="macro", beta=2, zero_division=0)
    macro_f3 = fbeta_score(y_true, y_pred, labels=labels, average="macro", beta=3, zero_division=0)
    precision, recall, f1_values, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1_values[idx]),
            "support": int(support[idx]),
        }
        for idx, label in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "macro_f2": float(macro_f2),
        "macro_f3": float(macro_f3),
        "per_class": per_class,
    }


def strip_input_prefix(sequence: str, x: str) -> str:
    prefix = f"{x}\n"
    return sequence[len(prefix) :] if sequence.startswith(prefix) else sequence


def evaluate_prompts(
    task: "ClassificationTask",
    predictor: "FirstOccurrencePredictor",
    prompts: List["Prompt"],
    labels: List[str],
) -> tuple[pd.DataFrame, List[dict], dict]:
    eval_result = task.evaluate(prompts, predictor, eval_strategy="full")
    xs, ys = task.subsample(eval_strategy="full")
    prompt_reports: List[dict] = []
    metrics_rows: List[dict] = []

    for prompt_idx, prompt in enumerate(prompts):
        example_rows = []
        raw_outputs = []
        for sample_idx, (x, y) in enumerate(zip(xs, ys)):
            sequence = str(eval_result.sequences[prompt_idx][sample_idx])
            raw_output = strip_input_prefix(sequence, x)
            raw_outputs.append(raw_output)
        preds = predictor._extract_preds(raw_outputs)
        prompt_metrics = compute_metrics(ys, preds, labels)

        for sample_idx, (x, y, pred, raw_output) in enumerate(zip(xs, ys, preds, raw_outputs)):
            example_rows.append(
                {
                    "id": sample_idx,
                    "text": x,
                    "gold_label": y,
                    "predicted_label": pred,
                    "correct": pred == y,
                    "raw_output": raw_output,
                    "sequence": str(eval_result.sequences[prompt_idx][sample_idx]),
                    "score": float(eval_result.scores[prompt_idx][sample_idx]),
                    "input_tokens": float(eval_result.input_tokens[prompt_idx][sample_idx]),
                    "output_tokens": float(eval_result.output_tokens[prompt_idx][sample_idx]),
                }
            )

        report = {
            "prompt_index": prompt_idx,
            "instruction": prompt.instruction,
            "prompt": prompt.construct_prompt(),
            "few_shots": list(prompt.few_shots),
            "n_few_shots": len(prompt.few_shots),
            "optimizer_score": float(eval_result.agg_scores[prompt_idx]),
            "mean_input_tokens": float(eval_result.agg_input_tokens[prompt_idx]),
            "mean_output_tokens": float(eval_result.agg_output_tokens[prompt_idx]),
            "metrics": prompt_metrics,
            "predictions": example_rows,
        }
        prompt_reports.append(report)
        metrics_rows.append(
            {
                "prompt_index": prompt_idx,
                "instruction": prompt.instruction,
                "prompt": prompt.construct_prompt(),
                "n_few_shots": len(prompt.few_shots),
                "optimizer_score": float(eval_result.agg_scores[prompt_idx]),
                "accuracy": prompt_metrics["accuracy"],
                "macro_f1": prompt_metrics["macro_f1"],
                "macro_f2": prompt_metrics["macro_f2"],
                "macro_f3": prompt_metrics["macro_f3"],
                "mean_input_tokens": float(eval_result.agg_input_tokens[prompt_idx]),
                "mean_output_tokens": float(eval_result.agg_output_tokens[prompt_idx]),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        ["macro_f1", "accuracy", "optimizer_score"], ascending=False, ignore_index=True
    )
    summary = {
        "selected_prompt_index": 0 if prompt_reports else None,
        "selected_prompt_metrics": prompt_reports[0]["metrics"] if prompt_reports else {},
        "max_accuracy_across_prompts": float(metrics_df["accuracy"].max()) if not metrics_df.empty else None,
        "max_macro_f1_across_prompts": float(metrics_df["macro_f1"].max()) if not metrics_df.empty else None,
        "max_macro_f2_across_prompts": float(metrics_df["macro_f2"].max()) if not metrics_df.empty else None,
        "max_macro_f3_across_prompts": float(metrics_df["macro_f3"].max()) if not metrics_df.empty else None,
    }
    return metrics_df, prompt_reports, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["11000-reviews", "hs-ru-20", "ru-en-emotion", "urdumai-emotions"])
    parser.add_argument("--mode", default="optimize", choices=["baseline", "seed-baseline", "optimize"])
    parser.add_argument("--optimizer", default="capo_jde", choices=["capo", "capo_jde"])
    parser.add_argument("--regime", default="zero-shot", choices=["zero-shot", "few-shot-k=4"])
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--n-steps", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    registry = load_registry()
    registry_entry = registry[args.dataset]
    assets = get_prompt_assets(args.dataset)

    if args.dry_run:
        payload = {
            "dataset": args.dataset,
            "mode": args.mode,
            "optimizer": args.optimizer,
            "regime": args.regime,
            "labels": registry_entry["labels"],
            "train_rows": len(load_split(args.dataset, "train")),
            "dev_rows": len(load_split(args.dataset, "dev")),
            "test_rows": len(load_split(args.dataset, "test")),
            "baseline_prompt": assets["baseline"][args.regime],
            "optimization_seed_prompts": assets["optimization_seed_prompts"],
            "few_shot_exemplars": 4 if args.regime == "few-shot-k=4" else 0,
            "meta_template_language": registry_entry["language"],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    from promptolution.llms import APILLM
    from promptolution.utils.callbacks import BestPromptCallback, FileOutputCallback, LoggerCallback

    run_timestamp = utc_timestamp()
    if args.mode == "baseline":
        run_name = "baseline"
    elif args.mode == "seed-baseline":
        run_name = f"{args.optimizer}_seed_baseline"
    else:
        run_name = args.optimizer
    run_dir = create_run_dir(run_name, args.dataset, args.regime, run_timestamp)
    run_logger = create_run_logger(run_dir, run_timestamp)
    run_logger.info("Starting run")
    run_logger.info(
        "dataset=%s mode=%s optimizer=%s regime=%s model_id=%s",
        args.dataset,
        args.mode,
        args.optimizer,
        args.regime,
        args.model_id,
    )

    llm = APILLM(
        api_url=args.api_url,
        model_id=args.model_id,
        api_key=args.api_key,
        max_tokens=256,
        call_kwargs={"temperature": 0.2, "top_p": 0.95},
    )
    llm.reset_token_count()

    test_task = build_task(args.dataset, split="test", registry_entry=registry_entry)
    predictor = build_predictor(llm, args.dataset, registry_entry)
    optimize_runtime_s = 0.0
    optimization_trace: List[dict] = []
    callbacks: List[Any] = []

    if args.mode == "baseline":
        prompts = [build_baseline_prompt(args.dataset, args.regime)]
        run_logger.info("Running simple baseline evaluation")
    elif args.mode == "seed-baseline":
        from promptolution.utils.prompt import Prompt

        prompts = [Prompt(instruction) for instruction in assets["optimization_seed_prompts"]]
        if args.regime == "few-shot-k=4":
            few_shots = load_exemplars(args.dataset, 4)
            prompts = [Prompt(prompt.instruction, list(few_shots)) for prompt in prompts]
        run_logger.info("Running pre-optimization seed baseline evaluation")
    else:
        best_prompt_callback = BestPromptCallback()
        callbacks = [
            LoggerCallback(run_logger),
            FileOutputCallback(str(run_dir), file_type="csv"),
            best_prompt_callback,
        ]
        optimize_start = time.perf_counter()
        optimizer = build_optimizer(
            args.optimizer,
            args.dataset,
            args.regime,
            llm,
            registry_entry,
            callbacks=callbacks,
        )
        prompts = optimizer.optimize(n_steps=args.n_steps)
        optimize_runtime_s = time.perf_counter() - optimize_start
        optimization_trace = getattr(optimizer, "jde_trace", [])
        run_logger.info("Optimization finished in %.3f seconds", optimize_runtime_s)
        if optimization_trace:
            write_json(run_dir / "optimization-trace.json", {"trace": optimization_trace})

    optimization_tokens = dict(llm.get_token_count())
    evaluation_start = time.perf_counter()
    metrics_df, prompt_reports, evaluation_summary = evaluate_prompts(
        test_task,
        predictor,
        prompts,
        registry_entry["labels"],
    )
    evaluation_runtime_s = time.perf_counter() - evaluation_start
    total_tokens = dict(llm.get_token_count())
    evaluation_tokens = {
        "input_tokens": total_tokens["input_tokens"] - optimization_tokens["input_tokens"],
        "output_tokens": total_tokens["output_tokens"] - optimization_tokens["output_tokens"],
        "total_tokens": total_tokens["total_tokens"] - optimization_tokens["total_tokens"],
    }

    metrics_path = run_dir / "evaluation.csv"
    metrics_json_path = run_dir / "metrics.json"
    predictions_path = run_dir / "predictions.json"
    summary_path = run_dir / "summary.json"
    metrics_df.to_csv(metrics_path, index=False)
    write_json(predictions_path, {"prompts": prompt_reports})
    metrics_payload = {
        "selected_prompt_metrics": prompt_reports[0]["metrics"] if prompt_reports else {},
        "evaluation_summary": evaluation_summary,
        "all_prompt_metrics": metrics_df.to_dict(orient="records"),
    }
    write_json(metrics_json_path, metrics_payload)

    selected_prompt_summary = {}
    if prompt_reports:
        selected_prompt_summary = {
            "prompt_index": prompt_reports[0]["prompt_index"],
            "instruction": prompt_reports[0]["instruction"],
            "prompt": prompt_reports[0]["prompt"],
            "n_few_shots": prompt_reports[0]["n_few_shots"],
            "optimizer_score": prompt_reports[0]["optimizer_score"],
            "metrics": prompt_reports[0]["metrics"],
        }

    summary_payload = {
        "run_timestamp": run_timestamp,
        "dataset": args.dataset,
        "mode": args.mode,
        "optimizer": args.optimizer,
        "regime": args.regime,
        "model_id": args.model_id,
        "api_url": args.api_url,
        "n_steps": args.n_steps,
        "run_dir": str(run_dir),
        "labels": registry_entry["labels"],
        "runtime_seconds": {
            "optimization": optimize_runtime_s,
            "evaluation": evaluation_runtime_s,
            "total": optimize_runtime_s + evaluation_runtime_s,
        },
        "token_counts": {
            "optimization": optimization_tokens,
            "evaluation": evaluation_tokens,
            "total": total_tokens,
        },
        "selected_prompt": selected_prompt_summary,
        "evaluation_summary": evaluation_summary,
        "optimization_trace_available": bool(optimization_trace),
    }
    write_json(summary_path, summary_payload)

    run_logger.info("Saved evaluation CSV to %s", metrics_path)
    run_logger.info("Saved metrics JSON to %s", metrics_json_path)
    run_logger.info("Saved predictions JSON to %s", predictions_path)
    run_logger.info("Saved summary JSON to %s", summary_path)
    print(f"Saved run outputs to {run_dir}")


if __name__ == "__main__":
    main()
