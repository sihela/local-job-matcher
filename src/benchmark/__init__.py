"""Synthetic benchmark suite for evaluating embedding rankers and LLM scoring models."""

from src.benchmark.loader import (
    ExpectedCase,
    load_benchmark_dataset,
    load_benchmark_expected,
    load_benchmark_jobs,
    load_benchmark_profile,
)
from src.benchmark.metrics import (
    ModelBenchmarkEvaluation,
    RankerBenchmarkEvaluation,
    RobustnessMetrics,
    TrapCaseResult,
    evaluate_model_benchmark,
    evaluate_ranker_benchmark,
    pairwise_accuracy,
)
from src.benchmark.report import (
    generate_benchmark_report,
    generate_ranker_benchmark_report,
)
from src.benchmark.runner import run_llm_benchmark, run_ranker_benchmark
from src.benchmark.state import (
    DEFAULT_FINAL_STATE_PATH,
    check_and_record_final_split,
)
from src.benchmark.variants import (
    BURIED_BASE_IDS,
    base_job_id,
    build_benchmark_jobs,
    make_buried_description,
    make_messy_description,
    variant_kind,
)

__all__ = [
    "BURIED_BASE_IDS",
    "DEFAULT_FINAL_STATE_PATH",
    "ExpectedCase",
    "ModelBenchmarkEvaluation",
    "RankerBenchmarkEvaluation",
    "RobustnessMetrics",
    "TrapCaseResult",
    "base_job_id",
    "build_benchmark_jobs",
    "check_and_record_final_split",
    "evaluate_model_benchmark",
    "evaluate_ranker_benchmark",
    "generate_benchmark_report",
    "generate_ranker_benchmark_report",
    "load_benchmark_dataset",
    "load_benchmark_expected",
    "load_benchmark_jobs",
    "load_benchmark_profile",
    "make_buried_description",
    "make_messy_description",
    "pairwise_accuracy",
    "run_llm_benchmark",
    "run_ranker_benchmark",
    "variant_kind",
]
