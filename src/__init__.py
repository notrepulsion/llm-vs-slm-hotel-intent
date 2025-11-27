"""
LLM vs SLM Hotel Intent Classification

A comparative study of Large and Small Language Models
for multi-intent dialogue understanding in hotel voice systems.

Author: [Author Name]
Institution: IIT Delhi
Date: November 2025
"""

from .data_prep import (
    load_dataset,
    prepare_dataset,
    create_train_test_split,
    format_for_finetuning,
    format_for_evaluation,
    format_llama_chat,
    ALL_DOMAINS,
)

from .evaluate import (
    predict_with_slm,
    calculate_metrics,
    mcnemars_test,
    cost_per_1k_queries,
    run_evaluation,
    print_results,
)

from .utils import (
    save_results,
    format_comparison_table,
    calculate_annual_savings,
    print_cost_analysis,
    create_experiment_config,
)

__version__ = "1.0.0"
__author__ = "[Author Name]"
