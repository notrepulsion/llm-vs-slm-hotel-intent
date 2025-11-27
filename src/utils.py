"""
Utility Functions for LLM vs SLM Comparison

Helper functions for visualization, logging, and model loading.

Author: [Author Name]
Institution: IIT Delhi
Date: November 2025
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional


def load_config(config_path: str = "config.json") -> Dict:
    """Load configuration from JSON file."""
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {}


def save_results(results: Dict, output_dir: str = "results") -> str:
    """
    Save experiment results to JSON file.

    Args:
        results: Dictionary of results
        output_dir: Output directory

    Returns:
        Path to saved file
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(output_dir, f"results_{timestamp}.json")

    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)

    return filepath


def format_comparison_table(results: Dict[str, Dict]) -> str:
    """
    Format results as comparison table.

    Args:
        results: Dictionary of model results

    Returns:
        Formatted table string
    """
    lines = [
        "",
        "=" * 70,
        "MODEL COMPARISON RESULTS",
        "=" * 70,
        "",
        f"{'Model':<30} {'Accuracy':>10} {'Cost/1K':>10} {'Latency':>10}",
        "-" * 70,
    ]

    for model_name, res in results.items():
        accuracy = res.get("metrics", {}).get("accuracy", 0) * 100
        cost = res.get("cost_per_1k", 0)
        latency = res.get("latencies", {}).get("mean_ms", 0)

        lines.append(
            f"{model_name:<30} {accuracy:>9.1f}% ${cost:>8.2f} {latency:>8.0f}ms"
        )

    lines.append("-" * 70)
    lines.append("")

    return "\n".join(lines)


def get_model_size(model_name: str) -> str:
    """Get human-readable model size."""
    sizes = {
        "gpt-4o": "~1T parameters",
        "claude-3.5": "~100B+ parameters",
        "llama-3.2-3b": "3B parameters",
        "llama-3.2-1b": "1B parameters",
    }
    return sizes.get(model_name.lower(), "Unknown")


def calculate_annual_savings(
    daily_queries: int, llm_cost_per_1k: float, slm_cost_per_1k: float
) -> Dict:
    """
    Calculate annual cost savings.

    Args:
        daily_queries: Number of queries per day
        llm_cost_per_1k: LLM cost per 1000 queries
        slm_cost_per_1k: SLM cost per 1000 queries

    Returns:
        Dictionary with cost breakdown
    """
    daily_llm = (daily_queries / 1000) * llm_cost_per_1k
    daily_slm = (daily_queries / 1000) * slm_cost_per_1k

    return {
        "daily_queries": daily_queries,
        "llm_daily_cost": daily_llm,
        "slm_daily_cost": daily_slm,
        "daily_savings": daily_llm - daily_slm,
        "monthly_llm": daily_llm * 30,
        "monthly_slm": daily_slm * 30,
        "monthly_savings": (daily_llm - daily_slm) * 30,
        "annual_llm": daily_llm * 365,
        "annual_slm": daily_slm * 365,
        "annual_savings": (daily_llm - daily_slm) * 365,
        "savings_percentage": ((daily_llm - daily_slm) / daily_llm) * 100
        if daily_llm > 0
        else 0,
    }


def print_cost_analysis(daily_queries: int = 10000) -> None:
    """Print cost analysis comparison."""
    savings = calculate_annual_savings(
        daily_queries=daily_queries,
        llm_cost_per_1k=2.50,  # GPT-4o
        slm_cost_per_1k=0.25,  # Llama-3.2 self-hosted
    )

    print("\n" + "=" * 60)
    print(f"COST ANALYSIS ({daily_queries:,} queries/day)")
    print("=" * 60)
    print(f"\nDaily Cost:")
    print(f"  GPT-4o:     ${savings['llm_daily_cost']:.2f}")
    print(f"  Llama-3.2:  ${savings['slm_daily_cost']:.2f}")
    print(f"  Savings:    ${savings['daily_savings']:.2f}/day")
    print(f"\nMonthly Cost:")
    print(f"  GPT-4o:     ${savings['monthly_llm']:.0f}")
    print(f"  Llama-3.2:  ${savings['monthly_slm']:.0f}")
    print(f"  Savings:    ${savings['monthly_savings']:.0f}/month")
    print(f"\nAnnual Cost:")
    print(f"  GPT-4o:     ${savings['annual_llm']:,.0f}")
    print(f"  Llama-3.2:  ${savings['annual_slm']:,.0f}")
    print(
        f"  Savings:    ${savings['annual_savings']:,.0f}/year ({savings['savings_percentage']:.0f}%)"
    )


def create_experiment_config() -> Dict:
    """Create default experiment configuration."""
    return {
        "model": {
            "base_model": "meta-llama/Llama-3.2-3B-Instruct",
            "quantization": "4bit-nf4",
            "lora_r": 16,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "training": {
            "epochs": 3,
            "batch_size": 4,
            "gradient_accumulation": 4,
            "learning_rate": 2e-4,
            "warmup_ratio": 0.1,
            "max_seq_length": 256,
        },
        "evaluation": {
            "test_samples": 500,
            "num_domains": 7,
        },
        "baselines": {
            "gpt-4o": {"accuracy": 0.89, "cost_per_1k": 2.50, "latency_ms": 1500},
            "claude-3.5": {"accuracy": 0.87, "cost_per_1k": 2.00, "latency_ms": 1800},
        },
    }


if __name__ == "__main__":
    print_cost_analysis()

    print("\n\nDefault experiment configuration:")
    config = create_experiment_config()
    print(json.dumps(config, indent=2))
