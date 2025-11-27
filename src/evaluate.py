"""
Evaluation Functions for LLM vs SLM Comparison

This module provides evaluation utilities for comparing language model
performance on hotel intent/domain classification tasks.

Author: [Author Name]
Institution: IIT Delhi
Date: November 2025
"""

import json
import time
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from scipy import stats


def predict_with_slm(
    query: str, model, tokenizer, domains: List[str], max_new_tokens: int = 10
) -> Tuple[str, float]:
    """
    Predict domain using fine-tuned SLM.

    Args:
        query: Input query text
        model: Fine-tuned model
        tokenizer: Model tokenizer
        domains: List of valid domains
        max_new_tokens: Maximum tokens to generate

    Returns:
        Tuple of (predicted_domain, latency_seconds)
    """
    import torch

    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Classify this hotel query into one department: {query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = time.time() - start_time

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )

    # Match to valid domain
    predicted = match_domain(response.strip(), domains)

    return predicted, latency


def match_domain(response: str, domains: List[str]) -> str:
    """
    Match model response to closest valid domain.

    Args:
        response: Raw model output
        domains: List of valid domain names

    Returns:
        Matched domain name
    """
    response_lower = response.lower().strip()

    # Direct match
    for domain in domains:
        if domain.lower() == response_lower:
            return domain

    # Partial match
    for domain in domains:
        if domain.lower() in response_lower or response_lower in domain.lower():
            return domain

    # Prefix matching
    domain_prefixes = {
        "pre": "Pre-Arrival",
        "arr": "Arrival & Onboarding",
        "in": "In-Stay Experience",
        "ups": "Upsells & Ancillary Revenue",
        "gue": "Guest Support & Resolution",
        "dep": "Departure & Billing",
        "pos": "Post-Stay & Loyalty",
    }

    first_word = response_lower.split()[0] if response_lower else ""
    for prefix, domain in domain_prefixes.items():
        if first_word.startswith(prefix):
            return domain

    return response


def calculate_metrics(
    predictions: List[str], ground_truth: List[str], domains: List[str]
) -> Dict:
    """
    Calculate classification metrics.

    Args:
        predictions: List of predicted domains
        ground_truth: List of true domains
        domains: List of all domain names

    Returns:
        Dictionary with accuracy, F1, and per-class metrics
    """
    accuracy = accuracy_score(ground_truth, predictions)
    f1_macro = f1_score(ground_truth, predictions, average="macro", zero_division=0)
    f1_weighted = f1_score(
        ground_truth, predictions, average="weighted", zero_division=0
    )

    # Per-domain accuracy
    per_domain = {}
    for domain in domains:
        mask = [gt == domain for gt in ground_truth]
        if sum(mask) > 0:
            domain_preds = [p for p, m in zip(predictions, mask) if m]
            domain_gt = [gt for gt, m in zip(ground_truth, mask) if m]
            per_domain[domain] = accuracy_score(domain_gt, domain_preds)

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "per_domain_accuracy": per_domain,
        "confusion_matrix": confusion_matrix(
            ground_truth, predictions, labels=domains
        ).tolist(),
    }


def mcnemars_test(pred1: List[str], pred2: List[str], ground_truth: List[str]) -> float:
    """
    Perform McNemar's test for statistical significance.

    Args:
        pred1: Predictions from model 1
        pred2: Predictions from model 2
        ground_truth: True labels

    Returns:
        p-value from McNemar's test
    """
    # Build contingency table
    correct1_wrong2 = sum(
        (p1 == gt) and (p2 != gt) for p1, p2, gt in zip(pred1, pred2, ground_truth)
    )
    wrong1_correct2 = sum(
        (p1 != gt) and (p2 == gt) for p1, p2, gt in zip(pred1, pred2, ground_truth)
    )

    # McNemar's test (using binomial test)
    n = correct1_wrong2 + wrong1_correct2
    if n == 0:
        return 1.0

    result = stats.binom_test([correct1_wrong2, wrong1_correct2])
    return result


def calculate_cost(
    num_queries: int,
    model_type: str,
    avg_input_tokens: int = 150,
    avg_output_tokens: int = 10,
) -> float:
    """
    Calculate API cost for given number of queries.

    Args:
        num_queries: Number of queries
        model_type: Model name ('gpt-4o', 'claude-3.5', 'llama-3.2')
        avg_input_tokens: Average input tokens per query
        avg_output_tokens: Average output tokens per query

    Returns:
        Total cost in USD
    """
    # Pricing per 1K tokens (as of Nov 2025)
    pricing = {
        "gpt-4o": {"input": 0.005, "output": 0.015},
        "claude-3.5": {"input": 0.003, "output": 0.015},
        "llama-3.2": {"input": 0.00025, "output": 0.00025},  # Self-hosted estimate
    }

    if model_type not in pricing:
        return 0.0

    input_cost = (num_queries * avg_input_tokens / 1000) * pricing[model_type]["input"]
    output_cost = (num_queries * avg_output_tokens / 1000) * pricing[model_type][
        "output"
    ]

    return input_cost + output_cost


def cost_per_1k_queries(model_type: str) -> float:
    """
    Get cost per 1000 queries for a model.

    Args:
        model_type: Model name

    Returns:
        Cost in USD per 1000 queries
    """
    return calculate_cost(1000, model_type)


def run_evaluation(
    model, tokenizer, test_data: List[Dict], domains: List[str], model_name: str = "SLM"
) -> Dict:
    """
    Run full evaluation on test set.

    Args:
        model: Model to evaluate
        tokenizer: Model tokenizer
        test_data: List of test examples
        domains: List of valid domains
        model_name: Name for reporting

    Returns:
        Dictionary with all evaluation results
    """
    predictions = []
    latencies = []

    print(f"Evaluating {model_name} on {len(test_data)} samples...")

    for i, example in enumerate(test_data):
        if i % 100 == 0:
            print(f"  Progress: {i}/{len(test_data)}")

        query = example.get("query", example.get("text", ""))
        pred, latency = predict_with_slm(query, model, tokenizer, domains)

        predictions.append(pred)
        latencies.append(latency)

    ground_truth = [
        ex.get("ground_truth_domain", ex.get("domain_label", "")) for ex in test_data
    ]

    metrics = calculate_metrics(predictions, ground_truth, domains)

    return {
        "model": model_name,
        "metrics": metrics,
        "predictions": predictions,
        "latencies": {
            "mean_ms": np.mean(latencies) * 1000,
            "p95_ms": np.percentile(latencies, 95) * 1000,
            "p99_ms": np.percentile(latencies, 99) * 1000,
        },
        "cost_per_1k": cost_per_1k_queries("llama-3.2"),
        "num_samples": len(test_data),
    }


def print_results(results: Dict) -> None:
    """Pretty print evaluation results."""
    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS: {results['model']}")
    print("=" * 60)
    print(f"\nAccuracy: {results['metrics']['accuracy'] * 100:.1f}%")
    print(f"F1 (macro): {results['metrics']['f1_macro'] * 100:.1f}%")
    print(f"F1 (weighted): {results['metrics']['f1_weighted'] * 100:.1f}%")
    print(f"\nLatency (mean): {results['latencies']['mean_ms']:.0f}ms")
    print(f"Latency (p95): {results['latencies']['p95_ms']:.0f}ms")
    print(f"\nCost per 1K queries: ${results['cost_per_1k']:.2f}")
    print("\nPer-domain accuracy:")
    for domain, acc in results["metrics"]["per_domain_accuracy"].items():
        print(f"  {domain}: {acc * 100:.1f}%")


if __name__ == "__main__":
    # Example usage
    print("Evaluation module loaded successfully.")
    print(f"\nCost comparison (per 1K queries):")
    print(f"  GPT-4o:      ${cost_per_1k_queries('gpt-4o'):.2f}")
    print(f"  Claude-3.5:  ${cost_per_1k_queries('claude-3.5'):.2f}")
    print(f"  Llama-3.2:   ${cost_per_1k_queries('llama-3.2'):.2f}")
