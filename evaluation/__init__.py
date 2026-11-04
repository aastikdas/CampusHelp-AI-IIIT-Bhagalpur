"""
Evaluation and benchmark module for CampusHelp AI.
Course: CS 474: Introduction to Deep Learning, Dr. Mehul Kumar.
Provides quantitative evaluation metrics (Hit@K, Hallucination Rate, Refusal Accuracy),
ablation studies, and architecture comparison benchmarks.
"""

from evaluation.metrics import calculate_metrics, compute_hit_at_k, compute_refusal_accuracy

__all__ = ["calculate_metrics", "compute_hit_at_k", "compute_refusal_accuracy"]

