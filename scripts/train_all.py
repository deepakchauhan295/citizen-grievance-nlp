"""Run full training pipeline: data generation, department & sentiment models."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generate_data import main as generate_data  # noqa: E402
from src.train_department import train_department_model  # noqa: E402
from src.train_sentiment import train_sentiment_model  # noqa: E402


def main():
    raw_path = ROOT / "data" / "raw" / "grievances.csv"
    if not raw_path.exists():
        print("Generating synthetic grievance dataset...")
        generate_data()
    else:
        print(f"Using existing dataset: {raw_path}")

    print("\n--- Training Department Classifier ---")
    dept_metrics = train_department_model()

    print("\n--- Training Sentiment Classifier ---")
    sent_metrics = train_sentiment_model()

    print("\n=== Training Complete ===")
    print(f"Department F1-macro: {dept_metrics['test_f1_macro']:.4f}")
    print(f"Sentiment F1-macro:  {sent_metrics['test_f1_macro']:.4f}")
    print(f"Critical class F1:   {sent_metrics['critical_class_f1']:.4f}")


if __name__ == "__main__":
    main()
