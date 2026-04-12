from __future__ import annotations

import argparse

import pandas as pd
import torch

from risk_predictor import RiskTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SYNAPSE-X++ risk model from CSV dataset")
    parser.add_argument("--dataset", default="data/synapse_training_dataset.csv")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--out", default="artifacts/risk_model.pt")
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    feature_cols = ["latency", "error", "drift", "anomaly", "pressure", "stress"]
    X = df[feature_cols].values
    y = df["risk"].values

    trainer = RiskTrainer(in_dim=len(feature_cols), lr=1e-3)
    model = trainer.fit(X, y, epochs=args.epochs)
    torch.save(model.state_dict(), args.out)
    print(f"Saved model weights to {args.out}")


if __name__ == "__main__":
    main()
