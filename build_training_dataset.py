"""Build the Q-SAGE large CSV training dataset."""
from dataset_loader import generate_huge_csv


if __name__ == "__main__":
    out = generate_huge_csv("data/huge_query_dataset.csv", rows=25000)
    print(f"generated {out}")
