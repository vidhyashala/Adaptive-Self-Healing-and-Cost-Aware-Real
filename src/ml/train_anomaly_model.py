import argparse
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


def generate_data(n=5000):
    normal = np.column_stack([
        np.random.normal(300, 80, size=n),
        np.random.randint(1, 8, size=n),
    ])
    anomalies = np.column_stack([
        np.random.normal(1200, 120, size=n // 20),
        np.random.randint(8, 11, size=n // 20),
    ])
    return np.vstack([normal, anomalies])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='model.joblib')
    args = p.parse_args()

    X = generate_data()
    clf = IsolationForest(contamination=0.05, random_state=42)
    clf.fit(X)
    joblib.dump(clf, args.output)
    print(f'Saved model to {args.output}')


if __name__ == '__main__':
    main()
