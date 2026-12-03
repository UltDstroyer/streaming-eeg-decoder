"""Evaluate adding frontal theta to the CSP/GRU input on Zhou development folds."""

import argparse

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

import zhou2020 as z
from zhou_theta_gate import load_theta

REPORT_TIMES = (2, 3, 4, 5)


def summarize(labels, probabilities):
    first, final, latency, revised, wrong = z.stable_reports(probabilities, labels)
    winners = probabilities.argmax(axis=-1)
    fixed = [balanced_accuracy_score(labels, winners[:, np.searchsorted(z.TIMES, seconds)])
             for seconds in REPORT_TIMES]
    print("  Fixed-time balanced accuracy: " + ", ".join(
        f"{seconds}s {score:.2%}" for seconds, score in zip(REPORT_TIMES, fixed)
    ))
    print(f"  Stability: first BA {balanced_accuracy_score(labels, first):.2%}, "
          f"mean first report {latency.mean():.3f}s, final BA {balanced_accuracy_score(labels, final):.2%}, "
          f"revised {revised.mean():.2%}, wrong revision {wrong.mean():.2%}")
    print("  Final recall: " + ", ".join(
        f"{name} {value:.2%}" for name, value in
        zip(z.CLASSES, recall_score(labels, final, labels=range(4), average=None))
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    dataset = z.load_dataset("development")
    print("Loading and aligning theta from all development days.", flush=True)
    theta = load_theta(dataset, all_days=True)
    subjects = np.array(list(dataset))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    names = ("8–30 Hz CSP only", "8–30 Hz CSP + frontal theta")
    results = {name: [] for name in names}
    for fold, (train, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        for name, stream in zip(names, (None, theta)):
            model = z.train_population(dataset, subjects[train], args.epochs, 42 + fold, theta=stream)
            subjects_replayed = z.replay_probabilities(model, dataset, subjects[val], theta=stream)
            labels = np.concatenate([labels for labels, _ in subjects_replayed])
            probabilities = np.concatenate([heads[1] for _, heads in subjects_replayed])
            results[name].append((labels, probabilities))
            print(f"Fold {fold}: {name}", flush=True)
            summarize(labels, probabilities)
    print("\nPooled development CV", flush=True)
    for name, outputs in results.items():
        labels, probabilities = map(np.concatenate, zip(*outputs))
        print(f"{name} ({len(labels):,} trials)")
        summarize(labels, probabilities)


if __name__ == "__main__":
    main()
