"""Compare the theta GRU with CSP + LDA on matched Zhou development folds."""

import argparse

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

import zhou2020 as z
from zhou_theta_features import REPORT_TIMES
from zhou_theta_gate import load_theta

METHODS = (
    "CSP + population LDA (trailing window)",
    "CSP + personalized LDA (trailing window)",
    "CSP + population LDA (full prefix)",
    "CSP + personalized LDA (full prefix)",
    "CSP + theta + personalized GRU",
)


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def power_features(trials, filters, seconds, prefix):
    end = int(seconds * z.RATE)
    start = 0 if prefix else end - z.WINDOW
    window = end - start
    return z.b.csp_features(trials[..., start:end], filters, window=window, stride=window)[:, 0]


def lda_predictions(dataset, train, validation, filters, seconds, prefix):
    train_features = np.concatenate([
        power_features(dataset[subject][0], filters, seconds, prefix) for subject in train
    ])
    train_labels = np.concatenate([dataset[subject][1] for subject in train])
    population = lda().fit(train_features, train_labels)
    frozen, personalized = [], []
    for subject in validation:
        trials, labels, days = dataset[subject]
        features = power_features(trials, filters, seconds, prefix)
        calibration = days <= 5
        evaluation = days >= 6
        adapted = lda().fit(features[calibration], labels[calibration])
        frozen.append(population.predict(features[evaluation]))
        personalized.append(adapted.predict(features[evaluation]))
    return np.concatenate(frozen), np.concatenate(personalized)


def show(labels, guesses):
    print(f"{len(labels):,} scored trials")
    print(f"{'Model':<43}" + "".join(f"{seconds:>8}s" for seconds in REPORT_TIMES))
    for name, choices in zip(METHODS, guesses):
        balanced = [balanced_accuracy_score(labels, predicted) for predicted in choices]
        print(f"{name:<43}" + "".join(f"{accuracy:>9.2%}" for accuracy in balanced))
        recalls = recall_score(labels, choices[0], labels=range(4), average=None)
        print("  2s recall: " + ", ".join(
            f"{label} {value:.2%}" for label, value in zip(z.CLASSES, recalls)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    dataset = z.load_dataset("development")
    theta = load_theta(dataset, all_days=True)
    subjects = np.array(list(dataset))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    results = []
    for fold, (train_idx, val_idx) in enumerate(folds.split(subjects, subjects > 12), 1):
        train, validation = subjects[train_idx], subjects[val_idx]
        model = z.train_population(dataset, train, args.epochs, 42 + fold, theta=theta)
        replayed = z.replay_probabilities(model, dataset, validation, theta=theta)
        labels = np.concatenate([actual for actual, _ in replayed])
        probabilities = np.concatenate([heads[1] for _, heads in replayed])
        choices = []
        for seconds in REPORT_TIMES:
            step = int(np.searchsorted(z.TIMES, seconds))
            fixed = [*lda_predictions(dataset, train, validation, model[0], seconds, prefix=False),
                     *lda_predictions(dataset, train, validation, model[0], seconds, prefix=True),
                     probabilities[:, step].argmax(axis=-1)]
            choices.append(fixed)
        guesses = np.array(choices).swapaxes(0, 1)
        results.append((labels, guesses))
        print(f"Fold {fold}", flush=True)
        show(labels, guesses)
    print("\nPooled development CV", flush=True)
    show(np.concatenate([labels for labels, _ in results]),
         np.concatenate([guesses for _, guesses in results], axis=-1))


if __name__ == "__main__":
    main()
