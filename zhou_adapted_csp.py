"""Evaluate aligned personal CSP window history and logistic regression on Zhou."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

from bci2a_adapted_gru import align_filters
import zhou2020 as z
from zhou_riemannian import fit_logistic

HORIZONS = (2, 3, 4, 5)
METHODS = ("Population CSP history + personal logistic", "Aligned personal CSP history + personal logistic")


def evaluate_subject(trials, labels, days, reference, personal):
    calibration = days <= 5
    evaluation = days >= 6
    guesses = []
    for weights in (reference, align_filters(personal, reference)):
        windows = z.csp_windows(trials, weights)
        decisions = []
        for horizon in HORIZONS:
            steps = np.searchsorted(z.TIMES, horizon, side="right")
            values = windows[:, :steps].reshape(len(trials), -1)
            model = fit_logistic(values[calibration], labels[calibration])
            decisions.append(model.predict(values[evaluation]))
        guesses.append(decisions)
    return labels[evaluation], np.array(guesses)


def show(labels, predictions):
    print(f"{len(labels):,} scored days 6–7 trials")
    print(f"{'Model':<51}" + "".join(f"{seconds:>8}s" for seconds in HORIZONS))
    for name, row in zip(METHODS, predictions):
        accuracy = [balanced_accuracy_score(labels, guess) for guess in row]
        print(f"{name:<51}" + "".join(f"{value:>9.2%}" for value in accuracy))
        recall = recall_score(labels, row[0], labels=range(len(z.CLASSES)), average=None)
        print("  2s recall: " + ", ".join(f"{label} {value:.2%}" for label, value in zip(z.CLASSES, recall)))


def main():
    data = z.load_dataset("development")
    subjects = np.array(list(data))
    calibration = {
        subject: (trials[days <= 5], labels[days <= 5], days[days <= 5])
        for subject, (trials, labels, days) in data.items()
    }
    personal = {subject: z.fit_population_csp(calibration, (subject,)) for subject in subjects}
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    results = []
    for fold, (train, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        reference = z.fit_population_csp(data, subjects[train])
        pairs = [evaluate_subject(*data[s], reference, personal[s]) for s in subjects[val]]
        labels, guesses = zip(*pairs)
        result = np.concatenate(labels), np.concatenate(guesses, axis=-1)
        results.append(result)
        print(f"Fold {fold}, participants {subjects[val].tolist()}", flush=True)
        show(*result)
    labels, guesses = zip(*results)
    print("\nPooled Zhou development CV", flush=True)
    show(np.concatenate(labels), np.concatenate(guesses, axis=-1))


if __name__ == "__main__":
    main()
