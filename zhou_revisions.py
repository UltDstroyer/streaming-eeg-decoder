"""Compare fixed-time, revisable and risk-gated reports on Zhou development folds."""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import zhou2020 as z

POLICIES = ("Fixed 5 seconds", "Stability + revisions", "Stability + risk-gated revisions")


def replay(dataset, train, validation, epochs, seed):
    model = z.train_population(dataset, train, epochs, seed)
    outputs = z.replay_probabilities(model, dataset, validation)
    return np.concatenate([labels for labels, _ in outputs]), np.concatenate([scores[1] for _, scores in outputs])


def stable_candidates(probabilities):
    winners = probabilities.argmax(axis=-1)
    confidence = probabilities.max(axis=-1)
    classes = np.lib.stride_tricks.sliding_window_view(winners, 3, axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(confidence, 3, axis=1)
    spread = np.ptp(windows, axis=-1)
    stable = (classes == classes[..., -1:]).all(axis=-1) & (spread <= .05)
    trial, step = np.nonzero(stable)
    step += 2
    scores = probabilities[trial, step]
    sorted_scores = np.sort(scores, axis=-1)
    identity = np.eye(len(z.CLASSES))[winners[trial, step]]
    features = np.column_stack((
        scores, identity, sorted_scores[:, -1] - sorted_scores[:, -2],
        spread[trial, step - 2], z.TIMES[step],
    ))
    return trial, step, features


def fit_risk(probabilities, labels):
    trial, step, features = stable_candidates(probabilities)
    target = probabilities[trial, step].argmax(axis=1) != labels[trial]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    return model.fit(features, target)


def risks_for_candidates(model, probabilities, labels):
    trial, step, features = stable_candidates(probabilities)
    scores = model.predict_proba(features)[:, 1]
    matrix = np.full(probabilities.shape[:2], np.inf)
    matrix[trial, step] = scores
    target = probabilities[trial, step].argmax(axis=1) != labels[trial]
    return matrix, roc_auc_score(target, scores)


def threshold_from_inner(probabilities, labels, risk):
    candidates = []
    for threshold in np.linspace(0, 1, 101):
        _, final, _, _, wrong = z.stable_reports(
            probabilities, labels, allow_revision=risk <= threshold,
        )
        candidates.append((balanced_accuracy_score(labels, final), wrong.mean(), threshold))
    best = max(row[0] for row in candidates)
    # Keep thresholds within half a percentage point of peak inner accuracy,
    # then prefer fewer wrong reversals.
    return min((row for row in candidates if row[0] >= best - .005),
               key=lambda row: (row[1], -row[0], row[2]))[2]


def evaluate(labels, probabilities, risk, threshold):
    fixed = probabilities[:, -1].argmax(axis=1)
    zeros = np.zeros(len(labels), dtype=bool)
    return (
        (fixed, fixed, np.full(len(labels), z.TIMES[-1]), zeros, zeros),
        z.stable_reports(probabilities, labels),
        z.stable_reports(probabilities, labels, allow_revision=risk <= threshold),
    )


def show(rows):
    labels = np.concatenate([y for y, _ in rows])
    print(f"Scored {len(labels):,} trials")
    for index, name in enumerate(POLICIES):
        first, final, latency, revised, wrong = map(
            np.concatenate, zip(*(outputs[index] for _, outputs in rows)),
        )
        recall = recall_score(labels, final, labels=range(4), average=None)
        corrected = ((first != labels) & (final == labels)).mean()
        spoiled = ((first == labels) & (final != labels)).mean()
        print(f"{name}: first BA {balanced_accuracy_score(labels, first):.2%}, "
              f"first latency {latency.mean():.3f}s, final BA {recall.mean():.2%}, "
              f"revised {revised.mean():.2%}, wrong revision {wrong.mean():.2%}, "
              f"net corrected {corrected - spoiled:+.2%}")
        print("  Final recall: " + ", ".join(
            f"{name} {score:.2%}" for name, score in zip(z.CLASSES, recall)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    dataset = z.load_dataset("development")
    subjects = np.array(list(dataset))
    results = []
    outer = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(outer.split(subjects, subjects > 12), 1):
        train, validation = subjects[train_idx], subjects[val_idx]
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + fold)
        inner_outputs = [
            replay(dataset, train[fit], train[calibration], args.epochs, 1000 + 10 * fold + i)
            for i, (fit, calibration) in enumerate(inner.split(train, train > 12), 1)
        ]
        calibration_labels, calibration_probs = map(np.concatenate, zip(*inner_outputs))
        risk_model = fit_risk(calibration_probs, calibration_labels)
        calibration_risk, _ = risks_for_candidates(risk_model, calibration_probs, calibration_labels)
        threshold = threshold_from_inner(calibration_probs, calibration_labels, calibration_risk)

        labels, probabilities = replay(dataset, train, validation, args.epochs, 42 + fold)
        risk, auc = risks_for_candidates(risk_model, probabilities, labels)
        fold_result = (labels, evaluate(labels, probabilities, risk, threshold))
        results.append(fold_result)
        print(f"Fold {fold}: held-out development participants {validation.tolist()}, "
              f"risk cutoff {threshold:.2f}, candidate error AUROC {auc:.3f}", flush=True)
        show([fold_result])
    print("\nPooled development CV", flush=True)
    show(results)


if __name__ == "__main__":
    main()
