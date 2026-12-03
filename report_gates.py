"""Compare report gates at a common first-report latency target on Shin development folds."""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

import shin2017 as shin
from error_risk import calibration_replays, fit_risk_models, report_features

METHODS = ("Stability only", "Stability + confidence", "Stability + learned risk")
TIMES = shin.TIMES


def candidate_updates(probabilities):
    windows = np.lib.stride_tricks.sliding_window_view(probabilities, 3, axis=1)
    low, high = windows.min(axis=-1), windows.max(axis=-1)
    stable = ((low >= 0.5) | (high < 0.5)) & (high - low <= 0.05)
    return np.pad(stable, ((0, 0), (2, 0)))


def score_candidates(models, features, trial, steps, candidates):
    # The ungated stability stream supplies causal history, even when the public gate delays a report.
    keep = candidates[trial, steps]
    scores = []
    for model, inputs in zip(models, (features[:, :1], features)):
        matrix = np.full(candidates.shape, np.inf)
        matrix[trial[keep], steps[keep]] = model.predict_proba(inputs[keep])[:, 1]
        scores.append(matrix)
    return scores


def first_steps(accepted):
    return np.where(accepted.any(axis=1), accepted.argmax(axis=1), len(TIMES) - 1)


def select_threshold(scores, target):
    # Select thresholds using timing only, from the inner out-of-fold streams.
    grid = np.linspace(0, 1, 201)
    mean_times = np.array([TIMES[first_steps(scores <= value)].mean() for value in grid])
    index = np.argmin(np.abs(mean_times - target))
    return grid[index], mean_times[index]


def evaluate_gate(probabilities, labels, accepted):
    choices = (probabilities >= 0.5).astype(int)
    first = first_steps(accepted)
    current = np.full(len(labels), -1)
    wrong_reversal = np.zeros(len(labels), dtype=bool)
    right_reversal = np.zeros(len(labels), dtype=bool)
    for step in range(len(TIMES)):
        next_class = choices[:, step]
        revisions = accepted[:, step] & (current != -1) & (next_class != current)
        wrong_reversal |= revisions & (next_class != labels)
        right_reversal |= revisions & (next_class == labels)
        current[accepted[:, step]] = next_class[accepted[:, step]]
    final = np.where(current == -1, choices[:, -1], current)
    times = TIMES[first]
    early = times < TIMES[-1]
    early_ba = (balanced_accuracy_score(labels[early], choices[np.arange(len(labels)), first][early])
                if np.unique(labels[early]).size == 2 else np.nan)
    return [
        balanced_accuracy_score(labels, choices[np.arange(len(labels)), first]),
        times.mean(), (times <= 1.5).mean(), early.mean(), early_ba,
        balanced_accuracy_score(labels, final), wrong_reversal.mean(), right_reversal.mean(),
    ]


def init_worker(data, epochs, target, measure_latency=False):
    global DATA, EPOCHS, TARGET, MEASURE_LATENCY
    DATA, EPOCHS, TARGET, MEASURE_LATENCY = data, epochs, target, measure_latency


def run_fold(job):
    fold, train, validation = job
    x, y, groups = DATA
    history, history_labels = calibration_replays(x, y, groups, fold, train, EPOCHS)
    features, reported, trial, steps = report_features(history, TIMES)
    targets = (reported != history_labels[trial]).astype(int)
    models = fit_risk_models(features, targets)
    history_scores = score_candidates(models, features, trial, steps, candidate_updates(history))
    settings = [select_threshold(scores, TARGET) for scores in history_scores]

    if np.intersect1d(groups[train], groups[validation]).size:
        raise RuntimeError("A participant crossed the decoder training boundary.")
    pipeline = shin.train_population(x[train], y[train], EPOCHS, 42 + fold)
    _, probabilities = shin.replay_probabilities(
        pipeline, x[validation], y[validation], groups[validation],
    )
    candidates = candidate_updates(probabilities)
    features, _, trial, steps = report_features(probabilities, TIMES)
    eval_scores = score_candidates(models, features, trial, steps, candidates)
    masks = [candidates, *(score <= threshold for score, (threshold, _) in zip(eval_scores, settings))]
    result = np.array([evaluate_gate(probabilities, y[validation], mask) for mask in masks])
    print(f"\nFold {fold}, thresholds and calibration latency: {settings}", flush=True)
    show(result)
    if MEASURE_LATENCY:
        # Serialize the fold model so the CPU timing phase can run alone in the parent.
        subject = int(groups[validation[0]])
        subject_indices = validation[groups[validation] == subject]
        payload = pickle.dumps((pipeline, models, settings, subject, subject_indices))
        return result, payload
    return result


def show(results):
    print("Policy                     First BA  Latency   By 1.5s  Before 10s  Early BA  Final BA  Wrong flip  Right flip",
          flush=True)
    for name, row in zip(METHODS, results):
        first, latency, by_middle, early, early_ba, final, wrong, right = row
        print(f"{name:<26} {first:>7.2%} {latency:>7.3f}s {by_middle:>8.2%} {early:>10.2%}"
              f" {early_ba:>9.2%} {final:>9.2%} {wrong:>11.2%} {right:>11.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--target-latency", type=float, default=1.25)
    parser.add_argument("--measure-latency", action="store_true",
                        help="Measure single-stream CPU latency after cross-validation.")
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.workers <= 5 or not 0.7 <= args.target_latency < 10:
        parser.error("Require positive epochs, one to five workers, and a target from 0.7 to under 10 seconds.")
    data = shin.load_shin("development")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    jobs = [(fold, train, val) for fold, (train, val) in enumerate(cv.split(*data), 1)]
    worker_args = (data, args.epochs, args.target_latency, args.measure_latency)
    if args.workers == 1:
        init_worker(*worker_args)
        results = [run_fold(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=worker_args) as executor:
            results = list(executor.map(run_fold, jobs))
    if args.measure_latency:
        from gate_latency import benchmark_latency
        results, payloads = zip(*results)
    print("\nDevelopment fold means", flush=True)
    averages = np.mean(results, axis=0)
    show(averages)
    if args.measure_latency:
        benchmark_latency(data, payloads, averages[:, 1])


if __name__ == "__main__":
    main()
