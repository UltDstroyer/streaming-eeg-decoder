"""Estimate the risk that the personalized GRU's current report is wrong."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import shin2017 as shin
from stability_reporter import StabilityReporter


def risk_feature_row(recent, report, seconds, report_age, revisions):
    recent_risk = 1 - recent if report else recent
    current_risk = recent_risk[-1]
    return (
        current_risk, recent_risk.mean(), np.ptp(recent_risk),
        recent_risk[-1] - recent_risk[0], float(current_risk > 0.5),
        np.log1p(seconds), np.log1p(report_age), np.log1p(revisions),
    )


def report_features(probabilities, times):
    """Return causal features, report classes, trial indexes and decision steps."""
    features, reports, trials, steps = [], [], [], []
    for trial, sequence in enumerate(probabilities):
        reporter = StabilityReporter()
        recent_step = 0
        revision_count = 0
        for step, p_right in enumerate(sequence):
            previous = reporter.reported
            changed = reporter.update(p_right)
            if changed is not None:
                recent_step = step
                revision_count += int(previous is not None)
            report = reporter.reported
            if report is None:
                continue
            recent = sequence[max(0, step - 4):step + 1]
            features.append(risk_feature_row(
                recent, report, times[step], times[step] - times[recent_step], revision_count,
            ))
            reports.append(report)
            trials.append(trial)
            steps.append(step)
    return (
        np.array(features, dtype=float).reshape(-1, 8),
        np.asarray(reports, dtype=int),
        np.asarray(trials, dtype=int),
        np.asarray(steps, dtype=int),
    )


def decoder_replay(x, y, groups, train, evaluation, epochs, seed):
    if np.intersect1d(groups[train], groups[evaluation]).size:
        raise RuntimeError("A participant crossed the decoder training boundary.")
    pipeline = shin.train_population(x[train], y[train], epochs, seed)
    _, probabilities = shin.replay_probabilities(
        pipeline, x[evaluation], y[evaluation], groups[evaluation],
    )
    return probabilities


def replay_rows(x, y, groups, train, evaluation, epochs, seed):
    probabilities = decoder_replay(x, y, groups, train, evaluation, epochs, seed)
    features, reported, trial, steps = report_features(probabilities, shin.TIMES)
    first_update = np.r_[True, trial[1:] != trial[:-1]] if len(trial) else np.zeros(0, dtype=bool)
    return features, (reported != y[evaluation][trial]).astype(int), steps, first_update


def calibration_replays(x, y, groups, fold, train, epochs):
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=100 + fold)
    probabilities, labels = [], []
    for index, (fit, calibration) in enumerate(
        inner.split(x[train], y[train], groups[train]), 1,
    ):
        probabilities.append(decoder_replay(
            x, y, groups, train[fit], train[calibration], epochs, 1000 + 10 * fold + index,
        ))
        labels.append(y[train[calibration]])
    return np.concatenate(probabilities), np.concatenate(labels)


def fit_risk_models(features, targets):
    risk_model = make_pipeline(StandardScaler(), LogisticRegression())
    risk_model.fit(features, targets)
    confidence_model = make_pipeline(StandardScaler(), LogisticRegression())
    confidence_model.fit(features[:, :1], targets)
    return confidence_model, risk_model


def nested_fold(x, y, groups, fold, train, validation, epochs):
    probabilities, labels = calibration_replays(x, y, groups, fold, train, epochs)
    features, reported, trial, _ = report_features(probabilities, shin.TIMES)
    targets = (reported != labels[trial]).astype(int)
    confidence_model, risk_model = fit_risk_models(features, targets)

    features, actual, steps, first = replay_rows(
        x, y, groups, train, validation, epochs, 42 + fold,
    )
    predictions = np.column_stack((
        np.full(len(actual), targets.mean()),
        confidence_model.predict_proba(features[:, :1])[:, 1],
        risk_model.predict_proba(features)[:, 1],
    ))
    return actual, predictions, steps, first


def init_worker(trials, labels, subjects, epochs):
    global DATA, EPOCHS
    DATA = trials, labels, subjects
    EPOCHS = epochs


def solve_fold(job):
    fold, train, validation = job
    result = nested_fold(*DATA, fold, train, validation, EPOCHS)
    actual, predictions, _, _ = result
    print(f"Fold {fold}: {len(set(DATA[2][validation]))} participants, "
          f"{len(actual)} updates, risk AUROC {roc_auc_score(actual, predictions[:, 2]):.3f}",
          flush=True)
    return result


def show_results(results):
    actual, predictions, steps, first = map(np.concatenate, zip(*results))
    print(f"\nDevelopment predictions: {len(actual):,} reported updates")
    print(f"Observed error: {actual.mean():.2%}")
    print("Risk estimate         AUROC      Brier   Balanced accuracy at 50%   Mean predicted error")
    for name, estimate in zip(("Constant", "Confidence only", "Report history"), predictions.T):
        print(f"{name:<20} {roc_auc_score(actual, estimate):>6.3f}"
              f" {brier_score_loss(actual, estimate):>10.4f}"
              f" {balanced_accuracy_score(actual, estimate >= 0.5):>25.2%}"
              f" {estimate.mean():>22.2%}")
    print("\nBy decision time (report history model)")
    print("Time                 Updates      AUROC   Observed error   Mean predicted error")
    time_masks = [("First report", first)]
    time_masks.extend((f"{time} s", steps == np.searchsorted(shin.TIMES, time)) for time in (1, 3, 10))
    for name, mask in time_masks:
        observed, estimate = actual[mask], predictions[mask, 2]
        print(f"{name:<20} {mask.sum():>7,} {roc_auc_score(observed, estimate):>10.3f}"
              f" {observed.mean():>15.2%} {estimate.mean():>22.2%}")

    print("\nCalibration (report history model)")
    print("Predicted risk range   Updates   Mean predicted error   Observed error")
    estimate = predictions[:, 2]
    edges = [0, .2, .3, .4, .5, .6, .8, np.inf]
    for lower, upper in zip(edges, edges[1:]):
        mask = (estimate >= lower) & (estimate < upper)
        if mask.any():
            label = f"{lower:.0%}–{min(upper, 1):.0%}"
            print(f"{label:<22} {mask.sum():>7,} {estimate[mask].mean():>22.2%}"
                  f" {actual[mask].mean():>16.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.epochs < 1 or not 1 <= args.workers <= 5:
        parser.error("Require positive epochs and between one and five workers.")
    data = shin.load_shin("development")
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    jobs = [(fold, train, val) for fold, (train, val) in enumerate(outer.split(*data), 1)]
    if args.workers == 1:
        init_worker(*data, args.epochs)
        results = [solve_fold(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(*data, args.epochs)) as executor:
            results = list(executor.map(solve_fold, jobs))
    show_results(results)


if __name__ == "__main__":
    main()
