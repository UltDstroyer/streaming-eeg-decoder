"""Replay participant calibration on development data only."""

import argparse
from copy import deepcopy

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

import benchmark as b

METHODS = ("Frozen CSP + GRU", "Frozen CSP + adaptive head", "Adaptive CSP + adaptive head")
UPDATE_INTERVAL = 5
PRIOR_TRIALS = 12


def features(trials, filters, scaler):
    values = b.csp_features(trials, filters)
    standardized = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
    return torch.as_tensor(standardized, dtype=torch.float32)


def aligned_csp(population, filters, history, labels):
    covariances = b.trial_covariances(history)
    blended = []
    for cls, prior in enumerate(population):
        observed = covariances[labels == cls]
        blended.append((PRIOR_TRIALS * prior + observed.sum(axis=0)) / (PRIOR_TRIALS + len(observed)))
    adapted = b.csp_from_covariances(*blended)
    # Match within the two components from each end of the CSP spectrum.
    for group in (slice(0, 2), slice(2, 4)):
        old, new = filters[group], adapted[group]
        similarity = np.abs(old @ new.T) / (
            np.linalg.norm(old, axis=1)[:, None] * np.linalg.norm(new, axis=1)[None, :]
        )
        _, order = linear_sum_assignment(similarity, maximize=True)
        adapted[group] = new[order]
    return adapted


def recalibrate_head(gru, population_head, trials, labels, filters, scaler):
    with torch.no_grad():
        hidden, _ = gru(features(trials, filters, scaler))
    return fit_personal_head(population_head, hidden, labels)


def fit_personal_head(population_head, hidden, labels):
    head = deepcopy(population_head)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.01)
    targets = torch.as_tensor(np.broadcast_to(labels[:, None], hidden.shape[:2]).copy())
    weights = torch.as_tensor(len(labels) / (2 * np.bincount(labels)), dtype=torch.float32)
    anchors = tuple(p.detach() for p in population_head.parameters())
    for _ in range(15):
        optimizer.zero_grad()
        loss = F.cross_entropy(head(hidden).transpose(1, 2), targets, weight=weights)
        penalty = sum((p - anchor).square().mean() for p, anchor in zip(head.parameters(), anchors))
        (loss + 0.1 * penalty).backward()
        optimizer.step()
    return head


def replay(trials, labels, population, filters, scaler, gru, population_head):
    outputs = [[] for _ in METHODS]
    calibrated = []
    # The loader orders each participant by run, then annotation onset.
    for start in range(0, len(labels), UPDATE_INTERVAL):
        stop = start + UPDATE_INTERVAL
        history, history_labels = trials[:start], labels[:start]
        ready = np.all(np.bincount(history_labels, minlength=2) >= 2)
        calibrated.extend([ready] * len(labels[start:stop]))
        heads = [population_head] * len(METHODS)
        spatial = [filters] * len(METHODS)
        if ready:
            spatial[2] = aligned_csp(population, filters, history, history_labels)
            for method in (1, 2):
                heads[method] = recalibrate_head(
                    gru, population_head, history, history_labels, spatial[method], scaler,
                )
        with torch.inference_mode():
            shared, _ = gru(features(trials[start:stop], filters, scaler))
            adapted = shared
            if ready:
                adapted, _ = gru(features(trials[start:stop], spatial[2], scaler))
            for method, hidden in enumerate((shared, shared, adapted)):
                probabilities = heads[method](hidden).softmax(dim=-1).numpy()[:, :, 1]
                decisions, times = b.stability_decisions(probabilities)
                outputs[method].append(np.column_stack((decisions, times)))
    return np.stack([np.concatenate(rows) for rows in outputs]), np.array(calibrated)


def summarize(predictions, labels):
    return np.array([
        (balanced_accuracy_score(labels, decisions), times.mean(), (times < b.TIMES[-1]).mean())
        for decisions, times in predictions.transpose(0, 2, 1)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-subjects", type=int, default=len(b.DEV))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or not 2 <= args.folds <= args.dev_subjects <= len(b.DEV):
        parser.error("Require positive epochs and 2 <= folds <= dev-subjects <= available subjects.")
    trials, labels, groups = b.load_trials(b.DEV[:args.dev_subjects], partition="development")
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=42)
    summaries = {name: [] for name in ("All trials", "After calibration begins", "Final 15 trials per participant")}
    for fold, (train, validation) in enumerate(cv.split(trials, labels, groups), 1):
        if np.intersect1d(groups[train], groups[validation]).size:
            raise RuntimeError("A participant crossed the fold boundary.")
        train_trials, train_labels = trials[train], labels[train]
        covariances = b.trial_covariances(train_trials)
        population = tuple(covariances[train_labels == cls].mean(axis=0) for cls in (0, 1))
        filters = b.csp_from_covariances(*population)
        raw_features = b.csp_features(train_trials, filters)
        width = raw_features.shape[-1]
        scaler = StandardScaler().fit(raw_features.reshape(-1, width))
        train_features = scaler.transform(raw_features.reshape(-1, width)).reshape(raw_features.shape)
        gru, population_head = b.train_gru(train_features, train_labels, args.epochs, 42 + fold)
        gru.requires_grad_(False)

        fold_outputs, fold_labels, fold_calibrated, final_trials = [], [], [], []
        for participant in np.unique(groups[validation]):
            indices = validation[groups[validation] == participant]
            output, calibrated = replay(
                trials[indices], labels[indices], population, filters, scaler, gru, population_head,
            )
            fold_outputs.append(output)
            fold_labels.append(labels[indices])
            fold_calibrated.append(calibrated)
            final_trials.append(np.arange(len(indices)) >= len(indices) - 15)
        predictions = np.concatenate(fold_outputs, axis=1)
        actual = np.concatenate(fold_labels)
        masks = (np.ones(len(actual), dtype=bool), np.concatenate(fold_calibrated), np.concatenate(final_trials))
        print(f"Fold {fold}, {len(actual)} trials", flush=True)
        for (name, rows), mask in zip(summaries.items(), masks):
            rows.append(summarize(predictions[:, mask], actual[mask]))
            print(f"  {name} ({mask.sum()}): {rows[-1].round(5).tolist()}", flush=True)

    for name, rows in summaries.items():
        print(f"\n{name} (mean ± fold SD)")
        for method, mean, sd in zip(METHODS, np.mean(rows, axis=0), np.std(rows, axis=0, ddof=1)):
            print(f"  {method}: {mean[0]:.2%} ± {sd[0]*100:.2f} pp, "
                  f"{mean[1]:.3f} ± {sd[1]:.3f} s, {mean[2]:.2%} early")


if __name__ == "__main__":
    main()
