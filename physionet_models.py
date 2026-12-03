"""Compare personalized two-second models on the first PhysioNet dataset."""

import argparse

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch

import benchmark as b
from bci2a_adapted_gru import align_filters
from personalize import fit_personal_head
from zhou_riemannian import fit_logistic, riemannian_mean, shrunk_covariances, tangent_vectors

END = 2 * b.RATE
STEP = int(np.searchsorted(b.TIMES, 2.))
METHODS = (
    "Population CSP history + personalized logistic",
    "Aligned personal CSP history + personalized logistic",
    "Aligned personal CSP + GRU + personalized logistic",
    "Population CSP + theta + personalized GRU head",
    "Riemannian covariance + personalized logistic",
)


def subject_data():
    trials, labels, groups, runs, theta = b.load_trials(
        b.DEV, partition="development", include_run_theta=True,
    )
    return {
        int(person): (trials[groups == person], labels[groups == person],
                      runs[groups == person] != b.RUNS[-1], theta[groups == person])
        for person in np.unique(groups)
    }


def csp_history(trials, filters):
    return b.csp_features(trials[..., :END], filters).astype(np.float32)


def theta_history(trials, filters, theta):
    windows = b.csp_features(trials, filters).astype(np.float32)
    frontal = np.where(np.isfinite(theta), theta, 0).astype(np.float32)
    return np.concatenate((windows, frontal[..., None]), axis=-1)


def train_encoder(features, data, train, epochs, seed):
    x = np.concatenate([features[s][data[s][2]] for s in train])
    labels = np.concatenate([data[s][1][data[s][2]] for s in train])
    flat = x.reshape(-1, x.shape[-1])
    scaler = StandardScaler().fit(flat)
    gru, head = b.train_gru(scaler.transform(flat).reshape(x.shape), labels, epochs, seed)
    return scaler, gru, head


def embeddings(encoder, features):
    scaler, gru, _ = encoder
    x = scaler.transform(features.reshape(-1, features.shape[-1])).reshape(features.shape)
    with torch.no_grad():
        hidden, _ = gru(torch.tensor(x, dtype=torch.float32))
    return hidden


def classify(values, labels, calibration):
    return fit_logistic(values[calibration], labels[calibration]).predict(values[~calibration])


def evaluate(data, personal, train, validation, epochs, seed):
    train_x = np.concatenate([data[s][0][data[s][2]] for s in train])
    train_y = np.concatenate([data[s][1][data[s][2]] for s in train])
    reference = b.fit_csp(train_x, train_y)
    del train_x
    adapted, with_theta = {}, {}
    for subject in np.concatenate((train, validation)):
        x, _, _, theta = data[subject]
        adapted[subject] = csp_history(x, align_filters(personal[subject], reference))
        with_theta[subject] = theta_history(x, reference, theta)
    adapted_encoder = train_encoder(adapted, data, train, epochs, seed)
    theta_encoder = train_encoder(with_theta, data, train, epochs, seed)
    actual, predictions = [], []
    for subject in validation:
        x, labels, calibration, _ = data[subject]
        population = csp_history(x, reference).reshape(len(x), -1)
        history = adapted[subject].reshape(len(x), -1)
        adapted_endpoint = embeddings(adapted_encoder, adapted[subject])[:, -1].numpy()
        hidden = embeddings(theta_encoder, with_theta[subject])
        head = fit_personal_head(theta_encoder[2], hidden[calibration], labels[calibration])
        with torch.inference_mode():
            theta_decisions = head(hidden[~calibration, STEP]).argmax(dim=-1).numpy()
        covariance = shrunk_covariances(x[..., :END])
        own_reference = riemannian_mean(covariance[calibration])
        geometry = tangent_vectors(covariance, own_reference)
        predictions.append((
            classify(population, labels, calibration),
            classify(history, labels, calibration),
            classify(adapted_endpoint, labels, calibration),
            theta_decisions,
            classify(geometry, labels, calibration),
        ))
        actual.append(labels[~calibration])
    return np.concatenate(actual), np.concatenate(predictions, axis=1)


def show(labels, predictions):
    print(f"{len(labels):,} third-run development trials at 2 s")
    for name, decisions in zip(METHODS, predictions):
        score = balanced_accuracy_score(labels, decisions)
        left, right = recall_score(labels, decisions, labels=[0, 1], average=None)
        print(f"{name}: {score:.2%} balanced accuracy, {left:.2%} left recall, {right:.2%} right recall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    data = subject_data()
    subjects = np.array(list(data))
    personal = {s: b.fit_csp(data[s][0][data[s][2]], data[s][1][data[s][2]]) for s in subjects}
    results = []
    for fold, (fit, val) in enumerate(KFold(5, shuffle=True, random_state=42).split(subjects), 1):
        result = evaluate(data, personal, subjects[fit], subjects[val], args.epochs, 42 + fold)
        results.append(result)
        print(f"Fold {fold}, {len(val)} development participants", flush=True)
        show(*result)
    labels, guesses = zip(*results)
    print("\nPooled PhysioNet development CV", flush=True)
    show(np.concatenate(labels), np.concatenate(guesses, axis=1))


if __name__ == "__main__":
    main()
