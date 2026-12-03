"""Test two-second Riemannian covariance decoding on Zhou development data."""

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold

import zhou2020 as z
from zhou_theta_gate import load_theta

SECONDS = 2
METHODS = (
    "Riemannian + population logistic, trailing 500 ms",
    "Riemannian + personalized logistic, trailing 500 ms",
    "Riemannian + population logistic, 2 s prefix",
    "Riemannian + personalized logistic, 2 s prefix",
    "CSP + theta + personalized GRU",
)


def shrunk_covariances(trials):
    covariances = z.b.trial_covariances(trials.astype(np.float64))
    channels = trials.shape[1]
    return .9 * covariances + (.1 / channels) * np.eye(channels)


def spectral_transform(matrices, function):
    eigenvalues, eigenvectors = np.linalg.eigh(matrices)
    return (eigenvectors * function(eigenvalues)[..., None, :]) @ eigenvectors.swapaxes(-1, -2)


def riemannian_mean(matrices, tolerance=1e-7, max_iterations=40):
    """Affine-invariant Fréchet mean of the training covariances."""
    mean = matrices.mean(axis=0)
    for _ in range(max_iterations):
        inverse_root = spectral_transform(mean, lambda x: x ** -.5)
        tangent = spectral_transform(inverse_root @ matrices @ inverse_root, np.log).mean(axis=0)
        if np.linalg.norm(tangent) < tolerance:
            return mean
        root = spectral_transform(mean, np.sqrt)
        mean = root @ spectral_transform(tangent, np.exp) @ root
        mean = (mean + mean.T) / 2
    raise RuntimeError("The Riemannian mean did not reach the requested tolerance.")


def tangent_vectors(covariances, reference):
    whitening = spectral_transform(reference, lambda x: x ** -.5)
    logarithms = spectral_transform(whitening @ covariances @ whitening, np.log)
    rows, columns = np.triu_indices(len(reference))
    return logarithms[..., rows, columns] * np.where(rows == columns, 1., np.sqrt(2.))


def fit_logistic(features, labels):
    return LogisticRegression(C=1, max_iter=1000).fit(features, labels)


def covariance_predictions(covariances, dataset, train, validation):
    training_cov = np.concatenate([covariances[subject] for subject in train])
    reference = riemannian_mean(training_cov)
    features = tangent_vectors(training_cov, reference)
    training_labels = np.concatenate([dataset[subject][1] for subject in train])
    population = fit_logistic(features, training_labels)
    frozen, personalized = [], []
    for subject in validation:
        _, labels, days = dataset[subject]
        values = tangent_vectors(covariances[subject], reference)
        calibration, evaluation = days <= 5, days >= 6
        personal = fit_logistic(values[calibration], labels[calibration])
        frozen.append(population.predict(values[evaluation]))
        personalized.append(personal.predict(values[evaluation]))
    return np.concatenate(frozen), np.concatenate(personalized)


def show(labels, guesses):
    print(f"{len(labels):,} trials scored at {SECONDS} s")
    for name, decisions in zip(METHODS, guesses):
        score = balanced_accuracy_score(labels, decisions)
        recall = recall_score(labels, decisions, labels=range(len(z.CLASSES)), average=None)
        print(f"{name}: {score:.2%} balanced accuracy")
        print("  Recall: " + ", ".join(
            f"{label} {value:.2%}" for label, value in zip(z.CLASSES, recall)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    dataset = z.load_dataset("development")
    theta = load_theta(dataset, all_days=True)
    end = SECONDS * z.RATE
    covariances = [
        {subject: shrunk_covariances(trials[..., start:end])
         for subject, (trials, _, _) in dataset.items()}
        for start in (end - z.WINDOW, 0)
    ]
    subjects = np.array(list(dataset))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    step = int(np.searchsorted(z.TIMES, SECONDS))
    results = []
    for fold, (fit, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        train, validation = subjects[fit], subjects[val]
        guesses = [decisions for matrices in covariances
                   for decisions in covariance_predictions(matrices, dataset, train, validation)]
        gru = z.train_population(dataset, train, args.epochs, 42 + fold, theta=theta)
        replayed = z.replay_probabilities(gru, dataset, validation, theta=theta)
        labels = np.concatenate([actual for actual, _ in replayed])
        guesses.append(np.concatenate([heads[1][:, step].argmax(axis=-1) for _, heads in replayed]))
        results.append((labels, np.stack(guesses)))
        print(f"Fold {fold}", flush=True)
        show(*results[-1])
    print("\nPooled development CV", flush=True)
    show(np.concatenate([labels for labels, _ in results]),
         np.concatenate([guesses for _, guesses in results], axis=1))


if __name__ == "__main__":
    main()
