"""Compare personalized CSP and covariance sequences at the two-second deadline."""

import argparse

import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch

import bci2a_comparison as bci
import zhou2020 as z
from zhou_riemannian import fit_logistic, riemannian_mean, shrunk_covariances, tangent_vectors

SAMPLES = 2 * bci.RATE
ENDS = np.arange(bci.WINDOW, SAMPLES + 1, bci.STRIDE)
METHODS = (
    "Population CSP + GRU + personal logistic",
    "Aligned personal CSP + GRU + personal logistic",
    "Aligned personal CSP history + personal logistic",
    "Riemannian covariance history + GRU + personal logistic",
    "Riemannian covariance prefix + personal logistic",
)


def align_filters(personal, reference):
    aligned = personal.copy()
    for index in range(0, len(personal), 2):
        group = slice(index, index + 2)
        old, new = reference[group], personal[group]
        similarity = np.abs(old @ new.T) / (
            np.linalg.norm(old, axis=1)[:, None] * np.linalg.norm(new, axis=1)[None, :]
        )
        if similarity[0, 1] + similarity[1, 0] > similarity[0, 0] + similarity[1, 1]:
            aligned[group] = new[::-1]
    return aligned


def csp_sequence(trials, filters):
    return z.csp_windows(trials[..., :SAMPLES], filters, window=bci.WINDOW, stride=bci.STRIDE)


def fit_encoder(features, dataset, subjects, epochs, seed):
    x = np.concatenate([features[s][dataset[s][2] == 1] for s in subjects])
    y = np.concatenate([dataset[s][1][dataset[s][2] == 1] for s in subjects])
    flat = x.reshape(-1, x.shape[-1])
    scaler = StandardScaler().fit(flat)
    scaled = scaler.transform(flat).reshape(x.shape)
    gru, _ = z.b.train_gru(scaled, y, epochs, seed, classes=len(bci.CLASSES))
    return scaler, gru


def encoded_endpoint(values, encoder):
    scaler, gru = encoder
    scaled = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
    with torch.inference_mode():
        hidden, _ = gru(torch.tensor(scaled, dtype=torch.float32))
        return hidden[:, -1].numpy()


def classify(features, labels, earlier, later):
    return fit_logistic(features[earlier], labels[earlier]).predict(features[later])


def covariance_history(trials):
    return np.stack([shrunk_covariances(trials[..., :end]) for end in ENDS], axis=1)


def evaluate_fold(data, training, covariances, personal, train, validation, epochs, seed):
    population = z.fit_population_csp(training, train)
    fold_subjects = np.concatenate((train, validation))
    shared, adapted, geometry = {}, {}, {}
    reference = riemannian_mean(np.concatenate([
        covariances[s][data[s][2] == 1, -1] for s in train
    ]))
    for s in fold_subjects:
        trials = data[s][0]
        shared[s] = csp_sequence(trials, population)
        adapted[s] = csp_sequence(trials, align_filters(personal[s], population))
        geometry[s] = tangent_vectors(covariances[s], reference).astype(np.float32)
    shared_model = fit_encoder(shared, data, train, epochs, seed)
    adapted_model = fit_encoder(adapted, data, train, epochs, seed)
    geometry_model = fit_encoder(geometry, data, train, epochs, seed)

    scores, actual = [], []
    for s in validation:
        _, labels, days = data[s]
        earlier, later = days == 1, days == 6
        candidates = (
            encoded_endpoint(shared[s], shared_model),
            encoded_endpoint(adapted[s], adapted_model),
            adapted[s].reshape(len(labels), -1),
            encoded_endpoint(geometry[s], geometry_model),
        )
        guesses = [classify(values, labels, earlier, later) for values in candidates]
        # The reference comparator learns its tangent origin on the person's first session.
        endpoint = covariances[s][:, -1]
        personal_reference = riemannian_mean(endpoint[earlier])
        guesses.append(classify(tangent_vectors(endpoint, personal_reference), labels, earlier, later))
        scores.append(guesses)
        actual.append(labels[later])
    return np.concatenate(actual), np.concatenate(scores, axis=1)


def show(labels, predictions):
    print(f"{len(labels):,} balanced evaluation trials at 2 s")
    for name, guess in zip(METHODS, predictions):
        recall = recall_score(labels, guess, labels=range(4), average=None)
        print(f"{name}: {balanced_accuracy_score(labels, guess):.2%}")
        print("  Recall: " + ", ".join(f"{cls} {value:.2%}" for cls, value in zip(bci.CLASSES, recall)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    data, _ = bci.load_dataset("development")
    training = bci.training_sessions(data)
    subjects = np.array(list(data))
    personal = {subject: z.fit_population_csp(training, (subject,)) for subject in subjects}
    covariances = {subject: covariance_history(data[subject][0]) for subject in subjects}
    results = []
    for fold, (train, val) in enumerate(KFold(4, shuffle=True, random_state=42).split(subjects), 1):
        result = evaluate_fold(
            data, training, covariances, personal, subjects[train], subjects[val], args.epochs, 42 + fold,
        )
        results.append(result)
        print(f"Fold {fold}, participants {subjects[val].tolist()}", flush=True)
        show(*result)
    actual, predictions = zip(*results)
    print("\nPooled development CV", flush=True)
    show(np.concatenate(actual), np.concatenate(predictions, axis=1))


if __name__ == "__main__":
    main()
