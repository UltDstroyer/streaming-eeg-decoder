"""Isolate features, calibration and training loss at the two-second BCI2a deadline."""

import argparse

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import KFold
import torch

import bci2a_comparison as bci
from personalize import fit_personal_head
import zhou2020 as z
from zhou_riemannian import fit_logistic

SECONDS = 2
SAMPLES = SECONDS * bci.RATE
STEP = int(np.searchsorted(bci.TIMES, SECONDS))
OPTIONS = dict(window=bci.WINDOW, stride=bci.STRIDE)
METHODS = (
    "Riemannian prefix + personal logistic",
    "Population CSP prefix + personal logistic",
    "Personal CSP prefix + personal logistic",
    "Population CSP last 500 ms + personal logistic",
    "Population CSP window history + personal logistic",
    "Theta GRU + personal head (original)",
    "Theta GRU hidden state + personal logistic",
    "Theta GRU + personal head (2 s training loss)",
    "CSP-only GRU + personal head",
)


def prefix_features(trials, filters):
    return z.csp_windows(trials[..., :SAMPLES], filters, window=SAMPLES, stride=SAMPLES)[:, 0]


def csp_predictions(data, training, validation, filters):
    guesses = []
    for subject in validation:
        trials, labels, days = data[subject]
        earlier, later = days == 1, days == 6
        personal = z.fit_population_csp(training, (subject,))
        history = z.csp_windows(trials[..., :SAMPLES], filters, **OPTIONS)
        representations = (
            prefix_features(trials, filters),
            prefix_features(trials, personal),
            history[:, -1],
            history.reshape(len(trials), -1),
        )
        guesses.append([
            fit_logistic(features[earlier], labels[earlier]).predict(features[later])
            for features in representations
        ])
    return np.concatenate(guesses, axis=1)


def gru_predictions(model, data, validation, theta, *, refit_logistic=False):
    filters, scaler, gru, head = model
    predictions, logistic = [], []
    for subject in validation:
        trials, labels, days = data[subject]
        earlier, later = days == 1, days == 6
        values = z.decoder_features(trials, filters, None if theta is None else theta[subject], **OPTIONS)
        values = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
        with torch.no_grad():
            hidden, _ = gru(torch.from_numpy(values))
        personal_head = fit_personal_head(head, hidden[earlier], labels[earlier])
        with torch.inference_mode():
            predictions.append(personal_head(hidden[later, STEP]).argmax(dim=-1).numpy())
        if refit_logistic:
            embedding = hidden[:, STEP].numpy()
            classifier = fit_logistic(embedding[earlier], labels[earlier])
            logistic.append(classifier.predict(embedding[later]))
    combined = np.concatenate(predictions)
    return (combined, np.concatenate(logistic)) if refit_logistic else (combined,)


def show(labels, guesses):
    print(f"{len(labels):,} second-session development trials at 2 s")
    print(f"{'Model':<52} {'Balanced':>8} {'Left':>8} {'Right':>8} {'Feet':>8} {'Tongue':>8}")
    for name, guess in zip(METHODS, guesses):
        recalls = recall_score(labels, guess, labels=range(4), average=None)
        values = (balanced_accuracy_score(labels, guess), *recalls)
        print(f"{name:<52}" + "".join(f" {value:>8.2%}" for value in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    data, theta = bci.load_dataset("development")
    training = bci.training_sessions(data)
    train_theta = {subject: theta[subject][data[subject][2] == 1] for subject in data}
    subjects = np.array(list(data))
    results = []
    for fold, (train_idx, val_idx) in enumerate(KFold(4, shuffle=True, random_state=42).split(subjects), 1):
        train, validation = subjects[train_idx], subjects[val_idx]
        seed = 42 + fold
        original = z.train_population(training, train, args.epochs, seed, theta=train_theta, **OPTIONS)
        fixed_loss = z.train_population(
            training, train, args.epochs, seed, theta=train_theta, loss_step=STEP, **OPTIONS,
        )
        no_theta = z.train_population(training, train, args.epochs, seed, **OPTIONS)
        geometry = bci.riemannian_predictions(data, training, train, validation, SECONDS)[2]
        csp = csp_predictions(data, training, validation, original[0])
        labels = np.concatenate([data[s][1][data[s][2] == 6] for s in validation])
        guesses = np.vstack((
            geometry, *csp,
            *gru_predictions(original, data, validation, theta, refit_logistic=True),
            *gru_predictions(fixed_loss, data, validation, theta),
            *gru_predictions(no_theta, data, validation, None),
        ))
        results.append((labels, guesses))
        print(f"Fold {fold}, participants {validation.tolist()}", flush=True)
        show(labels, guesses)
    labels, guesses = zip(*results)
    print("\nPooled development CV", flush=True)
    show(np.concatenate(labels), np.concatenate(guesses, axis=1))


if __name__ == "__main__":
    main()
