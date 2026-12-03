"""Two-second filter-bank CSP and compact FBCNet-style Zhou baselines."""

import argparse

import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn

import zhou2020 as z
from personalize import fit_personal_head

SECONDS = 2
BANDS = ((8, 12), (12, 16), (16, 22), (22, 30))
METHODS = (
    "Filter-bank CSP + population LDA",
    "Filter-bank CSP + personalized LDA",
    "FBCNet-style + population head",
    "FBCNet-style + personalized head",
)


def filterbank(trials):
    prefix = trials[..., :SECONDS * z.RATE]
    return np.stack([
        sosfilt(butter(4, band, fs=z.RATE, btype="bandpass", output="sos"), prefix, axis=-1)
        .astype(np.float32)
        for band in BANDS
    ], axis=1)


def fit_filterbank_csp(data, labels):
    filters = []
    for band in range(data.shape[1]):
        covariances = z.b.trial_covariances(data[:, band])
        filters.append(np.vstack([
            z.b.csp_from_covariances(
                covariances[labels == target].mean(axis=0),
                covariances[labels != target].mean(axis=0),
            )[[0, -1]] for target in range(len(z.CLASSES))
        ]))
    return filters


def filterbank_csp_features(data, filters):
    length = data.shape[-1]
    return np.concatenate([
        z.b.csp_features(data[:, band], weights, window=length, stride=length)[:, 0]
        for band, weights in enumerate(filters)
    ], axis=-1)


class FilterBankEncoder(nn.Module):
    def __init__(self, bands, channels):
        super().__init__()
        self.spatial = nn.Conv2d(bands, 8 * bands, (channels, 1), groups=bands, bias=False)
        self.norm = nn.BatchNorm2d(8 * bands)
        self.activation = nn.SiLU()
        self.width = 4 * 8 * bands

    def forward(self, x):
        x = self.activation(self.norm(self.spatial(x))).squeeze(2)
        blocks = x.reshape(x.shape[0], x.shape[1], 4, -1)
        return blocks.var(dim=-1, correction=0).clamp_min(1e-6).log().flatten(1)

    @torch.no_grad()
    def constrain(self):
        weights = self.spatial.weight
        norm = weights.flatten(1).norm(dim=1).clamp_min(2)
        weights.mul_((2 / norm)[:, None, None, None])


def train_fbcnet(data, labels, epochs, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    values = torch.from_numpy(data)
    targets = torch.as_tensor(labels, dtype=torch.long)
    # Calculate a training-only input scale without materializing another full tensor.
    squared_sum = np.zeros(values.shape[1:3], dtype=np.float64)
    for batch in values.split(128):
        squared_sum += batch.square().sum(dim=(0, 3)).numpy()
    scale = torch.tensor(
        np.sqrt(squared_sum / (len(values) * values.shape[-1])).clip(1e-12),
        dtype=torch.float32,
    )[None, ..., None]
    encoder = FilterBankEncoder(values.shape[1], values.shape[2])
    head = nn.Linear(encoder.width, len(z.CLASSES))
    optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=.003)
    for _ in range(epochs):
        for batch in torch.randperm(len(values)).split(64):
            optimizer.zero_grad()
            logits = head(encoder(values[batch] / scale))
            nn.functional.cross_entropy(logits, targets[batch]).backward()
            optimizer.step()
            encoder.constrain()
    encoder.eval()
    head.eval()
    return encoder, head, scale


def shrinkage_lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def replay(train, validation, bands, dataset, epochs, seed):
    bank = np.concatenate([bands[subject] for subject in train])
    targets = np.concatenate([dataset[subject][1] for subject in train])
    filters = fit_filterbank_csp(bank, targets)
    population_lda = shrinkage_lda().fit(filterbank_csp_features(bank, filters), targets)
    encoder, head, scale = train_fbcnet(bank, targets, epochs, seed)

    actual, predictions = [], []
    for subject in validation:
        _, labels, days = dataset[subject]
        calibration, evaluation = days <= 5, days >= 6
        values = bands[subject]
        features = filterbank_csp_features(values, filters)
        personal_lda = shrinkage_lda().fit(features[calibration], labels[calibration])
        with torch.no_grad():
            encoded = torch.cat([
                encoder(batch / scale) for batch in torch.from_numpy(values).split(128)
            ])
        personal_head = fit_personal_head(head, encoded[calibration, None, :], labels[calibration])
        with torch.inference_mode():
            choices = np.stack([
                population_lda.predict(features[evaluation]),
                personal_lda.predict(features[evaluation]),
                head(encoded[evaluation]).argmax(dim=1).numpy(),
                personal_head(encoded[evaluation]).argmax(dim=1).numpy(),
            ])
        predictions.append(choices)
        actual.append(labels[evaluation])
    return np.concatenate(actual), np.concatenate(predictions, axis=1)


def show(labels, predictions):
    print(f"{len(labels):,} scored trials at {SECONDS} s")
    for name, choices in zip(METHODS, predictions):
        score = balanced_accuracy_score(labels, choices)
        recall = recall_score(labels, choices, labels=range(len(z.CLASSES)), average=None)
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
    bands = {subject: filterbank(trials) for subject, (trials, _, _) in dataset.items()}
    subjects = np.array(list(dataset))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    results = []
    for fold, (train, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        result = replay(subjects[train], subjects[val], bands, dataset, args.epochs, 42 + fold)
        results.append(result)
        print(f"Fold {fold}", flush=True)
        show(*result)
    labels, predictions = zip(*results)
    print("\nPooled development CV", flush=True)
    show(np.concatenate(labels), np.concatenate(predictions, axis=1))


if __name__ == "__main__":
    main()
