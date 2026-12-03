"""Fold-local feature extractors for trailing EEG windows."""

import numpy as np

SENSORIMOTOR_CHANNELS = ("FC3", "FC4", "C3", "CZ", "C4", "CP3", "CP4")


def trailing_windows(trials, window, stride):
    windows = np.lib.stride_tricks.sliding_window_view(trials, window, axis=-1)
    return windows[:, :, ::stride, :].swapaxes(1, 2)


def tangent_features(train, evaluation):
    def covariance(windows):
        width = windows.shape[-2]
        centered = windows - windows.mean(axis=-1, keepdims=True)
        matrix = centered @ centered.swapaxes(-1, -2)
        trace = np.trace(matrix, axis1=-2, axis2=-1)
        normalized = matrix / np.maximum(trace[..., None, None], 1e-30)
        return 0.9 * normalized + (0.1 / width) * np.eye(width)

    train_covariance = covariance(train)
    reference = train_covariance.mean(axis=(0, 1))
    eigenvalues, vectors = np.linalg.eigh(reference)
    whitening = (vectors * eigenvalues ** -0.5) @ vectors.T
    rows, columns = np.triu_indices(len(reference))
    weights = np.where(rows == columns, 1.0, np.sqrt(2.0))

    def project(matrices):
        eigenvalues, vectors = np.linalg.eigh(whitening @ matrices @ whitening)
        log_matrix = (vectors * np.log(eigenvalues)[..., None, :]) @ vectors.swapaxes(-1, -2)
        return log_matrix[..., rows, columns] * weights

    return project(train_covariance), project(covariance(evaluation))


def convolutional_features(train, evaluation, labels, seed, epochs):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    scale = np.maximum(np.sqrt(np.mean(train ** 2, axis=(0, 1, 3))), 1e-12)[None, None, :, None]
    train = torch.from_numpy(np.ascontiguousarray(train / scale))
    evaluation = torch.from_numpy(np.ascontiguousarray(evaluation / scale))
    targets = torch.as_tensor(labels, dtype=torch.long)
    channels = train.shape[-2]
    encoder = nn.Sequential(
        nn.Conv2d(1, 4, (1, 17), padding=(0, 8), bias=False),
        nn.BatchNorm2d(4),
        nn.Conv2d(4, 8, (channels, 1), groups=4, bias=False),
        nn.BatchNorm2d(8),
        nn.ELU(),
        nn.AvgPool2d((1, 4)),
        nn.Conv2d(8, 8, (1, 5), padding=(0, 2), groups=8, bias=False),
        nn.Conv2d(8, 8, 1, bias=False),
        nn.BatchNorm2d(8),
        nn.ELU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
    )
    head = nn.Linear(8, 2)
    optimizer = torch.optim.Adam([*encoder.parameters(), *head.parameters()], lr=0.003)
    for _ in range(epochs):
        # Sample one decision window per trial per epoch.
        for trials in torch.randperm(len(train)).split(128):
            steps = torch.randint(train.shape[1], (len(trials),))
            optimizer.zero_grad()
            embedding = encoder(train[trials, steps].unsqueeze(1))
            nn.functional.cross_entropy(head(embedding), targets[trials]).backward()
            optimizer.step()

    encoder.eval()
    with torch.inference_mode():
        outputs = []
        for windows in (train, evaluation):
            flat = windows.flatten(0, 1)
            embeddings = torch.cat([encoder(batch.unsqueeze(1)) for batch in flat.split(512)])
            outputs.append(embeddings.reshape(*windows.shape[:2], -1).numpy())
    return tuple(outputs)
