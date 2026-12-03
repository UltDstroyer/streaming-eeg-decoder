"""Time the two BCI2a decoders on single-stream, 100 ms EEG packets."""

from time import perf_counter_ns

import numpy as np
from scipy.io import loadmat
from scipy.signal import sosfilt
from sklearn.model_selection import KFold
import torch

import bci2a_comparison as bci
import zhou2020 as z
from personalize import fit_personal_head
from zhou_riemannian import (
    fit_logistic, riemannian_mean, shrunk_covariances, spectral_transform, tangent_vectors,
)

METHODS = ("Riemannian + personalized logistic", "CSP + theta + personalized GRU")


def initial_filter(sos, before_cue):
    state = np.zeros((len(sos), before_cue.shape[0], 2))
    return sosfilt(sos, before_cue, axis=-1, zi=state)


def raw_trials(subject, selected):
    if subject not in bci.DEVELOPMENT_SUBJECTS:
        raise PermissionError("The timing replay only opens development recordings.")
    folder = z.b.ROOT / "data" / "bci2a" / "development"
    path = bci.recording_path(folder, subject, "E")
    blocks = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["data"])["data"]
    index = 0
    for block in blocks:
        for onset in np.atleast_1d(block.trial).astype(int) - 1:
            if index in selected:
                cue = onset + 2 * bci.RATE
                samples = block.X[:, :22].T
                _, imagery_state = initial_filter(bci.IMAGERY_BAND, samples[:, :cue])
                pre_theta, theta_state = initial_filter(bci.THETA_BAND, samples[[0, 3], :cue])
                baseline = np.mean(pre_theta[:, onset:cue] ** 2)
                yield index, samples[:, cue:cue + 4 * bci.RATE], imagery_state, theta_state, baseline
            index += 1


def deadline_cost(costs, packet):
    backlog = 0.
    for cost in costs[:packet - 1]:
        backlog = max(0., backlog + cost - 100.)
    return backlog + costs[packet - 1]


def fit_geometry(data, labels):
    models = {}
    indices = np.triu_indices(data.shape[1])
    weights = np.where(indices[0] == indices[1], 1., np.sqrt(2.))
    for seconds in bci.HORIZONS:
        covariance = shrunk_covariances(data[..., :seconds * bci.RATE])
        reference = riemannian_mean(covariance)
        classifier = fit_logistic(tangent_vectors(covariance, reference), labels)
        whitening = spectral_transform(reference, lambda x: x ** -.5)
        models[seconds] = reference, whitening, classifier, indices, weights
    return models


def time_geometry(samples, state, models):
    costs, predictions = [], []
    channels = samples.shape[0]
    moment = np.zeros((channels, channels))
    sums = np.zeros(channels)
    identity = .1 / channels * np.eye(channels)
    for end in range(bci.STRIDE, samples.shape[-1] + 1, bci.STRIDE):
        start = perf_counter_ns()
        filtered, state = sosfilt(bci.IMAGERY_BAND, samples[:, end - bci.STRIDE:end], axis=-1, zi=state)
        # Match the offline float32 filter output, then accumulate moments in float64.
        filtered = filtered.astype(np.float32).astype(np.float64)
        sums += filtered.sum(axis=-1)
        moment += filtered @ filtered.T
        if end in (2 * bci.RATE, 4 * bci.RATE):
            _, whitening, classifier, indices, weights = models[end // bci.RATE]
            mean = sums / end
            covariance = moment / end - np.outer(mean, mean)
            covariance = .9 * covariance / max(np.trace(covariance), 1e-30) + identity
            logarithm = spectral_transform(whitening @ covariance @ whitening, np.log)
            features = logarithm[indices] * weights
            predictions.append(int(classifier.classes_[(classifier.coef_ @ features + classifier.intercept_).argmax()]))
        costs.append((perf_counter_ns() - start) / 1e6)
    return predictions, costs


@torch.inference_mode()
def time_gru(samples, state, theta_state, baseline, pipeline, head):
    filters, scaler, gru, _ = pipeline
    trailing = np.empty((samples.shape[0], 0), dtype=np.float32)
    theta_ring = np.empty(0)
    hidden = None
    costs, predictions = [], []
    for end in range(bci.STRIDE, samples.shape[-1] + 1, bci.STRIDE):
        start = perf_counter_ns()
        packet = samples[:, end - bci.STRIDE:end]
        filtered, state = sosfilt(bci.IMAGERY_BAND, packet, axis=-1, zi=state)
        theta, theta_state = sosfilt(bci.THETA_BAND, packet[[0, 3]], axis=-1, zi=theta_state)
        trailing = np.concatenate((trailing, filtered.astype(np.float32)), axis=1)[:, -bci.WINDOW:]
        theta_ring = np.concatenate((theta_ring, np.mean(theta ** 2, axis=0)))[-2 * bci.RATE:]
        if end >= bci.WINDOW:
            variance = (filters @ trailing).var(axis=-1)
            logvar = np.log(np.maximum(variance / max(variance.sum(), 1e-30), 1e-12))
            change = 0.
            if end >= 2 * bci.RATE:
                change = 10 * np.log10(max(theta_ring.mean(), 1e-30) / max(baseline, 1e-30))
            features = np.append(logvar, change).astype(np.float32)
            features -= scaler.mean_
            features /= scaler.scale_
            output, hidden = gru(torch.from_numpy(features).view(1, 1, -1), hidden)
            if end in (2 * bci.RATE, 4 * bci.RATE):
                predictions.append(int(head(output[0, -1]).argmax().item()))
        costs.append((perf_counter_ns() - start) / 1e6)
    return predictions, costs


def main():
    data, theta = bci.load_dataset("development")
    training = bci.training_sessions(data)
    training_theta = {subject: theta[subject][data[subject][2] == 1] for subject in data}
    subjects = np.array(list(data))
    train, validation = next(KFold(4, shuffle=True, random_state=42).split(subjects))
    options = dict(window=bci.WINDOW, stride=bci.STRIDE)
    pipeline = z.train_population(training, subjects[train], 5, 43, theta=training_theta, **options)
    filters, scaler, gru, population_head = pipeline
    torch.set_num_threads(1)
    timings = [[[] for _ in bci.HORIZONS] for _ in METHODS]
    trials = 0
    for subject in subjects[validation]:
        x, labels, days = data[subject]
        earlier, later = days == 1, days == 6
        values = z.decoder_features(x, filters, theta[subject], **options)
        values = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
        with torch.no_grad():
            hidden, _ = gru(torch.from_numpy(values))
        head = fit_personal_head(population_head, hidden[earlier], labels[earlier])
        models = fit_geometry(x[earlier], labels[earlier])
        selected = set(np.linspace(0, later.sum() - 1, 24, dtype=int))
        reference_gru = head(hidden[later][:, np.searchsorted(bci.TIMES, bci.HORIZONS)]).argmax(dim=-1).tolist()
        reference_geometry = [
            models[h][2].predict(tangent_vectors(shrunk_covariances(x[later, :, :h * bci.RATE]), models[h][0]))
            for h in bci.HORIZONS
        ]
        for i, samples, state, theta_state, baseline in raw_trials(subject, selected):
            runners = (
                lambda: time_geometry(samples, state, models),
                lambda: time_gru(samples, state, theta_state, baseline, pipeline, head),
            )
            # Warm both paths, then alternate execution order to reduce timing bias.
            if trials == 0:
                for run in runners:
                    run()
            for method in np.roll(np.arange(2), trials % 2):
                predicted, costs = runners[method]()
                expected = [p[i] for p in reference_geometry] if method == 0 else reference_gru[i]
                np.testing.assert_array_equal(predicted, expected)
                for h, seconds in enumerate(bci.HORIZONS):
                    packet = int(seconds * bci.RATE / bci.STRIDE)
                    timings[method][h].append((deadline_cost(costs, packet), sum(costs[:packet])))
            trials += 1
    print(f"\n{trials} second-session trials; batch prediction parity at both deadlines")
    print("Model                                  Time    Deadline p50 / p95 (ms)    Total CPU p50 (ms)")
    for name, rows in zip(METHODS, timings):
        for second, observations in zip(bci.HORIZONS, rows):
            delay, total = np.array(observations).T
            p50, p95 = np.percentile(delay, [50, 95])
            print(f"{name:<38} {second:>2}s     {p50:>8.3f} / {p95:<8.3f}     {np.median(total):>8.3f}")


if __name__ == "__main__":
    main()
