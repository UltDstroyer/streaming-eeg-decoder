import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import tomllib
from urllib.request import urlopen
from shutil import copyfileobj

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from eeg_features import (
    SENSORIMOTOR_CHANNELS,
    convolutional_features,
    tangent_features,
    trailing_windows,
)

ROOT = Path(__file__).resolve().parent
# Reserve participants before any data acquisition. The three 128 Hz
# recordings are outside this 160 Hz benchmark.
SUBJECTS = sorted(set(range(1, 110)) - {88, 92, 100})
TEST = frozenset({
    8, 10, 14, 20, 40, 48, 52, 53, 59, 66,
    69, 73, 77, 79, 81, 90, 93, 95, 98, 104,
})
DEV = tuple(sorted(set(SUBJECTS) - TEST))
RATE = 160
WINDOW = 80
STRIDE = 16
TRIAL = 3 * RATE
TIMES = (np.arange(WINDOW, TRIAL + 1, STRIDE) / RATE)
REPORT = np.searchsorted(TIMES, [0.5, 1, 1.5, 2, 3])
DATA_URLS = (
    "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0",
    "https://physionet.org/files/eegmmidb/1.0.0",
)
RUNS = (4, 8, 12)


def require_test_access(requested):
    if not requested:
        raise PermissionError("Final evaluation requires --unlock-test.")
    with (ROOT / "test_access.toml").open("rb") as file:
        config = tomllib.load(file)
    if config.get("allow_test_data") is not True:
        raise PermissionError("allow_test_data is locked.")
    if config.get("confirm_final_evaluation") is not True:
        raise PermissionError("confirm_final_evaluation is locked.")


def load_trials(subjects, *, partition, unlock_test=False, features="csp", include_run_theta=False):
    subjects = tuple(subjects)
    if partition == "test":
        require_test_access(unlock_test)
        allowed = TEST
    elif partition == "development":
        allowed = set(DEV)
    else:
        raise ValueError(f"Unknown partition: {partition}")
    if not subjects or not set(subjects) <= allowed:
        raise PermissionError("Requested participants cross the partition boundary.")

    from mne.io import read_raw_edf

    folder = ROOT / "data" / partition
    folder.mkdir(parents=True, exist_ok=True)
    files = [(subject, run) for subject in subjects for run in RUNS]

    def cached_recording(subject_run):
        subject, run = subject_run
        name = f"S{subject:03d}R{run:02d}.edf"
        path = folder / name
        if path.exists():
            return subject, run, path
        for attempt, base_url in enumerate(DATA_URLS * 2, start=1):
            try:
                with urlopen(f"{base_url}/S{subject:03d}/{name}", timeout=20) as response:
                    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
                        temporary_path = Path(temp.name)
                        try:
                            copyfileobj(response, temp)
                            expected_bytes = response.headers.get("Content-Length")
                            if expected_bytes and temp.tell() != int(expected_bytes):
                                raise OSError("Incomplete EDF download.")
                            temp.close()
                            temporary_path.replace(path)
                        finally:
                            temporary_path.unlink(missing_ok=True)
                break
            except OSError as error:
                if attempt == 2 * len(DATA_URLS):
                    raise RuntimeError(f"Could not download {name}") from error
        return subject, run, path

    trials, labels, groups = [], [], []
    runs, theta_trials = [], []
    bands = ((8, 13), (13, 30)) if features == "bandpower" else ((8, 30),)
    bandpasses = [butter(4, band, fs=RATE, btype="bandpass", output="sos") for band in bands]
    reference_channels = None
    theta_filter = butter(4, (4, 8), fs=RATE, btype="bandpass", output="sos") if include_run_theta else None
    with ThreadPoolExecutor(max_workers=8) as pool:
        for subject, run, path in pool.map(cached_recording, files):
            name = path.name
            raw = read_raw_edf(path, verbose="ERROR")
            if raw.info["sfreq"] != RATE:
                raise ValueError(f"Unexpected sampling rate in {name}")
            channels = tuple(raw.ch_names)
            if reference_channels is None:
                reference_channels = channels
            if channels != reference_channels:
                raise ValueError(f"Inconsistent channel order in {name}")

            # Preserve the filter's past state before each cue.
            if features == "csp":
                samples = raw.get_data()
            else:
                selected = ("C3", "C4") if features == "bandpower" else SENSORIMOTOR_CHANNELS
                channel_names = {channel.rstrip(".").upper(): channel for channel in channels}
                samples = raw.get_data(picks=[channel_names[channel] for channel in selected])
            signal = np.concatenate([sosfilt(sos, samples, axis=-1) for sos in bandpasses])
            if include_run_theta:
                names = {channel.rstrip(".").upper(): channel for channel in channels}
                frontal = raw.get_data(picks=[names["FZ"], names["FCZ"]])
                theta = sosfilt(theta_filter, frontal, axis=-1)
                theta_power = np.pad(np.cumsum(np.mean(theta ** 2, axis=0)), (1, 0))
            for annotation in raw.annotations:
                label = annotation["description"]
                if label not in ("T1", "T2"):
                    continue
                start = round((annotation["onset"] - raw.first_time) * RATE)
                stop = start + TRIAL
                if start < 0 or stop > signal.shape[-1]:
                    continue
                if annotation["duration"] * RATE < TRIAL - 1:
                    continue
                trials.append(signal[:, start:stop].astype(np.float32))
                labels.append(int(label == "T2"))
                groups.append(subject)
                if include_run_theta:
                    runs.append(run)
                    theta_trials.append(theta_change(theta_power, start))
    if not trials:
        raise ValueError(f"No valid left/right imagery trials in {partition}.")
    result = (np.stack(trials), np.array(labels), np.array(groups))
    if include_run_theta:
        return (*result, np.array(runs), np.stack(theta_trials))
    return result


def theta_change(power, onset):
    start, end = onset - 3 * RATE, onset - RATE
    changes = np.full(len(TIMES), -np.inf)
    if start < 0:
        return changes
    baseline = (power[end] - power[start]) / (end - start)
    ready = TIMES >= 2
    stops = onset + np.rint(TIMES[ready] * RATE).astype(int)
    recent = (power[stops] - power[stops - 2 * RATE]) / (2 * RATE)
    changes[ready] = 10 * np.log10(np.maximum(recent, 1e-30) / max(baseline, 1e-30))
    return changes


def trial_covariances(trials):
    # Compute average covariance without materializing a centered dataset.
    mean = trials.mean(axis=-1)
    covariance = (trials @ trials.swapaxes(1, 2)) / trials.shape[-1]
    covariance -= mean[:, :, None] * mean[:, None, :]
    scale = np.trace(covariance, axis1=1, axis2=2)
    covariance /= np.maximum(scale, np.finfo(float).tiny)[:, None, None]
    return covariance


def fit_csp(trials, labels):
    covariance = trial_covariances(trials)
    left, right = (covariance[labels == cls].mean(axis=0) for cls in (0, 1))
    return csp_from_covariances(left, right)


def csp_from_covariances(left, right):
    total = left + right
    regularization = 1e-3 * np.trace(total) / len(total)
    _, vectors = eigh(left, total + regularization * np.eye(len(total)))
    return vectors[:, [0, 1, -2, -1]].T


def csp_features(trials, filters, *, window=WINDOW, stride=STRIDE):
    projected = filters @ trials
    windows = np.lib.stride_tricks.sliding_window_view(projected, window, axis=-1)
    variance = windows[:, :, ::stride].var(axis=-1).swapaxes(1, 2)
    normalized = variance / np.maximum(variance.sum(axis=-1, keepdims=True), 1e-30)
    return np.log(np.maximum(normalized, 1e-12))


def bandpower_features(trials):
    windows = np.lib.stride_tricks.sliding_window_view(trials, WINDOW, axis=-1)
    power = np.mean(windows[:, :, ::STRIDE] ** 2, axis=-1).swapaxes(1, 2)
    return np.log(np.maximum(power, 1e-30))


def stability_decisions(probabilities, times=TIMES, *, confidence=None):
    windows = np.lib.stride_tricks.sliding_window_view(probabilities, 3, axis=1)
    low, high = windows.min(axis=-1), windows.max(axis=-1)
    stable = ((low >= 0.5) | (high < 0.5)) & (high - low <= 0.05)
    if confidence is not None:
        stable &= np.maximum(low, 1 - high) >= confidence
    met = stable.any(axis=1)
    steps = np.where(met, stable.argmax(axis=1) + 2, len(times) - 1)
    predictions = probabilities[np.arange(len(probabilities)), steps] >= 0.5
    return predictions, times[steps]


def stability_scores(probabilities, labels):
    predictions, times = stability_decisions(probabilities)
    return balanced_accuracy_score(labels, predictions), times.mean(), (times < TIMES[-1]).mean()


def train_gru(train, train_y, epochs, seed, *, classes=2, loss_step=None):
    import torch
    from torch import nn

    width = train.shape[-1]
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    gru = nn.GRU(width, 16, batch_first=True)
    head = nn.Linear(16, classes)
    optimizer = torch.optim.Adam([*gru.parameters(), *head.parameters()], lr=0.003)
    features = torch.tensor(train, dtype=torch.float32)
    labels = torch.tensor(train_y, dtype=torch.long)
    for _ in range(epochs):
        for batch in torch.randperm(len(features)).split(64):
            optimizer.zero_grad()
            sequence, _ = gru(features[batch])
            if loss_step is None:
                logits = head(sequence).transpose(1, 2)
                targets = labels[batch, None].expand(-1, sequence.shape[1])
            else:
                logits = head(sequence[:, loss_step])
                targets = labels[batch]
            nn.functional.cross_entropy(logits, targets).backward()
            optimizer.step()
    gru.eval()
    head.eval()
    return gru, head


def compare(train_x, train_y, eval_x, eval_y, epochs, seed, *,
            feature_set="csp", stability=False):
    import torch

    if set(train_y) != {0, 1} or set(eval_y) != {0, 1}:
        raise ValueError("Both partitions must contain both imagery classes.")

    if feature_set == "bandpower":
        train, evaluation = bandpower_features(train_x), bandpower_features(eval_x)
    elif feature_set == "csp":
        filters = fit_csp(train_x, train_y)
        train, evaluation = csp_features(train_x, filters), csp_features(eval_x, filters)
    else:
        train_windows = trailing_windows(train_x, WINDOW, STRIDE)
        evaluation_windows = trailing_windows(eval_x, WINDOW, STRIDE)
        if feature_set == "tangent":
            train, evaluation = tangent_features(train_windows, evaluation_windows)
        else:
            train, evaluation = convolutional_features(
                train_windows, evaluation_windows, train_y, seed, epochs,
            )
    width = train.shape[-1]
    scaler = StandardScaler().fit(train.reshape(-1, width))
    train = scaler.transform(train.reshape(-1, width)).reshape(train.shape)
    evaluation = scaler.transform(evaluation.reshape(-1, width)).reshape(evaluation.shape)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(train.reshape(-1, width), np.repeat(train_y, train.shape[1]))

    gru, head = train_gru(train, train_y, epochs, seed)
    with torch.inference_mode():
        sequence, _ = gru(torch.tensor(evaluation, dtype=torch.float32))
        logits = head(sequence)
        if stability:
            lda_probs = lda.predict_proba(evaluation.reshape(-1, width))
            return np.array([
                stability_scores(lda_probs[:, 1].reshape(evaluation.shape[:2]), eval_y),
                stability_scores(logits.softmax(dim=-1).numpy()[:, :, 1], eval_y),
            ])
        gru_predictions = logits.argmax(dim=-1).numpy()
    lda_predictions = lda.predict(evaluation.reshape(-1, width)).reshape(evaluation.shape[:2])

    return np.array([
        [balanced_accuracy_score(eval_y, predictions[:, step]) for step in REPORT]
        for predictions in (lda_predictions, gru_predictions)
    ])


def cross_validate(trials, labels, groups, folds, epochs, *, feature_set="csp", stability=False):
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = []
    for fold, (train, val) in enumerate(cv.split(trials, labels, groups), start=1):
        if np.intersect1d(groups[train], groups[val]).size:
            raise RuntimeError("A participant crossed the fold boundary.")
        result = compare(
            trials[train], labels[train], trials[val], labels[val], epochs, 42 + fold,
            feature_set=feature_set, stability=stability,
        )
        print(f"Fold {fold} ({len(set(groups[val]))} validation participants)")
        print_scores(result, feature_set=feature_set, stability=stability)
        scores.append(result)
    print("Cross-validation mean ± sample SD")
    print_scores(
        np.mean(scores, axis=0), np.std(scores, axis=0, ddof=1),
        feature_set=feature_set, stability=stability,
    )


def print_scores(scores, deviations=None, *, feature_set="csp", stability=False):
    prefix = {"csp": "CSP", "bandpower": "Bandpower", "tangent": "Tangent", "conv": "Conv"}[feature_set]
    if stability:
        print(f"{'Model':<17} {'Balanced accuracy':>20} {'Mean latency (s)':>20} {'Early exit rate':>20}")
        for index, classifier in enumerate(("LDA", "GRU")):
            accuracy, latency, coverage = scores[index]
            cells = [f"{accuracy:.2%}", f"{latency:.3f}", f"{coverage:.2%}"]
            if deviations is not None:
                acc_sd, lat_sd, coverage_sd = deviations[index]
                cells[0] += f" ± {100 * acc_sd:.2f} pp"
                cells[1] += f" ± {lat_sd:.3f}"
                cells[2] += f" ± {100 * coverage_sd:.2f} pp"
            name = f"{prefix} + {classifier}"
            print(f"{name:<17}" + "".join(f" {cell:>20}" for cell in cells))
        return
    print("Model             " + "  ".join(f"{time:>12.1f}s" for time in TIMES[REPORT]))
    for row, name in enumerate((f"{prefix} + LDA", f"{prefix} + GRU")):
        cells = []
        for column, value in enumerate(scores[row]):
            cell = f"{value:.1%}"
            if deviations is not None:
                cell += f" ± {deviations[row, column] * 100:.1f}"
            cells.append(f"{cell:>13}")
        print(f"{name:<18}" + "  ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["cv", "final"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dev-subjects", type=int, default=len(DEV))
    parser.add_argument("--features", choices=["csp", "bandpower", "tangent", "conv"], default="csp")
    parser.add_argument("--stability", action="store_true", help="Evaluate the stability exit rule.")
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 2 <= args.folds <= args.dev_subjects <= len(DEV):
        parser.error("Require positive epochs and 2 <= folds <= dev-subjects <= available subjects.")
    if args.mode == "cv" and args.unlock_test:
        parser.error("Cross-validation cannot unlock the test partition.")
    if args.mode == "final":
        require_test_access(args.unlock_test)
        if args.dev_subjects != len(DEV):
            parser.error("Final evaluation requires the entire development partition.")

    trials, labels, groups = load_trials(
        DEV[:args.dev_subjects], partition="development", features=args.features,
    )
    options = dict(feature_set=args.features, stability=args.stability)
    if args.mode == "cv":
        cross_validate(trials, labels, groups, args.folds, args.epochs, **options)
    else:
        test_x, test_y, _ = load_trials(
            sorted(TEST), partition="test", unlock_test=args.unlock_test, features=args.features,
        )
        print_scores(compare(trials, labels, test_x, test_y, args.epochs, 42, **options), **options)


if __name__ == "__main__":
    main()
