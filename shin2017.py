"""Evaluate 10-second Shin2017A trials with frozen CSP and optional head calibration."""

import argparse
import io
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch

import benchmark as b
from personalize import UPDATE_INTERVAL, fit_personal_head
from stability_reporter import replay_reports

DEVELOPMENT_BUNDLES = ((1, 5), (6, 10), (11, 15), (16, 20), (21, 25))
TEST_BUNDLES = ((26, 29),)
RATE = 200
WINDOW = RATE // 2
STRIDE = RATE // 10
MOTOR_IMAGERY_SESSIONS = (0, 2, 4)
TIMES = np.arange(WINDOW, 10 * RATE + 1, STRIDE) / RATE
REPORT = (1, 2, 3, 4, 6, 8, 10)
REPORT_STEPS = np.searchsorted(TIMES, REPORT)
SOURCE = "https://doc.ml.tu-berlin.de/hBCI/EEG"


def archive_path(folder, first, last):
    name = f"EEG_{first:02d}-{last:02d}.zip"
    path = folder / name
    if path.exists():
        return path
    with urlopen(f"{SOURCE}/{name}", timeout=90) as response:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            try:
                copyfileobj(response, temporary)
                temporary.close()
                with ZipFile(temporary_path):
                    pass
                temporary_path.replace(path)
            finally:
                temporary_path.unlink(missing_ok=True)
    return path


def subject_mat(archive, subject, name):
    subject_dir = f"subject {subject:02d}"
    suffixes = ((subject_dir, f"{name}.mat"), (subject_dir, "with occular artifact", f"{name}.mat"))
    members = [
        path for path in archive.namelist()
        if any(PurePosixPath(path).parts[-len(suffix):] == suffix for suffix in suffixes)
    ]
    if len(members) != 1:
        raise ValueError(f"Expected one {name}.mat for participant {subject}, got {members}")
    return loadmat(io.BytesIO(archive.read(members[0])), squeeze_me=True,
                   struct_as_record=False, variable_names=[name])[name]


def load_shin(partition, *, unlock_test=False):
    if partition == "development":
        if unlock_test:
            raise PermissionError("The development loader cannot unlock the holdout.")
        bundles = DEVELOPMENT_BUNDLES
    elif partition == "test":
        b.require_test_access(unlock_test)
        bundles = TEST_BUNDLES
    else:
        raise ValueError(f"Unknown partition: {partition}")
    folder = b.ROOT / "data" / "shin2017" / partition
    folder.mkdir(parents=True, exist_ok=True)
    trials, labels, groups = [], [], []
    bandpass = butter(4, (8, 30), fs=RATE, btype="bandpass", output="sos")
    reference_channels = None
    for first, last in bundles:
        print(f"Reading participants {first:02d}–{last:02d}", flush=True)
        with ZipFile(archive_path(folder, first, last)) as archive:
            for subject in range(first, last + 1):
                recordings = subject_mat(archive, subject, "cnt")
                markers = subject_mat(archive, subject, "mrk")
                for session in MOTOR_IMAGERY_SESSIONS:
                    recording, marker = recordings[session], markers[session]
                    names = tuple(str(name) for name in recording.clab[:30])
                    if reference_channels is None:
                        reference_channels = names
                    if names != reference_channels or recording.fs != RATE or len(names) != 30:
                        raise ValueError(f"Unexpected montage or rate for participant {subject}.")
                    signal = sosfilt(bandpass, recording.x[:, :30].T, axis=-1)
                    starts = ((np.asarray(marker.time) - 1) // 5).astype(int)
                    codes = np.asarray(marker.event.desc)
                    if len(starts) != 20 or set(codes) != {16, 32} or np.any(np.diff(starts) < 10 * RATE):
                        raise ValueError(f"Unexpected imagery markers for participant {subject}.")
                    for start, code in zip(starts, codes):
                        stop = start + 10 * RATE
                        if start < 0 or stop > signal.shape[1]:
                            raise ValueError(f"Incomplete imagery interval for participant {subject}.")
                        trials.append(signal[:, start:stop].astype(np.float32))
                        labels.append(int(code == 32))
                        groups.append(subject)
    return np.stack(trials), np.array(labels), np.array(groups)


def csp_windows(trials, filters):
    return b.csp_features(trials, filters, window=WINDOW, stride=STRIDE)


def train_population(trials, labels, epochs, seed):
    filters = b.fit_csp(trials, labels)
    features = csp_windows(trials, filters)
    flat = features.reshape(-1, features.shape[-1])
    scaler = StandardScaler().fit(flat)
    features = scaler.transform(flat).reshape(features.shape)
    gru, head = b.train_gru(features, labels, epochs, seed)
    gru.requires_grad_(False)
    return filters, scaler, gru, head


def replay_probabilities(model, trials, labels, groups):
    filters, scaler, gru, head = model
    values = csp_windows(trials, filters)
    values = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
    with torch.no_grad():
        hidden, _ = gru(torch.as_tensor(values, dtype=torch.float32))
        frozen = head(hidden).softmax(dim=-1).numpy()[:, :, 1]
    personalized = frozen.copy()
    for participant in np.unique(groups):
        indices = np.flatnonzero(groups == participant)
        for start in range(UPDATE_INTERVAL, len(indices), UPDATE_INTERVAL):
            previous = indices[:start]
            if np.any(np.bincount(labels[previous], minlength=2) < 2):
                continue
            current = indices[start:start + UPDATE_INTERVAL]
            calibrated = fit_personal_head(head, hidden[previous], labels[previous])
            with torch.inference_mode():
                personalized[current] = calibrated(hidden[current]).softmax(dim=-1).numpy()[:, :, 1]
    return frozen, personalized


def evaluate(model, trials, labels, groups, *, confidence=None):
    scores = []
    for probabilities in replay_probabilities(model, trials, labels, groups):
        fixed = [balanced_accuracy_score(labels, probabilities[:, idx] >= 0.5) for idx in REPORT_STEPS]
        if confidence is None:
            first, final, times, revisions = replay_reports(probabilities, TIMES)
            scores.append([
                *fixed, balanced_accuracy_score(labels, first), times.mean(),
                balanced_accuracy_score(labels, final), (revisions > 0).mean(),
                ((first != labels) & (final == labels)).mean(),
                ((first == labels) & (final != labels)).mean(),
            ])
            continue
        decisions, times = b.stability_decisions(probabilities, TIMES, confidence=confidence)
        early = times < TIMES[-1]
        early_accuracy = (
            balanced_accuracy_score(labels[early], decisions[early])
            if np.unique(labels[early]).size == 2 else np.nan
        )
        early_latency = times[early].mean() if early.any() else np.nan
        scores.append([*fixed, balanced_accuracy_score(labels, decisions), times.mean(),
                       early.mean(), early_accuracy, early_latency])
    return np.array(scores)


def show(scores, *, confidence=None):
    if confidence is None:
        print("Model                  First accuracy    First latency    Final report    Revised    Corrected    Regressed")
        for name, row in zip(("Frozen head", "Personalized head"), scores):
            first, latency, last, revised, corrected, regressed = row[-6:]
            print(f"{name:<22} {first:>13.2%} {latency:>13.3f} s {last:>14.2%}"
                  f" {revised:>10.2%} {corrected:>12.2%} {regressed:>12.2%}")
        print("Raw prediction balanced accuracy")
        print("Model                  " + "  ".join(f"{time:>6}s" for time in REPORT))
        for name, row in zip(("Frozen head", "Personalized head"), scores):
            print(f"{name:<23}" + "  ".join(f"{score:>7.2%}" for score in row[:-6]))
        return
    print("Model                 " + "  ".join(f"{time:>6}s" for time in REPORT)
          + "  Exit accuracy (all)    Latency (all)    Early exit    Early accuracy    Early latency")
    for name, row in zip(("Frozen head", "Personalized head"), scores):
        accuracy, latency, coverage, early_accuracy, early_latency = row[-5:]
        print(f"{name:<22}" + "  ".join(f"{score:>7.2%}" for score in row[:-5])
              + f"  {accuracy:>18.2%}  {latency:>11.3f} s  {coverage:>12.2%}"
              + f"  {early_accuracy:>14.2%}  {early_latency:>12.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cv", "final"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--confidence", type=float, help="Minimum confidence on each stable update.")
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    if args.confidence is not None and not 0.5 <= args.confidence <= 1:
        parser.error("Confidence must be between 0.5 and 1.")
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    if args.mode == "cv" and args.unlock_test:
        parser.error("Development CV cannot unlock the holdout.")
    if args.mode == "final":
        b.require_test_access(args.unlock_test)

    trials, labels, groups = load_shin("development")
    if args.mode == "final":
        model = train_population(trials, labels, args.epochs, 42)
        show(evaluate(model, *load_shin("test", unlock_test=args.unlock_test),
                      confidence=args.confidence), confidence=args.confidence)
        return

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    results = []
    for fold, (train, val) in enumerate(cv.split(trials, labels, groups), 1):
        if np.intersect1d(groups[train], groups[val]).size:
            raise RuntimeError("A participant crossed the fold boundary.")
        model = train_population(trials[train], labels[train], args.epochs, 42 + fold)
        result = evaluate(model, trials[val], labels[val], groups[val], confidence=args.confidence)
        results.append(result)
        print(f"Fold {fold} ({len(val)} trials)")
        show(result, confidence=args.confidence)
    print(f"Development fold mean ({len(trials)} trials)")
    show(np.mean(results, axis=0), confidence=args.confidence)


if __name__ == "__main__":
    main()
