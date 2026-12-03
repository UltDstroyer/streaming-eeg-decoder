"""Four-class, cross-day Zhou motor-imagery benchmark."""

import argparse
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import contextmanager
import tempfile
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

import benchmark as b
from personalize import fit_personal_head
from zip_ranges import RemoteZip

TEST_SUBJECTS = (4, 8, 15, 19)
DEVELOPMENT_SUBJECTS = tuple(subject for subject in range(1, 21) if subject not in TEST_SUBJECTS)
CLASSES = ("Left hand", "Right hand", "Both feet", "Idle")
EVENTS = {769: 0, 770: 1, 771: 2, 780: 3}
SOURCE = "https://zenodo.org/records/18988317/files"
RAW_RATE, RATE = 500, 100
WINDOW, STRIDE = 50, 10
TIMES = np.arange(WINDOW, 5 * RATE + 1, STRIDE) / RATE
BANDPASS = butter(6, (8, 30), fs=RAW_RATE, btype="bandpass", output="sos")
RUN_PATTERN = re.compile(r"(?:^|/)session_(\d+)/run_(\d+)\.npz$")


@contextmanager
def subject_archive(folder, subject):
    name = f"S{subject:02d}.zip"
    local = folder / name
    if local.exists():
        with ZipFile(local) as archive:
            yield archive
    else:
        with RemoteZip(f"{SOURCE}/{name}?download=1") as remote, ZipFile(remote) as archive:
            yield archive


def extract_run(recording):
    raw, markers = recording["signal"], recording["MarkOnSignal"]
    sample_rate = np.asarray(recording["SampleRate"]).item()
    if sample_rate != RAW_RATE or raw.ndim != 2 or raw.shape[1] < 26:
        raise ValueError("Unexpected sampling rate or channel layout.")
    # The first 26 EEG channels are shared by both published montages.
    signal = sosfilt(BANDPASS, raw[:, :26].T, axis=-1)
    trials, labels = [], []
    for position, code in markers.astype(int):
        if code not in EVENTS:
            continue
        end = position + 5 * RAW_RATE
        if position < 0 or end > signal.shape[-1]:
            raise ValueError("Incomplete imagery trial.")
        trials.append(signal[:, position:end:RAW_RATE // RATE].astype(np.float32))
        labels.append(EVENTS[code])
    counts = np.bincount(labels, minlength=len(CLASSES))
    if np.any(counts == 0):
        raise ValueError(f"Selected run lacks one or more classes: {counts.tolist()}")
    return np.stack(trials), np.array(labels)


def load_subject(folder, subject, runs_per_day):
    cache = folder / f"S{subject:02d}-causal-v1-r{runs_per_day}.npz"
    if cache.exists():
        with np.load(cache) as record:
            return tuple(record[name] for name in ("trials", "labels", "days"))
    trials, labels, days = [], [], []
    with subject_archive(folder, subject) as archive:
        runs = {}
        for name in archive.namelist():
            match = RUN_PATTERN.search(name)
            if match:
                key = tuple(map(int, match.groups()))
                if key in runs:
                    raise ValueError(f"Duplicate run {key} for participant {subject}.")
                runs[key] = name
        available_days = {day for day, _ in runs}
        if not set(range(1, 6)) <= available_days or not ({6, 7} & available_days):
            raise ValueError(f"Insufficient calibration or evaluation days for participant {subject}.")
        selected = {(day, run) for day in available_days for run in range(1, runs_per_day + 1)}
        if not selected <= runs.keys():
            raise ValueError(f"Missing selected runs for participant {subject}: {sorted(selected - runs.keys())}")
        for day, run in sorted(selected):
            member = archive.getinfo(runs[day, run])
            if isinstance(archive.fp, RemoteZip):
                # Buffer the entry header and payload in one request.
                archive.fp.seek(member.header_offset)
                archive.fp.read(member.compress_size + 65536)
            with np.load(io.BytesIO(archive.read(member)), allow_pickle=False) as recording:
                try:
                    run_trials, run_labels = extract_run(recording)
                except ValueError as error:
                    raise ValueError(f"Participant {subject}, day {day}, run {run}: {error}") from error
            trials.append(run_trials)
            labels.append(run_labels)
            days.extend([day] * len(run_labels))
    result = np.concatenate(trials), np.concatenate(labels), np.array(days)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            np.savez(temporary, trials=result[0], labels=result[1], days=result[2])
            temporary.close()
            partial.replace(cache)
        finally:
            partial.unlink(missing_ok=True)
    return result


def load_dataset(partition, *, unlock_test=False, runs_per_day=1):
    if partition == "development" and not unlock_test:
        subjects = DEVELOPMENT_SUBJECTS
    elif partition == "test":
        b.require_test_access(unlock_test)
        subjects = TEST_SUBJECTS
    else:
        raise PermissionError("Development mode cannot unlock held-out participants.")
    folder = b.ROOT / "data" / "zhou2020" / partition
    folder.mkdir(parents=True, exist_ok=True)

    def load(subject):
        result = load_subject(folder, subject, runs_per_day)
        print(f"Loaded S{subject:02d}: {len(result[1]):,} trials", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=8) as workers:
        return dict(zip(subjects, workers.map(load, subjects)))


def fit_population_csp(dataset, subjects):
    # Build class means in participant-sized batches to bound memory usage.
    channels = dataset[subjects[0]][0].shape[1]
    totals = np.zeros((len(CLASSES), channels, channels))
    counts = np.zeros(len(CLASSES))
    for subject in subjects:
        x, y, _ = dataset[subject]
        covariances = b.trial_covariances(x)
        for cls in range(len(CLASSES)):
            totals[cls] += covariances[y == cls].sum(axis=0)
            counts[cls] += (y == cls).sum()
    return np.vstack([
        b.csp_from_covariances(totals[cls] / counts[cls],
                               (totals.sum(axis=0) - totals[cls]) / (counts.sum() - counts[cls]))[[0, -1]]
        for cls in range(len(CLASSES))
    ])


def train_population(dataset, subjects, epochs, seed, *, theta=None, window=WINDOW, stride=STRIDE,
                     loss_step=None):
    filters = fit_population_csp(dataset, subjects)
    values = np.concatenate([
        decoder_features(dataset[subject][0], filters, None if theta is None else theta[subject],
                         window=window, stride=stride)
        for subject in subjects
    ])
    labels = np.concatenate([dataset[subject][1] for subject in subjects])
    flat = values.reshape(-1, values.shape[-1])
    scaler = StandardScaler().fit(flat)
    values = scaler.transform(flat).reshape(values.shape)
    gru, head = b.train_gru(values, labels, epochs, seed, classes=len(CLASSES), loss_step=loss_step)
    gru.requires_grad_(False)
    return filters, scaler, gru, head


def csp_windows(trials, filters, *, window=WINDOW, stride=STRIDE):
    return b.csp_features(trials, filters, window=window, stride=stride).astype(np.float32)


def decoder_features(trials, filters, theta=None, *, window=WINDOW, stride=STRIDE):
    values = csp_windows(trials, filters, window=window, stride=stride)
    if theta is None:
        return values
    if theta.shape != values.shape[:2]:
        raise ValueError("Theta windows must match the imagery trials and timestamps.")
    # Before a full trailing theta window exists, use the neutral baseline change.
    theta = np.where(np.isfinite(theta), theta, 0).astype(np.float32)
    return np.concatenate((values, theta[..., None]), axis=-1)


def stable_reports(probabilities, labels, *, allow_revision=None, allow_report=None,
                   fallback=True, commit_first=False):
    winners = probabilities.argmax(axis=-1)
    winning_probabilities = probabilities.max(axis=-1)
    current = np.full(len(labels), -1)
    first_class = winners[:, -1].copy() if fallback else np.full(len(labels), -1)
    first_time = np.full(len(labels), TIMES[-1] if fallback else np.nan)
    revised = np.zeros(len(labels), dtype=bool)
    wrong_revision = revised.copy()
    for step in range(2, len(TIMES)):
        classes = winners[:, step - 2:step + 1]
        scores = winning_probabilities[:, step - 2:step + 1]
        candidate = classes[:, -1]
        stable = (classes == candidate[:, None]).all(axis=1) & (np.ptp(scores, axis=1) <= .05)
        if allow_report is not None:
            stable &= allow_report[:, step]
        first = stable & (current == -1)
        first_class[first] = candidate[first]
        first_time[first] = TIMES[step]
        changed = stable & (current != -1) & (candidate != current) & (not commit_first)
        if allow_revision is not None:
            changed &= allow_revision[:, step]
        revised |= changed
        wrong_revision |= changed & (candidate != labels)
        current[first | changed] = candidate[first | changed]
    final = np.where(current == -1, winners[:, -1], current) if fallback else current
    return first_class, final, first_time, revised, wrong_revision


def replay_probabilities(model, dataset, subjects, *, theta=None, window=WINDOW, stride=STRIDE):
    filters, scaler, gru, head = model
    results = []
    for subject in subjects:
        trials, labels, days = dataset[subject]
        values = decoder_features(trials, filters, None if theta is None else theta[subject],
                                  window=window, stride=stride)
        values = scaler.transform(values.reshape(-1, values.shape[-1])).reshape(values.shape)
        with torch.no_grad():
            hidden, _ = gru(torch.as_tensor(values, dtype=torch.float32))
        calibration = days <= 5
        evaluation = days >= 6
        personalized = fit_personal_head(head, hidden[calibration], labels[calibration])
        with torch.inference_mode():
            scores = [
                classifier(hidden[evaluation]).softmax(dim=-1).numpy()
                for classifier in (head, personalized)
            ]
        actual = labels[evaluation]
        results.append((actual, scores))
    return results


def evaluate(model, dataset, subjects):
    return [(actual, [stable_reports(p, actual, commit_first=True) for p in scores])
            for actual, scores in replay_probabilities(model, dataset, subjects)]


def show(results):
    actual = np.concatenate([labels for labels, _ in results])
    print(f"Scored {len(actual):,} trials on days 6–7")
    for index, name in enumerate(("Frozen head", "Personalized head")):
        first, final, latency, revised, wrong = map(
            np.concatenate, zip(*(reports[index] for _, reports in results)),
        )
        first_cm = confusion_matrix(actual, first, labels=range(4), normalize="true")
        final_cm = confusion_matrix(actual, final, labels=range(4), normalize="true")
        print(f"{name}: first BA {first_cm.trace()/4:.2%}, mean first report {latency.mean():.3f}s, "
              f"before deadline {(latency < TIMES[-1]).mean():.2%}, "
              f"final BA {final_cm.trace()/4:.2%}, revised {revised.mean():.2%}, "
              f"wrong revision {wrong.mean():.2%}")
        print("  Final recall: " + ", ".join(
            f"{label} {recall:.2%}" for label, recall in zip(CLASSES, final_cm.diagonal())
        ))
        print("  Final confusion matrix (rows are true classes):")
        print(np.round(final_cm * 100, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cv", "final"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--runs-per-day", type=int, choices=range(1, 7), default=1)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("Epochs must be positive.")
    if args.mode == "final":
        b.require_test_access(args.unlock_test)
    elif args.unlock_test:
        parser.error("Development CV cannot unlock the holdout.")

    development = load_dataset("development", runs_per_day=args.runs_per_day)
    subjects = np.array(list(development))
    if args.mode == "final":
        model = train_population(development, subjects, args.epochs, 42)
        holdout = load_dataset("test", unlock_test=args.unlock_test, runs_per_day=args.runs_per_day)
        show(evaluate(model, holdout, holdout))
        return

    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    results = []
    for fold, (train, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        print(f"Fold {fold}: evaluating participants {subjects[val].tolist()}", flush=True)
        model = train_population(development, subjects[train], args.epochs, 42 + fold)
        fold_results = evaluate(model, development, subjects[val])
        show(fold_results)
        results.extend(fold_results)
    print("\nPooled development CV (whole-participant splits)", flush=True)
    show(results)


if __name__ == "__main__":
    main()
