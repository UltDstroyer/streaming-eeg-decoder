"""Evaluate a frontal-theta publication gate over the unchanged motor-imagery GRU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

import zhou2020 as z

NEMAR = "https://data.nemar.org/nm000237/v1.1.0/sourcedata"
THETA = butter(4, (4, 8), fs=z.RAW_RATE, btype="bandpass", output="sos")
CHANNELS = (2, 8)  # Fz and FCz in both Zhou montages.
WINDOW_SECONDS = 2
BASELINE_SECONDS = (-3, -1)
POLICIES = ("Stability only", "Stability from 2 s", "Stability + theta proxy")


def theta_windows(recording):
    if np.asarray(recording["SampleRate"]).item() != z.RAW_RATE:
        raise ValueError("Unexpected theta sampling rate.")
    signal = sosfilt(THETA, recording["signal"][:, CHANNELS].T, axis=-1)
    power = np.pad(np.cumsum(np.mean(signal ** 2, axis=0)), (1, 0))
    marks = recording["MarkOnSignal"].astype(int)
    trials, labels = [], []
    for position, code in marks:
        if code not in z.EVENTS:
            continue
        start, stop = position + np.array(BASELINE_SECONDS) * z.RAW_RATE
        endpoints = position + np.rint(z.TIMES * z.RAW_RATE).astype(int)
        width = WINDOW_SECONDS * z.RAW_RATE
        if start < 0 or endpoints[-1] >= len(power):
            raise ValueError("Incomplete theta reference or task interval.")
        baseline = (power[stop] - power[start]) / (stop - start)
        available = z.TIMES >= WINDOW_SECONDS
        recent = (power[endpoints[available]] - power[endpoints[available] - width]) / width
        changes = np.full(len(z.TIMES), -np.inf)
        changes[available] = 10 * np.log10(np.maximum(recent, 1e-30) / max(baseline, 1e-30))
        trials.append(changes)
        labels.append(z.EVENTS[code])
    return np.stack(trials), np.asarray(labels)


def load_theta_run(folder, subject, day):
    if subject not in z.DEVELOPMENT_SUBJECTS or day not in range(1, 8):
        raise PermissionError("Only Zhou development recordings can be opened here.")
    local = folder / f"S{subject:02d}.zip"
    member = f"session_{day}/run_01.npz"
    if local.exists():
        with ZipFile(local) as archive:
            content = archive.read(member)
    else:
        url = f"{NEMAR}/S{subject:02d}/{member}"
        try:
            with urlopen(url, timeout=45) as response:
                content = response.read()
        except OSError:
            with z.subject_archive(folder, subject) as archive:
                entry = archive.getinfo(member)
                archive.fp.seek(entry.header_offset)
                archive.fp.read(entry.compress_size + 65536)
                content = archive.read(entry)
    with np.load(io.BytesIO(content), allow_pickle=False) as recording:
        return theta_windows(recording)


def load_theta(dataset, *, all_days=False):
    folder = z.b.ROOT / "data" / "zhou2020" / "development"
    jobs = [(subject, day) for subject, (_, _, days) in dataset.items()
            for day in np.unique(days if all_days else days[days >= 6])]

    def load(job):
        subject, day = job
        cache = folder / f"S{subject:02d}-day{day}-theta-v1.npz"
        if cache.exists():
            with np.load(cache, allow_pickle=False) as saved:
                values, labels = saved["theta"], saved["labels"]
        else:
            values, labels = load_theta_run(folder, subject, day)
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
                np.savez(temporary, theta=values, labels=labels)
                temp = Path(temporary.name)
            temp.replace(cache)
        _, expected, days = dataset[subject]
        np.testing.assert_array_equal(labels, expected[days == day])
        return values

    with ThreadPoolExecutor(max_workers=8) as workers:
        by_day = dict(zip(jobs, workers.map(load, jobs)))
    return {subject: np.concatenate([values for (owner, _), values in by_day.items() if owner == subject])
            for subject in dataset}


def evaluate(probabilities, labels, theta, threshold):
    after_window = np.broadcast_to(z.TIMES >= WINDOW_SECONDS, theta.shape)
    return [
        z.stable_reports(probabilities, labels, fallback=False),
        z.stable_reports(probabilities, labels, allow_report=after_window, fallback=False),
        z.stable_reports(probabilities, labels, allow_report=theta >= threshold, fallback=False),
    ]


def selective_accuracy(labels, decisions, mask):
    if not np.array_equal(np.unique(labels[mask]), np.arange(len(z.CLASSES))):
        return np.nan
    return balanced_accuracy_score(labels[mask], decisions[mask])


def show(results):
    labels = np.concatenate([y for y, _ in results])
    policies = [tuple(map(np.concatenate, zip(*(rows[i] for _, rows in results))))
                for i in range(len(POLICIES))]
    common = np.logical_and.reduce([row[1] >= 0 for row in policies])
    print(f"Scored {len(labels):,} late-day trials, common report subset {common.sum():,} trials")
    for name, (first, final, times, _, wrong) in zip(POLICIES, policies):
        reported = final >= 0
        print(f"{name}: coverage {reported.mean():.2%}, first latency {np.nanmean(times):.3f}s, "
              f"first BA {selective_accuracy(labels, first, reported):.2%}, "
              f"final BA {selective_accuracy(labels, final, reported):.2%}, "
              f"common-subset final BA {selective_accuracy(labels, final, common):.2%}, "
              f"wrong revision among reports {wrong[reported].mean():.2%}, "
              f"common-subset wrong revision {wrong[common].mean():.2%}")
        print("  Coverage by class: " + ", ".join(
            f"{name} {reported[labels == cls].mean():.2%}" for cls, name in enumerate(z.CLASSES)
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--theta-db", type=float, default=1.0)
    args = parser.parse_args()
    if args.epochs < 1 or not np.isfinite(args.theta_db):
        parser.error("Require positive epochs and a finite theta threshold.")
    dataset = z.load_dataset("development")
    theta = load_theta(dataset)
    subjects = np.array(list(dataset))
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    results = []
    for fold, (train, val) in enumerate(folds.split(subjects, subjects > 12), 1):
        model = z.train_population(dataset, subjects[train], args.epochs, 42 + fold)
        output = z.replay_probabilities(model, dataset, subjects[val])
        for subject, (labels, scores) in zip(subjects[val], output):
            results.append((labels, evaluate(scores[1], labels, theta[subject], args.theta_db)))
        print(f"Fold {fold} complete.", flush=True)
    show(results)


if __name__ == "__main__":
    main()
