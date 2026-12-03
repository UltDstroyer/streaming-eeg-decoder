"""Compare Riemannian logistic regression and our GRU on BCI Competition IV 2a."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from scipy.io import loadmat
from scipy.signal import butter, sosfilt
from shutil import copyfileobj
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import KFold

import zhou2020 as z
from zhou_riemannian import fit_logistic, riemannian_mean, shrunk_covariances, tangent_vectors

TEST_SUBJECTS = (4, 8)
DEVELOPMENT_SUBJECTS = tuple(subject for subject in range(1, 10) if subject not in TEST_SUBJECTS)
SOURCE = "https://bnci-horizon-2020.eu/database/data-sets/001-2014"
RATE = 250
WINDOW, STRIDE = 125, 25
TIMES = np.arange(WINDOW, 4 * RATE + 1, STRIDE) / RATE
CLASSES = ("Left hand", "Right hand", "Both feet", "Tongue")
HORIZONS = (2, 4)
METHODS = (
    "Riemannian + population logistic",
    "Riemannian + personalized logistic (population reference)",
    "Riemannian + personalized logistic (personal reference)",
    "CSP + theta + personalized GRU",
)
IMAGERY_BAND = butter(4, (8, 30), fs=RATE, btype="bandpass", output="sos")
THETA_BAND = butter(4, (4, 8), fs=RATE, btype="bandpass", output="sos")


def recording_path(folder, subject, session):
    name = f"A{subject:02d}{session}.mat"
    path = folder / name
    if not path.exists():
        with urlopen(f"{SOURCE}/{name}", timeout=45) as response:
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temporary:
                partial = Path(temporary.name)
                try:
                    copyfileobj(response, temporary)
                    temporary.close()
                    partial.replace(path)
                finally:
                    partial.unlink(missing_ok=True)
    return path


def extract_run(run):
    if run.fs != RATE or run.X.shape[1] < 22:
        raise ValueError("Unexpected BCI2a channel layout or sampling rate.")
    sample_data = run.X[:, :22].T
    imagery = sosfilt(IMAGERY_BAND, sample_data, axis=-1)
    theta = sosfilt(THETA_BAND, sample_data[[0, 3]], axis=-1)  # Fz and FCz
    power = np.pad(np.cumsum(np.mean(theta ** 2, axis=0)), (1, 0))
    trials, changes = [], []
    labels = np.atleast_1d(run.y).astype(int) - 1
    for onset in np.atleast_1d(run.trial).astype(int) - 1:
        cue = onset + 2 * RATE
        end = cue + 4 * RATE
        if onset < 0 or end > sample_data.shape[1]:
            raise ValueError("Incomplete BCI2a imagery trial.")
        trials.append(imagery[:, cue:end].astype(np.float32))
        reference = (power[cue] - power[onset]) / (2 * RATE)
        available = TIMES >= 2
        stops = cue + np.rint(TIMES[available] * RATE).astype(int)
        recent = (power[stops] - power[stops - 2 * RATE]) / (2 * RATE)
        feature = np.full(len(TIMES), -np.inf)
        feature[available] = 10 * np.log10(np.maximum(recent, 1e-30) / max(reference, 1e-30))
        changes.append(feature)
    if len(trials) != 48 or not np.array_equal(np.bincount(labels, minlength=4), [12] * 4):
        raise ValueError("Expected 48 labeled imagery trials in each BCI2a task run.")
    return np.stack(trials), labels, np.stack(changes)


def load_session(directory, subject, session):
    path = recording_path(directory, subject, session)
    blocks = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["data"])["data"]
    runs = [extract_run(block) for block in blocks if np.size(block.trial)]
    if len(runs) != 6:
        raise ValueError(f"{path.name} should contain six imagery runs.")
    return tuple(map(np.concatenate, zip(*runs)))


def load_dataset(partition, *, unlock_test=False):
    if partition == "development" and not unlock_test:
        subjects = DEVELOPMENT_SUBJECTS
    elif partition == "test":
        z.b.require_test_access(unlock_test)
        subjects = TEST_SUBJECTS
    else:
        raise PermissionError("Development mode cannot unlock BCI2a holdout participants.")
    folder = z.b.ROOT / "data" / "bci2a" / partition
    folder.mkdir(parents=True, exist_ok=True)

    def load(subject):
        first, second = (load_session(folder, subject, session) for session in ("T", "E"))
        x, y, theta = map(np.concatenate, zip(first, second))
        # Reuse Zhou's earlier/later calibration convention for the two BCI2a sessions.
        days = np.repeat([1, 6], [len(first[1]), len(second[1])])
        print(f"Loaded A{subject:02d}: {len(first[1])} T + {len(second[1])} E trials", flush=True)
        return (x, y, days), theta

    with ThreadPoolExecutor(max_workers=4) as pool:
        data, theta = zip(*pool.map(load, subjects))
    return dict(zip(subjects, data)), dict(zip(subjects, theta))


def training_sessions(data):
    return {
        subject: (trials[days == 1], labels[days == 1], days[days == 1])
        for subject, (trials, labels, days) in data.items()
    }


def riemannian_predictions(data, training, train, validation, seconds):
    train_covariance = np.concatenate([
        shrunk_covariances(training[subject][0][..., :seconds * RATE]) for subject in train
    ])
    train_labels = np.concatenate([training[subject][1] for subject in train])
    reference = riemannian_mean(train_covariance)
    global_model = fit_logistic(tangent_vectors(train_covariance, reference), train_labels)
    guesses = []
    for subject in validation:
        trials, labels, days = data[subject]
        matrices = shrunk_covariances(trials[..., :seconds * RATE])
        earlier, later = days == 1, days == 6
        shared = tangent_vectors(matrices, reference)
        own_reference = riemannian_mean(matrices[earlier])
        own = tangent_vectors(matrices, own_reference)
        guesses.append([
            global_model.predict(shared[later]),
            fit_logistic(shared[earlier], labels[earlier]).predict(shared[later]),
            fit_logistic(own[earlier], labels[earlier]).predict(own[later]),
        ])
    return np.concatenate(guesses, axis=1)


def compare(data, theta, training, train_theta, train, validation, epochs, seed):
    if np.intersect1d(train, validation).size:
        raise ValueError("Population training and evaluation participants must be disjoint.")
    options = dict(window=WINDOW, stride=STRIDE)
    model = z.train_population(training, train, epochs, seed, theta=train_theta, **options)
    replayed = z.replay_probabilities(model, data, validation, theta=theta, **options)
    y = np.concatenate([labels for labels, _ in replayed])
    p = np.concatenate([heads[1] for _, heads in replayed])
    results = []
    for seconds in HORIZONS:
        geometry = riemannian_predictions(data, training, train, validation, seconds)
        gru = p[:, np.searchsorted(TIMES, seconds)].argmax(axis=1)
        results.append(np.vstack([geometry, gru]))
    return y, np.stack(results)


def show(labels, guesses):
    print(f"{len(labels):,} scored second-session trials")
    for index, seconds in enumerate(HORIZONS):
        print(f"{seconds} seconds after the cue")
        for name, predicted in zip(METHODS, guesses[index]):
            accuracy = balanced_accuracy_score(labels, predicted)
            recall = recall_score(labels, predicted, labels=range(4), average=None)
            print(f"  {name}: {accuracy:.2%}")
            print("    Recall: " + ", ".join(f"{cls} {r:.2%}" for cls, r in zip(CLASSES, recall)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cv", "final"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--unlock-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be positive.")
    if args.mode == "final":
        z.b.require_test_access(args.unlock_test)
    elif args.unlock_test:
        parser.error("Development mode cannot unlock reserved participants.")
    data, theta = load_dataset("development")
    training = training_sessions(data)
    train_theta = {subject: theta[subject][data[subject][2] == 1] for subject in data}
    subjects = np.array(list(data))
    if args.mode == "final":
        holdout, holdout_theta = load_dataset("test", unlock_test=args.unlock_test)
        show(*compare(holdout, holdout_theta, training, train_theta, subjects,
                      np.array(list(holdout)), args.epochs, 42))
        return
    results = []
    for fold, (train, val) in enumerate(KFold(4, shuffle=True, random_state=42).split(subjects), 1):
        result = compare(data, theta, training, train_theta, subjects[train], subjects[val],
                         args.epochs, 42 + fold)
        results.append(result)
        print(f"Fold {fold}, development participants {subjects[val].tolist()}", flush=True)
        show(*result)
    labels, guesses = zip(*results)
    print("\nPooled development CV", flush=True)
    show(np.concatenate(labels), np.concatenate(guesses, axis=-1))


if __name__ == "__main__":
    main()
