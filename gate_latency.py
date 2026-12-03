"""Time the reporting policies on one live-sized CPU stream."""

from collections import deque
import pickle
from time import perf_counter_ns
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, sosfilt
import torch

from error_risk import risk_feature_row
from personalize import UPDATE_INTERVAL, fit_personal_head
from stability_reporter import StabilityReporter
import shin2017 as shin

TIMED_TRIALS = (1, 5, 10, 20, 30, 40, 50, 59)
BANDPASS = butter(4, (8, 30), fs=shin.RATE, btype="bandpass", output="sos")


def raw_trials(subject):
    folder = shin.b.ROOT / "data" / "shin2017" / "development"
    bundle = next(bounds for bounds in shin.DEVELOPMENT_BUNDLES if bounds[0] <= subject <= bounds[1])
    with ZipFile(shin.archive_path(folder, *bundle)) as archive:
        recordings = shin.subject_mat(archive, subject, "cnt")
        markers = shin.subject_mat(archive, subject, "mrk")
    result = {}
    for index, session in enumerate(shin.MOTOR_IMAGERY_SESSIONS):
        samples = np.ascontiguousarray(recordings[session].x[:, :30].T)
        marker = markers[session]
        for trial in TIMED_TRIALS:
            row = trial - index * 20
            if 0 <= row < len(marker.time):
                start = int((marker.time[row] - 1) // 5)
                zi = np.zeros((len(BANDPASS), samples.shape[0], 2))
                _, state = sosfilt(BANDPASS, samples[:, :start], axis=-1, zi=zi)
                stop = start + 10 * shin.RATE
                result[trial] = (samples[:, start:stop], state)
    return result


def linear_gate(model, threshold):
    scaler, logistic = model.steps[0][1], model.steps[1][1]
    weights = logistic.coef_[0] / scaler.scale_
    intercept = logistic.intercept_[0] - weights @ scaler.mean_
    if threshold == 0:
        cutoff = -np.inf
    elif threshold == 1:
        cutoff = np.inf
    else:
        cutoff = np.log(threshold / (1 - threshold))
    return weights, intercept, cutoff


@torch.inference_mode()
def time_trial(raw, state, pipeline, head, mode, gate):
    filters, scaler, gru, _ = pipeline
    shadow = StabilityReporter()
    recent = deque(maxlen=5)
    previous = None
    last_changed = revisions = 0
    published = None
    first_step = None
    hidden = None
    trailing = np.empty((raw.shape[0], 0), dtype=np.float32)
    costs, probabilities = [], []
    for end in range(shin.STRIDE, raw.shape[1] + 1, shin.STRIDE):
        start_ns = perf_counter_ns()
        fresh, state = sosfilt(BANDPASS, raw[:, end - shin.STRIDE:end], axis=-1, zi=state)
        trailing = np.concatenate((trailing, fresh.astype(np.float32)), axis=1)[:, -shin.WINDOW:]
        if end >= shin.WINDOW:
            variance = (filters @ trailing).var(axis=-1)
            logvar = np.log(np.maximum(variance / max(variance.sum(), 1e-30), 1e-12))
            features = (logvar - scaler.mean_) / scaler.scale_
            output, hidden = gru(torch.as_tensor(features, dtype=torch.float32).view(1, 1, -1), hidden)
            p_right = np.float32(head(output[0, -1]).softmax(dim=0)[1].item())
            step = len(probabilities)
            probabilities.append(p_right)
            changed = shadow.update(p_right)
            if mode == 2:
                recent.append(p_right)
                if changed is not None:
                    last_changed = step
                    revisions += int(previous is not None)
                    previous = changed
            window = shadow.recent
            if len(window) == 3:
                low, high = min(window), max(window)
                if (low >= 0.5 or high < 0.5) and high - low <= 0.05:
                    candidate = int(low >= 0.5)
                    accepted = mode == 0
                    if gate is not None:
                        weights, intercept, cutoff = gate
                        if mode == 1:
                            current_risk = 1 - p_right if candidate else p_right
                            accepted = weights[0] * current_risk + intercept <= cutoff
                        else:
                            row = risk_feature_row(
                                np.asarray(recent), candidate, shin.TIMES[step],
                                shin.TIMES[step] - shin.TIMES[last_changed], revisions,
                            )
                            accepted = weights @ row + intercept <= cutoff
                    if accepted:
                        published = candidate
                        if first_step is None:
                            first_step = len(costs)
        costs.append((perf_counter_ns() - start_ns) / 1e6)

    if first_step is None:
        first_step = len(costs) - 1
    # Account for backlog if any single update exceeds the packet interval.
    backlog = 0.0
    delays = []
    for cost in costs:
        delays.append(backlog + cost)
        backlog = max(0.0, backlog + cost - 100.0)
    if published is None:
        published = int(probabilities[-1] >= 0.5)
    return costs, delays[first_step], first_step, published, np.array(probabilities)


def benchmark_latency(data, payloads, nominal_latencies):
    from report_gates import METHODS, candidate_updates, first_steps, score_candidates
    from error_risk import report_features

    torch.set_num_threads(1)
    scores, first_delays, revision_checks = ([[] for _ in METHODS] for _ in range(3))
    trials, labels, _ = data
    for payload in payloads:
        pipeline, models, settings, subject, indices = pickle.loads(payload)
        filters, scaler, gru, head = pipeline
        raw = raw_trials(subject)
        values = shin.csp_windows(trials[indices], filters)
        values = scaler.transform(values.reshape(-1, 4)).reshape(values.shape)
        with torch.no_grad():
            hidden, _ = gru(torch.as_tensor(values, dtype=torch.float32))
        gates = (None, *(linear_gate(model, setting[0]) for model, setting in zip(models, settings)))
        for trial, (samples, zi) in raw.items():
            start = trial // UPDATE_INTERVAL * UPDATE_INTERVAL
            prior = labels[indices[:start]]
            current_head = head
            if np.all(np.bincount(prior, minlength=2) >= 2):
                current_head = fit_personal_head(head, hidden[:start], prior)
            with torch.inference_mode():
                reference = current_head(hidden[trial]).softmax(dim=-1).numpy()[:, 1][None, :]
            # Warm the operators before each trial, then rotate policy order across trials.
            time_trial(samples[:, :shin.RATE], zi, pipeline, current_head, 0, None)
            candidates = candidate_updates(reference)
            features, _, ids, steps = report_features(reference, shin.TIMES)
            risks = score_candidates(models, features, ids, steps, candidates)
            masks = (candidates, *(risk <= setting[0] for risk, setting in zip(risks, settings)))
            for mode in np.roll(np.arange(3), trial % 3):
                costs, delay, first, final, probabilities = time_trial(
                    samples, zi, pipeline, current_head, mode, gates[mode],
                )
                np.testing.assert_allclose(probabilities, reference[0], rtol=1e-4, atol=1e-5)
                mask = masks[mode][0]
                expected_first = int(first_steps(masks[mode])[0]) + shin.WINDOW // shin.STRIDE - 1
                eligible = np.flatnonzero(mask)
                expected_final = int(reference[0, eligible[-1] if len(eligible) else -1] >= 0.5)
                revision_checks[mode].append(first == expected_first and final == expected_final)
                scores[mode].extend(costs)
                first_delays[mode].append(delay)
    print("\nSingle-thread CPU replay, 100 ms EEG packets")
    print("Policy                     Median ms    P95 ms    P99 ms    First-report delay ms    Adjusted first report s    Parity")
    for name, raw_costs, delays, nominal, checks in zip(
        METHODS, scores, first_delays, nominal_latencies, revision_checks,
    ):
        median, p95, p99 = np.percentile(raw_costs, [50, 95, 99])
        mean_delay = np.mean(delays)
        print(f"{name:<26} {median:>9.3f} {p95:>9.3f} {p99:>9.3f} {mean_delay:>22.3f}"
              f" {nominal + mean_delay / 1000:>23.6f} {sum(checks):>6}/{len(checks)}")
