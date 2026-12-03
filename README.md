# Streaming EEG Motor Imagery Decoder

Can a model distinguish imagined left-hand movement from imagined right-hand movement early in an EEG trial while maintaining balanced accuracy?

This project will replay prerecorded EEG sample by sample and compare a recurrent decoder that can commit early with fixed-window baselines. The first version will use a public motor-imagery dataset and run entirely offline.

**Status:** Project plan. The decoder, replay demo, and benchmark results are pending.

## First prototype

- Load labeled left- and right-hand motor-imagery trials and replay them in chronological order.
- Train a small PyTorch recurrent model that keeps a hidden state within each trial and updates its prediction as new samples arrive.
- Commit when confidence stays above a validation-tuned threshold for a minimum duration. If the model never meets that condition before the trial ends, record an abstention.
- Show the EEG stream, the class probabilities, and the point where the decoder commits or abstains.

## Evaluation

| Method | Decision rule |
| --- | --- |
| Common Spatial Patterns + Linear Discriminant Analysis (CSP + LDA) | Classify at a fixed window length. |
| Recurrent decoder, fixed window | Read the final prediction at the same window length. |
| Recurrent decoder, early decision | Commit when the confidence rule is met. |

Use the same trial splits for all methods. Fit preprocessing and models on training data, then tune window lengths and confidence rules on validation data. Keep the test set held out, and ensure each replay prediction only uses samples that have arrived by that point.

Report balanced accuracy, time from cue to decision, and the fraction of trials that receive a decision. Show accuracy on committed trials alongside coverage so that abstaining on difficult trials is visible. Plot accuracy and coverage against decision time.

## Milestones

1. Select a public dataset and build a reproducible replay and split pipeline.
2. Implement the fixed-window baselines and the streaming recurrent decoder.
3. Evaluate the decision rule and build the replay demo.
4. Test adaptive step skipping and measure compute savings at comparable accuracy and coverage.

## Run development cross-validation

The benchmark uses PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0.
It reads only the left/right imagined-fist runs (4, 8, and 12), with T1
mapped to left and T2 mapped to right. The fixed split reserves 20
participants before any downloads and assigns 86 to development. Three
128 Hz participants are excluded from this 160 Hz benchmark.

With Python 3.11 or later, install dependencies and run:

```sh
python -m pip install -r requirements.txt
python benchmark.py cv
```

In VS Code, select **EEG development cross-validation** in Run and Debug.
For a smaller development smoke run, use
`python benchmark.py cv --dev-subjects 8 --folds 4 --epochs 5`.
EDF files are cached in `data/development/`.

The default run uses five participant-disjoint folds. In each fold CSP,
feature scaling, LDA, and the GRU are fit on training participants only.
Both classifiers receive identical four-component CSP log-variance
features from trailing 500 ms windows, refreshed every 100 ms after the
cue. LDA predicts from the current window. The GRU also carries state
across windows within the same trial. The bandpass is causal. The
benchmark prints balanced accuracy at 0.5, 1, 1.5, 2, and 3 seconds for
each validation fold, then the fold mean and standard deviation.

## Compare stability-based early exits

Run the same development folds with each feature set:

```sh
python benchmark.py cv --features bandpower --stability
python benchmark.py cv --features csp --stability
python benchmark.py cv --features tangent --stability
python benchmark.py cv --features conv --stability
```

Bandpower uses four features per window: log mean-square power at C3
and C4 in the 8–13 Hz and 13–30 Hz bands. Both bandpass filters are
causal and run before trial extraction. Tangent-space and convolutional
features use seven sensorimotor channels (FC3, FC4, C3, Cz, C4, CP3, CP4)
with the same causal 8–30 Hz bandpass as CSP. Tangent-space windows use
trace-normalized covariance with 10% shrinkage toward a scaled identity,
then a matrix log at the training fold's mean covariance. The compact
convolutional encoder learns from labeled windows in the training fold,
then provides the same frozen eight features to LDA and GRU.

Both classifiers exit at the first
three consecutive updates that agree on the class and have a probability
range of at most five percentage points. Trials that reach the deadline
use the prediction at 3 seconds. The output reports balanced accuracy
across all trials, mean time from cue to decision, and the fraction
decided strictly before 3 seconds.

## Replay participant calibration

```sh
python personalize.py
```

The replay uses the same five development folds and stability rule.
Participants in each validation fold begin with the population CSP and GRU.
Their trials are replayed in recording order. After each block of five trials,
earlier labels can be used to recalibrate, once at least two trials per class
are available. The three variants keep the model frozen, recalibrate just the
linear GRU head, or update CSP and recalibrate that same head. Adaptive CSP
blends class covariance estimates with a population prior equivalent to 12
trials per class. The recurrent weights and population feature scaling are fixed
in all variants. This replay uses development data only.

## Ten-second motor imagery replay

```sh
python shin2017.py cv
```

This experiment uses the original TU Berlin Shin 2017 Experiment A
EEG release. It extracts ten seconds from each imagery-onset marker at
200 Hz and applies a causal 8–30 Hz filter before trial extraction.
Five participant-disjoint folds cover participants 01–25. The released
bundle for participants 26–29 is reserved for final evaluation and stored
under a separate cache path only if explicitly unlocked.

Both variants train CSP and recurrent weights on the fold's training
participants and then freeze them. The personalized variant updates
just the classifier head using labeled, completed blocks of five trials.
By default the replay uses stability-only reporting. It publishes the
first stable class and continues to process the rest of the trial. A
stable opposite class replaces the most recent report. Unstable
updates leave the report in place. If a trial never produces a stable
report, it uses the raw 10-second prediction at the deadline.

The output tracks first-report accuracy and latency, final-report
accuracy, how often the report changed, and how often the final report
corrected or reversed a correct first decision. It also shows the raw
prediction accuracy at 1, 2, 3, 4, 6, 8, and 10 seconds.

To reproduce the earlier confidence-gated first-exit comparison, run
`python shin2017.py cv --confidence 0.8`. The output includes accuracy and
latency among trials that qualified before the deadline, as well as results
across all trials with the 10-second fallback.

The VS Code **Shin 2017 development cross-validation** launch uses only
development bundles. **Shin 2017 final evaluation (locked)** uses the same
three access controls described below, with `--unlock-test` added to that
launch only when authorizing evaluation on participants 26–29.

## Estimate whether the current report is wrong

```sh
python error_risk.py
```

Nested participant cross-validation on Shin development data fits a logistic
error predictor on out-of-fold personalized GRU reports. It uses the current
probability assigned to the reported class, recent probability behavior,
elapsed time, and the report's age and revision count. Its target is whether
the current report disagrees with the trial label. Earlier labels may still
personalize the GRU head during replay, following the same blockwise protocol.

The benchmark compares the report-history model against a calibrated
confidence-only baseline and a constant training-fold error rate. It prints
AUROC, Brier score, thresholded balanced accuracy, and calibration by time
and by predicted-risk bin. Results are per reported update, so successive
updates from the same trial are correlated. The test archives stay locked.

## Gate reports using estimated error risk

```sh
python report_gates.py
```

Compare stability alone, stability plus calibrated confidence, and
stability plus learned error risk. On each outer fold, both gates choose
a cutoff on inner out-of-fold replays to target a 1.25-second mean first
report. Neither cutoff is selected on the outer evaluation participants.
The ungated stability stream runs in parallel to supply causal history
features. A gate applies to the first stable report and to later revisions.
If a gate blocks every candidate, the raw prediction at the deadline is
used. Wrong and right flips are the proportions of trials with at least
one reversal to a wrong or correct class, respectively.

To include CPU processing latency, run
`python report_gates.py --workers 3 --measure-latency`. The five-fold
policy replay runs first. Then each policy is timed alone on one CPU
thread, using eight raw development trials from one participant per
fold and a 20-sample packet every 100 ms. Timing includes causal
filtering with carried state, the trailing CSP window, feature scaling,
a stateful GRU step, and the reporting gate. The classifier and gate
parameters come from the matching fold. The timing phase checks that
the single-packet predictions and first/final decisions match the
batch replay. The adjusted first-report time adds the measured mean
processing delay on the first-report packet to the fold mean;
it excludes acquisition hardware, transport, and display overhead.

## Four-class Zhou cross-day benchmark

```sh
python zhou2020.py cv
```

The Zhou 7-day development benchmark uses left hand, right hand, both
feet, and cued idle. Four participant-disjoint folds are stratified by the
recording montage. Each fold trains population CSP and a four-output GRU
on the training participants. For each evaluation participant, the
personalized variant fits only the classifier head using days 1–5;
both heads are evaluated on available recordings from days 6–7. S20
has recordings through day 6.

The initial run uses run 1 from each day (typically 40 trials); select
more with `--runs-per-day 2` through `--runs-per-day 6`. The loader reads
selected members from the per-participant Zenodo ZIPs by byte range and
caches only extracted trial arrays. The model uses the 26 common EEG
channels, causal 8–30 Hz filtering before decimation to 100 Hz,
one-vs-rest CSP, 500 ms windows, and 100 ms updates. The first class to
meet the three-update stability rule is committed for the trial. If no
class qualifies, the prediction at five seconds is used. Results include
balanced accuracy, decision latency, and per-class recall. The separate
revision benchmarks replay policies that can change earlier reports.

Participants 04, 08, 15, and 19 are reserved. Their archives are accessed
only by the explicitly unlocked `zhou2020.py final` path, through the same
three controls as the other datasets.

### Four-class revision policies

Run `python zhou_revisions.py` to compare one fixed decision at five
seconds, stability with revisions, and stability with risk-gated revisions.
The gate leaves the first report unchanged. It evaluates stable replacement
candidates using their GRU probabilities, winning class, probability margin,
recent stability and elapsed time. The logistic risk model and its cutoff use
only inner out-of-fold predictions. Of the cutoffs within 0.5 percentage
points of the best inner final balanced accuracy, selection favors fewer wrong
reversals. All three policies use the same personalized decoder and outer folds.

### Theta-based publication gate

Run `python zhou_theta_gate.py` to test a separate frontal theta proxy on
the same four development folds. The CSP/GRU still uses only 8–30 Hz.
The publication gate uses causal 4–8 Hz power averaged over Fz and FCz
in the trailing two seconds, relative to a two-second baseline ending
one second before the imagery starts. The default gate opens at +1 dB.
A closed gate suppresses both new reports and revisions. The decoder
keeps updating internally and the policy abstains if the gate never
permits a stable report.

The comparison includes stability alone and stability delayed to two
seconds, both with abstention instead of a forced deadline report. It
reports coverage by class and final accuracy on the common covered
trials. The theta proxy is a hypothesis about attention; this dataset
contains no measured focus labels.

### Theta as a decoder feature

Run `python zhou_theta_features.py` to compare the eight motor-imagery CSP
features with the same eight features plus a continuous frontal theta-power
change feature. The feature uses the gate experiment's Fz/FCz reference and
two-second trailing window. Before that window is available, it takes the
neutral baseline-change value of 0 dB. Both models use the same CSP filters,
four participant-disjoint folds, head personalization protocol and
stability-only reporting. The theta feature does not gate reports.
The comparison reads the required early-day theta only for development
participants; the published theta-gating command still loads late days only.

### Fixed-time CSP + LDA comparison

Run `python zhou_lda_comparison.py` to compare the theta-augmented personalized
GRU with CSP + shrinkage LDA at 2, 3, 4, and 5 seconds. The comparison keeps
the same population CSP filters and participant splits. LDA sees either the
most recent 500 ms or all EEG from task onset to the decision time. At each
time, fit a population LDA on the training participants and a personalized
LDA on each evaluation participant's days 1–5. All methods are scored on
the same available days 6–7 trials.

### Filter-bank benchmarks

Run `python zhou_filterbank.py` to compare filter-bank CSP + shrinkage LDA
and a compact FBCNet-style model on the same Zhou participant folds at a
fixed two-second decision time. Both branch the cached 8–30 Hz input into
four causal sub-bands: 8–12, 12–16, 16–22, and 22–30 Hz. The sub-band
filters start at imagery onset. The FBCNet-style model uses eight learned
spatial filters per band, four temporal log-variance bins, and a linear
classifier. The population models use training participants only.
Personalized LDA is refit on days 1–5; personalized FBCNet freezes the
encoder and updates only the head on those days. Evaluation uses the
same available days 6–7 trials as the existing GRU comparison.

### Riemannian covariance baseline

Run `python zhou_riemannian.py` to compare tangent-space logistic regression
with the personalized theta GRU on the same two-second trials. The baseline
uses trace-normalized covariance on the existing 26-channel 8–30 Hz input,
with 10% shrinkage toward a scaled identity. It projects covariance into the
tangent space at the affine-invariant mean of the training participants.
Both a 500 ms trailing window and a two-second prefix are evaluated.
Population logistic regression uses training participants, and each
personalized logistic classifier uses that evaluation participant's days 1–5
with the same frozen tangent reference.

## BCI Competition IV 2a comparison

Run `python bci2a_comparison.py cv` for left hand, right hand, both feet,
and tongue. Cue onset is two seconds after the trial start marker. The
benchmark uses 22 EEG channels at 250 Hz and scores fixed decisions two
and four seconds after the cue. The GRU uses the same architecture as
Zhou with sample counts adjusted to preserve the 500 ms window and
100 ms cadence. Theta is relative to the two seconds before the cue.

Population training uses first-session T recordings from other development
participants. The GRU personalizes its head on the evaluation participant's
T recordings. Riemannian logistic regression compares a frozen population
classifier with personalized classifiers anchored at either the population
or the participant's T-session covariance mean. All scores use the same
second-session E trials. The experiment includes all labeled task trials,
including trials marked as artifacts in the source.

Participants A04 and A08 are reserved. Accessing either participant's
recordings requires the locked final-evaluation path and the same three
controls described below.

### BCI2a inference latency

Run `python bci2a_latency.py` to time the personalized Riemannian pipeline
and theta GRU on 48 raw trials from the first development fold's two
evaluation participants. One CPU thread handles both pipelines, in
alternating order, with 100 ms EEG packets. The Riemannian decoder carries
covariance moments forward and applies its matrix log and logistic head at
the two- and four-second deadlines. The GRU advances its state every
100 ms after the first complete CSP window. Both replays include causal
filtering and verify decision parity against batch inference.

Deadline delay is the CPU time after the final packet arrives, including
any backlog from previous packets. Total CPU time sums work over the replay
through that deadline. Hardware acquisition, transport, user calibration,
training, and display latency are outside these timings.

### BCI2a two-second ablation

Run `python bci2a_ablation.py` to compare the prior BCI2a result with
fixed-time alternatives on the same development folds. Logistic
regression uses either Riemannian covariance or CSP power from the
two-second prefix, final 500 ms window, or concatenated trailing-window
history. The prefix comparison tests CSP fitted either on population
training participants or on each evaluation participant's first session.
GRU variants keep the original head adaptation and compare all-window
training with two-second-only loss and an input ablation without theta.
A separate logistic classifier refits the original GRU's frozen two-second
hidden representation on first-session trials.

### BCI2a aligned CSP and covariance recurrence

Run `python bci2a_adapted_gru.py` to compare the two-second frozen population
CSP GRU with a GRU trained and evaluated on personalized CSP filters. Each
participant's first-session CSP components are matched within their class
pair to the fold's population reference. All GRU readouts are refit with
logistic regression on the participant's first-session two-second states.
The direct classifier uses the same personalized CSP window history.
The covariance GRU instead uses full 22-channel covariance prefixes, projected
at the population's two-second training-only Riemannian mean. The standalone
covariance baseline uses a first-session personal reference. No model
receives theta in this experiment.

### Aligned personal CSP on Zhou

Run `python zhou_adapted_csp.py` to benchmark aligned personal CSP with a
logistic readout on the same Zhou development folds. Both variants use
all 500 ms CSP windows available from cue onset to the fixed decision
time and share the same personalized classifier protocol. The aligned
variant fits each participant's CSP using days 1–5 before matching the
within-class components to the population reference. The comparison
scores separate readouts at 2, 3, 4, and 5 seconds on days 6–7.

## PhysioNet matched personalized-model comparison

Run `python physionet_models.py` for a fixed two-second left-versus-right
decision on the original PhysioNet development dataset. The five
participant-disjoint folds fit population models using other participants'
first two imagery runs (4 and 8). Each evaluation participant uses their
own runs 4 and 8 for calibration and run 12 for scoring. This measures
within-session transfer across runs. The comparison includes population
and aligned personal CSP-history logistic models, the GRU given the same
aligned personal CSP features, the population CSP + theta GRU with a
personalized head, and personal Riemannian covariance + logistic regression.
The theta feature follows the Zhou trailing-window and pre-cue reference
protocol. All methods use the same trial and time cutoff.

## Held-out test access

The test participants are reserved by ID in `benchmark.py`. Their EDF
files are downloaded into `data/test/` only during an authorized final
evaluation. Cross-validation rejects test unlock requests and the data
loader rejects participant IDs outside the requested partition.

Final evaluation requires all three controls to be changed manually in
VS Code. Set both `allow_test_data` and `confirm_final_evaluation` to
`true` in `test_access.toml`, then add `"--unlock-test"` to the
**EEG final evaluation (locked)** launch configuration's arguments.
Choose the final model settings using development results before opening
the holdout. Restore the flags and remove the launch argument after use.
