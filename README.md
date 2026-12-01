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
