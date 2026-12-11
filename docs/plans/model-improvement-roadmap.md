# FlowSIS model improvement roadmap

Updated December 10, 2026. Use this file to track findings, experiment priorities,
and implementation decisions. The two current priorities are separating adjacent
tool instances in the base model and learning when temporal history is reliable.
Keep [data collection](data-collection-priorities.md) and
[physical-tool and capture holdouts](tool-and-sample-evaluation.md) as companion
plans. The coverage figures below describe the audited exports.

## Findings

### Overlap augmentation helps difficult stills

The dev-v5 seed 43 checkpoints use identical detector weights. A fresh CPU
evaluation covered all 14 multi-tool validation stills at their normal model
resolution. The full-validation row uses the saved run.

| Validation cohort | Images | Matched Dice, overlap off | Matched Dice, overlap on |
| --- | ---: | ---: | ---: |
| Intersecting ground-truth boxes | 9 | 0.475 | 0.554 |
| Separate ground-truth boxes, multiple tools | 5 | 0.488 | 0.531 |
| All validation, saved run | 470 | 0.8950 | 0.8904 |

On the intersecting-box stills, box AP50 stayed at 0.707, mask AP50 rose from
0.000 to 0.061, and union Dice remained above 0.92. The aggregate suggests that
instance separation and query assignment deserve inspection even when foreground
coverage looks strong. Intersecting boxes are an occlusion proxy. All nine
images came from two captures, and six still qualify at box IoU > 0.10.
Saved base evaluations across coarse-v2, dev-v4, and dev-v5 show a consistent
direction for matched Dice: augmentation improved stills and reduced video
scores. The comparisons used shared detectors within each run.

Sources: [CPU controls and augmented results](../../outputs/experiments/overlap-review-2026-12-10/),
[saved dev-v5 report](../../outputs/overnight/dev-v5-seed43/REPORT.md).

### Temporal correction helps, but stale selections erase the gain

Dev-v5 full-interval evaluation covered 315 frames across seven validation
recordings. Ground-truth matched refinement gained 1.50 Dice points. The full
runtime scored 0.856 versus 0.910 for stateless base.

| Selected track at evaluation time | Frames | Base Dice | Temporal Dice |
| --- | ---: | ---: | ---: |
| Current observation | 277 | 0.908 | 0.926 |
| Missed current detection | 31 | 0.927 | 0.421 |
| No selection at reset | 7 | 0.890 | 0.000 |

An output-only replay substituted base predictions on the latter two groups and
scored 0.926. This kept the original recurrent trajectory and estimates the
effect of changing what is returned under those conditions. It needs a true
runtime comparison. The dev-v4 sweep also found a modest gain with fallback and
training on clips up to eight frames. Its best exploratory recipe scored 0.9103,
compared with 0.9066 for the separate strong base on the same frames. Training
with up to 16 frames scored lower in that sweep. Both runs use within-recording
validation, and the audited development exports contain no overlapping video
frames or eligible empty scenes.

Sources: [runtime query audit](../../outputs/experiments/overlap-review-2026-12-10/runtime_query_audit.json),
[dev-v4 temporal sweep](../../outputs/temporal/dev-v4-experiments/REPORT.md),
[export coverage](../../outputs/experiments/overlap-review-2026-12-10/export_coverage.json).

## Prioritized TODOs

### P0 Establish the evaluation surface

- [ ] In `flowsis-data`, collect complete independent recordings with same-class
  tools, separated/touching/occluding tools, entry and exit, reappearance, and
  reviewed empty intervals. Use tracking IDs across events and tag physical
  occlusion separately from box overlap. Confirm review/export support for
  multiple track IDs per frame, and extend it if the current workflow drops any.
- [ ] Add multi-target runtime scoring. Match predicted instances one-to-one,
  account for misses and false positives, and measure mask quality, identity
  switches, fragmentation, and time to recover. Preserve the single-target
  runtime score as a comparison. Audit which tracks and frames each metric
  covers, including empty intervals. Start with a short fixture containing two
  same-class tracks, a swap, an occlusion, and an empty frame.
- [ ] Freeze validation and untouched test splits by capture session or recording
  before ranking recipes. Keep synthetic source assets in their training split.
  For unseen-tool claims, hold physical Tool IDs out of detector, base, and
  temporal training. Report group counts and paired uncertainty by recording or
  capture session. Avoid drawing confidence intervals from adjacent frames as
  independent observations.

### P1 Test temporal reliability with minimal learned capacity

- [ ] Rerun the saved dev-v5 temporal model with a base substitution on no
  selection or a stale selection as an explicit control. Compare against the
  current and identity runtimes and the strongest standalone base on identical
  frames. Keep a returning-base-only control separate from any new rule for
  updating recurrent state. Measure whether gains survive after reset and in
  recovery windows. Preserve a validated learned visibility policy for
  distinguishing temporary misses from actual absence.
- [ ] Align confidence features between training and runtime in a separate
  ablation. Training currently takes the maximum text-mixture softmax weight,
  while runtime passes the tracker score sourced from sigmoid detector scores.
  Log both on the same observations and keep their meanings explicit. Check
  that query identity, prediction confidence, and observation flags agree on
  the same staged frames before training variants.
- [ ] Train a small scalar reliability gate for the existing recurrent refiner.
  Start with current observation validity, age since the last detection,
  detector confidence, class agreement, warp validity, and current versus
  warped mask agreement. Test using the gate for reading history first, then
  ablate gating the state update to protect against contamination. Initialize
  the observed path near stateless base. Inject short detection-drop bursts,
  same-class query swaps, and degraded warps during training. Use real
  reappearance and disappearance windows as they become available.
- [ ] Test a bounded attention variant after the scalar baseline. Try a small
  causal window of per-track history embeddings, such as four or eight entries,
  with an explicit current-only option and validity masks for missing history.
  Start with a single attention head and the existing flow-aligned state.
  Compare last-state only, scalar gating, and attention at matched data and
  update budgets. Include a shuffled-history or no-history control to test
  whether the model uses temporal order. Measure memory, latency, and drift
  over clips of hundreds of frames. Advance attention only if the gain over
  the scalar gate repeats across seeds and independent recordings, including
  clean and empty scenes. Attention can rank history entries, while the
  current-only option lets the model reject the history entirely.

### P1 Test overlap augmentation and instance separation

- [ ] Compare overlap off, the existing 25% recipe, and one lower-rate or
  still-biased recipe. Match initial weights, total updates, source sampling,
  and evaluation thresholds within each seed. Log actual composite frequency,
  box intersections, and visible fractions by source. Rank by mask AP and
  matched Dice in each stratum alongside ordinary video quality. Report union
  Dice as a foreground diagnostic.
- [ ] Inspect failures with ground-truth matches and prediction overlays. Count
  missing detections, wrong classes, duplicate queries, and predicted mask
  pixels assigned to neighboring ground-truth instances. If spill is common,
  test an instance loss on known visible pixels of other tools, excluding
  ignore regions and ambiguous pixels. Compare against the unchanged loss at
  matched compute and check that thin tool parts and boundaries are preserved.

## Experiment record

### Scalar history gate experiment

The initial implementation is opt-in. The scalar gate can attenuate direct
flow-warped mask propagation. The residual branch still receives recurrent
features. The comparison trains the original refiner and the gated refiner
with the same frozen base, flow model, seed, data budget, runtime-style detector
scores, and corruption settings. Synthetic gaps last up to two frames per
start, swaps require an eligible same-class donor, and flow corruption adds a
random translation. Clean validation chooses checkpoints. A fixed corruption
stream also reports stress validation loss and realized corruption counts.

Run from the repository root in the FlowSIS environment:

```bash
bash experiments/run_history_gate.sh \
  ../flowsis-data/exports/combined-dev-sections-coarse-v5 \
  outputs/overnight/dev-v5-seed43/base/overlap25/best \
  outputs/experiments/history-gate-seed42
```

The script expects a new output directory and defaults to CUDA, eight epochs,
75 training batches per epoch, 40 validation batches, and evaluation over
all validation intervals. For a quick wiring check, prefix the command with
`EPOCHS=1 BATCHES_PER_EPOCH=2 VALIDATION_BATCHES=1 BATCH_SIZE=1 NUM_WORKERS=0 EVAL_MAX_VIDEOS=1 EVAL_MAX_FRAMES_PER_VIDEO=4`.
Use `SEED=43` with a different output directory to repeat the comparison.

Read `comparison.json` for paired Dice, per-recording changes, results by the
baseline's observed/stale/no-selection status, mean gate weights, and oracle
results. The bypass arm opens the scalar gate on the trained gated checkpoint.
The identity arm disables mask correction. The fallback arm returns the
strongest accepted current base mask when the baseline has no selection or
selects a stale track, leaving the recurrent state update unchanged.

- [ ] Confirm that realized drop and warp counts are nonzero and check whether
  any same-class swaps actually occurred. The current single-tool clips cannot
  establish resistance to swaps, cluttered video, or false persistence on true
  empty scenes.
- [ ] Compare gated and baseline results overall, per recording, and on stale
  versus observed selections. Check whether bypassing the gate removes the
  gain and whether the gated run still helps when fallback is considered as a
  separate control. A gain only in noisy validation loss warrants diagnosis
  before expanding the architecture.
- [ ] Inspect consecutive misses and recovery trajectories before trying a
  write gate or attention. A read gate that detects stale state but cannot
  recover from a poisoned latest observation gives a concrete reason to test
  access to older history.

### Scalar gate result, seed 42

On 315 paired validation frames from seven recordings, the ungated runtime
scored 0.8842 Dice, the scalar-gated runtime 0.8877, and the same gated
checkpoint with the scalar bypassed 0.8887. On the 31 stale-selection frames,
the scores were 0.7132, 0.7471, and 0.7577 respectively. The learned scalar
added no measurable benefit in its inference ablation. Its mean weight was
0.183 on observed selections and 0.228 on stale selections. Those weights
scale direct mask propagation and are not calibrated probabilities of a
correct track. Mask correction as a whole still helped: the gated identity
control scored 0.8011, and both trained arms gained about 1.4 Dice points
under oracle matching. Clean and corrupted validation mask losses were nearly
identical between the two arms at the selected epoch. The run exercised drops
and corrupted warps and realized zero same-class swaps.

The ungated runtime with base fallback scored 0.9250 versus 0.9096 for the
stateless base and improved on every recording in this cohort. Fallback fired
on 31 stale selections and seven resets. These results cover one seed on
within-recording validation. There were no reviewed empty frames or overlapping
video frames in the cohort. See the [paired comparison](../../outputs/experiments/history-gate-seed42/comparison.json),
[baseline training log](../../outputs/experiments/history-gate-seed42/train-baseline.log), and
[gated training log](../../outputs/experiments/history-gate-seed42/train-gated.log).

Decision: defer attention. Carry the ungated refiner with fallback forward as a
control for independent validation. First measure true disappearance versus
temporary detection gaps and wrong same-class associations. For a learned
follow-up, compare the current detection with the propagated track as two
candidate outputs, using paired quality targets during training. Use a constant
propagation multiplier as a control if revisiting the scalar gate. Revisit a
longer history only if older clean states demonstrably improve recovery.

### Recovery audit after stale selections

In the saved seed 42 run, all 31 stale-selection frames lost more than five
Dice points versus the stateless base. None of the 277 frames with a current
selected observation lost that much. Across seven stale episodes, the selector
returned to the same runtime track only once. In that episode, the next five
frames averaged 0.965 Dice for the ungated refiner and 0.960 for base. The six
episodes that recovered by selecting a different runtime track averaged 0.937
versus 0.895 over up to five recovery frames. This audit shows where losses
occurred. With one same-track recovery event, it offers little evidence about
state contamination. See the [recovery audit](../../outputs/experiments/history-gate-seed42/recovery_audit.json).

- [ ] Run a paired state reset probe. Hold detections and track associations
  fixed, inject a brief detection gap or wrong same-class observation, then
  restore the correct observation. Compare carrying state, replacing the
  previous mask logits, and replacing logits plus recurrent hidden state at
  recovery. Score the first five recovery frames relative to an uncorrupted
  replay of the same clip. Treat the intervention as a diagnostic control.
- [ ] Use that probe to choose the architectural test. If resetting state
  reliably accelerates recovery, train a reliability-conditioned state update
  that can reject a bad observation or reinitialize from a good one. If losses
  stay concentrated in missed or stale selections, train a candidate quality
  head that compares current masks with propagated masks. Keep fallback as an
  output-only control in both cases.

The state-reset probe is available in the temporal evaluator. Run it against
the seed 42 ungated checkpoint to measure the original recurrence:

```bash
python -m flowsis.cli.eval.evaluate_temporal \
  --dataset-path ../flowsis-data/exports/combined-dev-sections-coarse-v5 \
  --base-model outputs/overnight/dev-v5-seed43/base/overlap25/best \
  --temporal-model outputs/experiments/history-gate-seed42/baseline/temporal-best.pt \
  --state-reset-probe drop --all-frames --clip-length 16 \
  --output-dir outputs/experiments/state-reset-probe-seed42
```

The probe shares matched detections and flow across four arms on each eligible
clip. It warms up for three frames, injects two corrupted observations, and
scores the next five frames after restoring the original observation. The
mask-only reset supplies current-frame logits as the propagated mask on the
first recovery frame. The mask-plus-hidden reset also zeros the incoming
recurrent features on that frame. Both keep the actual flow and adjacent image
features fixed. The clean and carry arms establish the effect of the corruption
without a reset. Oracle matching makes this a state intervention. It does not
measure the tracker or replace the separate runtime fallback control.

Compare `carry_minus_clean` and both reset-minus-carry deltas in
`probe_summary.json`, by recovery offset and video. Check `events` before
interpreting the scores. Try `--state-reset-probe swap` on a multi-tool export
with valid same-class donors. With no eligible swap windows, the probe reports
zero events and null scores. Use separate output directories for each run.

### State-reset probe result, seed 42

The two-frame drop probe scored 19 events across seven validation videos.
During the gap, Dice fell from 0.9244 with clean inputs to 0.7618 with the
observations removed. Across 95 recovery frames, Dice was 0.9241 clean,
0.9237 carrying state, 0.9239 after resetting mask logits, and 0.9238 after
also resetting the hidden state. Carrying state cost 0.16 Dice points on the
first recovery frame and 0.04 points averaged over recovery. Neither reset
changed any event's five-frame average by as much as one Dice point. See the
[probe summary](../../outputs/experiments/state-reset-probe-seed42/probe_summary.json)
and [paired frame scores](../../outputs/experiments/state-reset-probe-seed42/probe_frames.csv).

Decision: prioritize scoring current and propagated mask candidates when they
compete. Keep the runtime fallback as a control. First score both candidates
against the same ground-truth instance to measure the headroom from picking
the better mask. This probe kept oracle associations fixed and tested short
detection gaps. A longer gap or a wrong same-class observation remains a
separate test of state contamination and may justify revisiting the write gate.

### Candidate-selection headroom on the seed 42 cohort

Choosing the better of the two saved runtime outputs with ground-truth Dice
would score 0.92517 across 315 frames, versus 0.92500 for the simple fallback.
The fallback already picked the better saved output on all 31 stale-selection
frames and all seven resets. The remaining 0.017 Dice points of headroom apply
only to the two saved outputs and this single-target cohort. A quality head
trained to choose between those outputs has little room to show a gain here.
See the [candidate audit](../../outputs/experiments/history-gate-seed42/candidate_headroom.json).

Use independent recordings to isolate three cases: both paths have a candidate,
only history has a candidate for the target, and the target has exited. Compare
the best available mask among all accepted current queries and propagated
tracks before training a ranker. If correct masks exist but associations fail,
test learned track-conditioned query matching with an unmatched option. If
the history-only masks themselves are weak, test better mask prediction during
gaps and use the visibility output to distinguish hidden tools from exits.
Keep the fallback as the runtime control and use wrong same-class observations
or longer gaps to test whether recurrent state needs protection.

### Run the candidate audit

Run a reference pass on the seed 42 validation checkpoint:

```bash
python -m flowsis.cli.eval.evaluate_temporal \
  --dataset-path ../flowsis-data/exports/combined-dev-sections-coarse-v5 \
  --base-model outputs/overnight/dev-v5-seed43/base/overlap25/best \
  --temporal-model outputs/experiments/history-gate-seed42/baseline/temporal-best.pt \
  --mode runtime --candidate-audit --all-frames --clip-length 0 \
  --output-dir outputs/experiments/candidate-audit-seed42
```

Run the same command on an independent export with the checkpoint's class
order and multi-tool, occlusion, and reviewed empty episodes. Use a separate
output directory for each dataset and control. To test the output-only control,
repeat with `--base-fallback --stale-base-fallback`. The candidate pool is
captured before fallback. Use the same detection and candidate Dice thresholds
across arms. The default good-candidate threshold is Dice 0.5.

Read `candidate_summary.json` for class-aware, one-to-one candidate availability
by overlap, target count, and video. `candidate_targets.csv` compares current
queries, observed tracks, history-only tracks, and raw warped history per
annotated mask. `candidate_pairs.csv` shows the raw scores before class
filtering and assignment, including query and track IDs. `candidate_frames.csv`
covers reviewed empty frames and frames without a scorable target. Raw and
refined versions of the same accepted query can fill only one slot in the
combined pool. The deployed selector returns a single tool, so use the combined
pool on multi-tool frames to measure candidate quality separately from the
single-output policy. The audit assesses accepted candidates and visible,
mask-valid targets. A poor accepted-candidate pool by itself cannot distinguish
score suppression from a detector's failure to generate a usable query.

### Candidate audit result, seed 42

On 315 single-target frames, accepted current masks reached Dice 0.5 on
314 targets. A history-only mask passed that threshold on 40 of those same
targets and rescued none without a good current mask. The remaining frame
had a good current mask assigned the wrong detector class. The observed
track supplied a correctly labeled mask on that frame.

On the 31 stale selections, the returned mask averaged 0.7132 Dice and the
raw warp of that same track averaged 0.7191. The top current query scored
0.9269 and the best observed-track mask scored 0.9378. The seven below-0.5
runtime misses with a good candidate were all at startup. The stale outputs
passed 0.5 while still losing more than five Dice points to the best available
mask in every case.

Using archived fallback triggers, an offline replay substituted the already
refined mask attached to the top current query on 38 frames. It reached
0.92637 Dice versus 0.92499 for the raw-mask fallback and 0.92685 for
ground-truth choice from all available candidates. This is a stronger
output-policy control to consider for independent validation. The current
cohort leaves about 0.05 Dice points above that control. It still contains
no overlapping video frames or reviewed empties. See the
[candidate summary](../../outputs/experiments/candidate-audit-seed42/candidate_summary.json)
and [selection-state audit](../../outputs/experiments/candidate-audit-seed42/selection_state_audit.json).

The refined fallback can now be evaluated directly. Repeat the candidate audit
command with `--base-fallback --stale-base-fallback --fallback-mask refined`
and a new output directory. Omitting `--fallback-mask refined` gives the raw
fallback control. Both use the top accepted current query and the same
startup/stale triggers. The refined arm returns the mask and track class
already computed for that query, after state updates. The diagnostic CSVs
record which fallback mask source was returned. Run both controls on independent
cluttered recordings and reviewed exits before choosing a learned association
architecture.

The live refined-fallback run reproduced the offline replay on all 315 paired
targets, with identical candidate scores before selection. It fired at seven
starts and 31 stale selections. The runtime metric was 0.92639 Dice, versus
0.92500 for raw fallback. On the candidate-audit scale, refined fallback
scored 0.92637 versus 0.92685 for ground-truth choice from all candidates.
Only one frame lost more than five Dice points to a better candidate after
refined fallback. The nine local combined exports audited at this point
contained no multi-target video frames or reviewed empty video frames under
the evaluator's definition. Keep refined fallback as the control and build
an independent association cohort before training a matcher. See the
[live audit](../../outputs/experiments/candidate-audit-refined-fallback-seed42/candidate_summary.json)
and [runtime summary](../../outputs/experiments/candidate-audit-refined-fallback-seed42/summary.json).

### Multi-track association benchmark

Run the candidate audit command on the reviewed cohort with
`--association-benchmark` and a new output directory. That flag also writes
the candidate audit, so `--candidate-audit` is optional. Use
`--all-frames --clip-length 0` to preserve each complete reviewed interval.
Keep the same checkpoint and mask Dice threshold across comparisons. To retain
the refined fallback control for the returned mask, include
`--base-fallback --stale-base-fallback --fallback-mask refined`.

`association_summary.json` reports visible-target recall, Dice with misses
scored as zero, identity switches, fragmentation, recovery delay and reviewed
empty frames with a surviving mask. The track metrics use nonempty confirmed
refined masks before fallback. The empty-frame section separately counts the
mask the single-output runtime returned. `association_targets.csv` records
matched runtime track and query IDs for each annotated target.

Keep the target ID on reviewed occluded frames. An unknown target state or a
clip boundary breaks the identity comparison. Recovery delay counts visible
misses before a successful rematch. Read the reappearance and successful
recovery counts beside the mean delay because unrecovered episodes do not
contribute to that mean. The synthetic scorer test covers a same-class swap,
one delayed recovery and an empty frame with a surviving stale track. A real
cluttered and reviewed-empty cohort is still needed for architecture selection.

### Association reference result, seed 42

Confirmed tracks matched 308 of 315 targets (97.8% recall), with mean target
Dice of 0.9065 including misses. All seven unmatched frames were clip starts,
where refined fallback still returned a mask. The benchmark counted ten
switches of the best matching runtime ID across three recordings. In eight,
the previous track was still active but had missed the current detection and
the replacement track had a current observation. In the other two, both
tracks had current observations. Each frame in the cohort contains one
annotated target, so these are ID churn on individual tools. There were no
annotated multi-tool frames, reviewed empty frames, or qualifying
reappearances. This reference helps target continuity around missed
associations. It does not measure identity swaps between physical tools or
false persistence after exit. See the [association summary](../../outputs/experiments/candidate-audit-association-seed42/association_summary.json)
and [per-target rows](../../outputs/experiments/candidate-audit-association-seed42/association_targets.csv).

### Cluttered scissors challenge diagnostic

The challenge video has no instance ground truth. A 24-frame CPU replay in
three short reset windows used dev-v5 seed 43 overlap25 and the seed 42 ungated
temporal checkpoint. The median pixel IoU of the two highest-scoring base
query masks was 0.597. A median 79.5% of base union pixels belonged to at least
two masks. Vivid fill colors those overlapping predictions magenta. The base
viewer draws multiple masks, while the default temporal viewer draws the
selected track's mask.

The individual base masks already span disconnected tools despite local
detector boxes. At frame 60, the highest-scoring query had a box around the
upper-left tool, while at least 65% of its mask pixels fell in the disjoint
left-tool and lower-right-stack regions. The returned temporal mask had more
pixels than its attached raw mask on all 24 sampled frames, with a median area
increase of 22%. The comparison shows leakage before temporal refinement and
does not support overall mask shrinkage at the tested threshold. Short
replay windows verify the local failure mode, while saved full-video overlays
show the original trajectories.

Prioritize a labeled cluttered-still or keyframe check for instance leakage.
Compare the strongest current query for the chosen tool with the same query
after refinement. Measure mask leakage onto other annotated tools separately
from target recall. If the boxes are local and masks still leak, test adding
query-specific local features or spatial constraints to the mask head before
training a learned matcher on these outputs. See the
[isolated masks](../../outputs/challenge/diagnostic-2026-12-11/isolated-candidates.jpg),
[replay data](../../outputs/challenge/diagnostic-2026-12-11/replay.json), and
[query boxes](../../outputs/challenge/diagnostic-2026-12-11/query-boxes.json).

For each run, add the hypothesis, status, exact command, code revision, dataset
fingerprint and split, seed, checkpoint paths, matched baselines, results by
cohort, and decision. Mark development findings separately from held-out
confirmation. Keep runs that fail to improve and record why a variant was
retained, revised, or dropped. Reference this roadmap from `AGENTS.md` and
update the roadmap as evidence changes.
