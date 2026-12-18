# FlowSIS model improvement roadmap

Updated December 13, 2026. Use this file to track findings, experiment priorities,
and implementation decisions. The two current priorities are separating adjacent
tool instances in the base model and learning when temporal history is reliable.
Keep [data collection](data-collection-priorities.md) and
[physical-tool and capture holdouts](tool-and-sample-evaluation.md) as companion
plans. The coverage figures below describe the audited exports.

## Public video benchmark

The first benchmark is YouTube-VIS 2021. The question is whether FlowSIS
improves masks and holds identities across nearby frames at a practical live
latency. Add OVIS later to test overlapping and partially occluded instances.

- **Implemented.** [YouTube-VIS preparation and training instructions](../../flowsis/benchmarks/README.md#youtube-vis-2021)
  produce one hashed, video-disjoint snapshot for YOLO26m-seg and D-FINE-seg-M
  with an optional native FlowSIS view. Both views preserve split membership and
  mask geometry and share one set of frame bytes through hard links to the
  extracted release. Keep the snapshot and extracted frames on the same
  filesystem. Synthetic coverage includes overlaps, empty frames, persistent
  track IDs, and a clip loaded by the FlowSIS temporal training dataset.
- **Verified on a fixture.** YOLO26n-seg and D-FINE-seg-N each completed one
  CPU epoch and wrote a selected checkpoint after shared validation. This
  verifies the training path. The full dataset and medium checkpoints remain
  untested.
- **Remaining for training.** Import the official archives and verify split
  counts, class coverage and sampling cadence. Run short pilots, then train
  the medium baselines and the FlowSIS detector, base and refiner. Record
  dataset ID, initial checkpoints, pretraining data, prompt-bank version,
  budget and seeds. Select checkpoints using validation and reserve test for
  the final protocol.
- **Remaining for video evaluation.** Export score, class, mask and persistent
  ID for each predicted track. Use the saved source video/category IDs and
  original frame order to assemble YouTube-VIS results. Add ByteTrack to both
  frame-based baselines and run MinVIS-R50 as the first online research baseline.
  Report official video AP, per-frame mask AP, identity switches during
  continuous visibility, and end-to-end latency and peak memory on shared
  hardware. Compare the FlowSIS refiner on and off with detections and
  associations fixed. For OVIS report full-split AP plus a diagnostic on
  overlapping instances that remain visible.

## Findings

### Matched external-baseline development comparison

The copied Wednesday YOLO26m-seg and D-FINE-seg-M bundles share dataset ID
`f5ff0cb24f2abcfcb92e8ef14bf3bac282214895d792618c17f8be1eec111056`:
2,953 train, 623 validation and 612 test images/frames. Current local
`combined-sections` has identical video-frame membership in each split, but
different still-image assignments. Dev-v5 temporal Dice and custom base AP50
cannot be compared directly with the bundles' mixed-source union Dice and COCO AP.

Run `bash experiments/train_matched_flowsis.sh` locally for a sequential fresh
detector, base and ungated temporal-refiner comparison. Preparation reconstructs
the copied snapshot's exact image hashes, RLE masks and split assignments, matches
video track IDs by class and exact bitmap, and restores the two missing stills
from the source image manifest. Training consumes that reconstructed view.
The runner trains a fresh medium D-FINE detector for 20 epochs, base head for 10,
then the ungated refiner for 8 × 75 batches with the base frozen. Refined-mask
fallback is enabled at evaluation. These are the existing FlowSIS recipe's
budgets, not a convergence or equal-compute claim.

The final `COMPARISON.md` reports shared-evaluator COCO AP/union Dice for the
three single-frame models, and paired class-aware selected-target video Dice for
those models plus temporal refined fallback. Video inputs, eligible frames,
confidence cutoff and missed-target scoring match; temporal history is an
additional input. This is validation development evidence within recordings,
with different pretraining/training recipes; test results remain unused. The
copied D-FINE checkpoint was packaged during training (best epoch 23, history
through epoch 73), so it is a checkpoint comparison rather than proof of its
final converged performance.

Baseline inference uses a standalone environment at
`outputs/benchmarks/matched-baseline-env`, with versions in
`experiments/matched-baseline-requirements.txt`. D-FINE-seg 0.8.2 requires
PyTorch >=2.13; the recorded working pair is torch 2.15.0 / torchvision 0.29.2.
The FlowSIS training environment uses torch 2.12.1 and remains separate.
Do not inherit its packages or constrain baseline inference to its torch version.

### Dataset size, reference quality, and stability of results

The frozen matched benchmark has 4,188 labeled views across 11 classes. This
includes 982 stills from 129 capture samples and 3,206 frames from eight
recordings. Video coverage is limited to forceps, scissors, and mallet. All
seven evaluation recordings also contribute training frames. No split contains
empty frames. Validation lacks bone punch, rongeur, and tube positives, and
test lacks needle holder and retractor positives. All 4,306 instance records
passed checks for mask size, positive and consistent encoded area, nonempty
in-bounds boxes, and valid category IDs. Those checks establish annotation
integrity. Boundary accuracy and visibility conventions need separate review.
See the
[frozen benchmark manifest](../../outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/snapshot/manifest.json).

On December 12, the active source manifests contained 1,170 reviewed,
base-valid still images, of which 141 lacked a Sample ID. The accepted video
labels cover 4,611 frames from nine recordings across four classes, including
654 newly available needle-holder frames relative to the frozen benchmark.
All accepted video frames are labeled clear. The most recent acceptance action
was batch acceptance for 1,110 frames in two recordings. Independently review
the final evaluation set using a written mask convention and double-label a
small stratified subset to quantify agreement. Include thin tool tips,
reflections, hand boundaries, and the ends of propagation intervals.

The refined-fallback run improved on all seven dev-v5 validation recordings
at the tested checkpoint. Mean paired gain was 1.71 Dice points with equal
weight per recording, with gains from 0.55 to 3.16 points by recording. These
results still come from sections of known recordings. Use independent
single-target sessions within the same acquisition layout for the final
assessment. To check whether the model ranking survives data growth, compare
base, history-enabled, and current-frame-only models at two nested training
sizes selected by whole recording or capture group. Hold validation fixed, use
matched training and checkpoint-selection rules, and report paired gains by
recording and variability across seeds. Reserve the untouched test for the
final evaluation. See the
[paired per-frame results](../../outputs/experiments/candidate-audit-refined-fallback-seed42/frames.csv).

### Matched comparison results, December 12

Run `outputs/overnight/matched-flowsis-20261212-143833-cIyd5u` completed all
20 detector, 10 base-head and 8 temporal epochs. Base selection chose epoch 9;
the temporal model's lowest validation loss was at the last epoch. Training
finished in about 4 hours 17 minutes. Evaluation initially stopped on a
low-confidence FlowSIS query with an inverted box extent. The benchmark adapter
now exports invalid extents as zero area while retaining masks, scores, labels
and prediction counts. The failing partial outputs were archived and all three
models were rescored. No retraining or mask postprocessing was applied.

| Model | COCO mask AP, 623 images | Union Dice, 623 images | Selected-target Dice, 472 video frames |
| --- | ---: | ---: | ---: |
| YOLO26m-seg | 56.01% | 77.96% | 85.76% |
| D-FINE-seg-M | 42.50% | 88.56% | 86.80% |
| FlowSIS base | 69.67% | 92.76% | 93.32% |
| FlowSIS ungated temporal + refined fallback | Not evaluated | Not evaluated | 94.92% |

The paired video comparison uses identical 640-pixel inputs and scored frame
IDs, a fixed 0.5 confidence cutoff, class-aware top-score selection and zero
Dice for missing/wrong-class selections. Refinement gained 1.605 Dice points
over its own base and improved all seven recordings and 468 of 472 frames.
The worst decline was 0.173 Dice points. Fallback fired only on nine interval
starts; no stale-selection fallback was exercised. This cohort does not test
the difficult stale/absent/multi-target cases needed to assess reliability gates.

The base remains weaker on stills: custom matched Dice was 83.36% for 151
stills versus 94.75% for 472 video frames. Shared COCO class AP was lowest for
needleholder (25.9%) and osteotome (37.4%); bonepunch, rongeur and tube have no
validation positives. Do not confuse custom matched Dice with either Dice
column above, or custom pooled AP50 with shared COCO AP.

These are positive preliminary results for the supplied checkpoints, using
exactly matched splits and common scoring. Different pretraining and training
recipes, one seed and within-recording validation remain limits; D-FINE was
packaged before its training run finished. Most of the advantage is in the
base; this comparison does not isolate temporal history from added refinement
capacity. Keep this frozen run as the control for unfreezing and gate ablations.
See the [complete comparison](../../outputs/overnight/matched-flowsis-20261212-143833-cIyd5u/COMPARISON.md)
and [evaluation recovery record](../../outputs/overnight/matched-flowsis-20261212-143833-cIyd5u/comparison/evaluation-recovery.json).

### Freezing is a control, not an established optimal training policy

Older FP32 D-FINE-L experiments on `data/segmentation-dataset` used the same
initial detector, seed 42, 10 epochs and 266 validation images. Best
guardrail-qualified matched Dice was 0.91953 for `head:10`, 0.92680 for
`all:10`, and 0.93258 for `head:5,neck:3,all:2`. See the training logs under
`outputs/experiments/base-fp32/`. These results favor unfreezing in that older
setting, rather than establishing frozen-detector training as best.

The later 115-image tool-class validation cohort behaved differently. With
detector/backbone LRs 1e-5/1e-6, every unfrozen epoch failed detector guardrails.
Gentle unfreezing at 1e-6/1e-7 achieved 0.68892 matched Dice versus 0.68818 for
the frozen 10-epoch control, but used 15 epochs and was volatile. See
`outputs/base/dfine-tool-class-epoch18-{v1,head10-v1,head10neck3all2-v1}/`.
These are different datasets/models from the current matched benchmark; the
current medium model's best freezing schedule remains untested.

The scalar-gate comparison kept the complete base frozen in both arms. It
does not establish whether gating helps with joint mask-head/refiner training,
or with refined-mask fallback. The existing `--finetune-mask-head` option
unfreezes only the mask head and requires replay data. `_base_sequence` still
executes the detector under `no_grad`; full detector adaptation during temporal
training needs additional implementation.

Test whether adapting the base mask features and logits jointly with the
refiner makes a learned gate more useful. The
[staged gate experiment](#retest-the-learned-gate-with-base-adaptation)
starts with the mask head and extends to detector unfreezing as a separate
temporal training ablation.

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

### Paper scope and criteria for an instance-separation claim

Frame the primary experiment around causal mask refinement for an automatically
detected target in sterile-processing video. The current within-recording
development result is 0.9264 selected-target Dice with the ungated refiner and
refined fallback, versus 0.9096 for its stateless base. Establish whether the
gain survives on independent recordings against YOLO26m-seg and D-FINE-seg-M on
the same frames. Include the FlowSIS base, a current-frame-only refiner with the
same training budget, and the same selection policy wherever applicable. Report
per-recording Dice, recovery, and latency. Mask propagation, gated recurrent
flow, and surgical-instrument video segmentation have precedent. The paper's
contribution depends on what the specific design adds under these controls.
See [MaskProp](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bertasius_Classifying_Segmenting_and_Tracking_Object_Instances_in_Video_with_Mask_CVPR_2020_paper.pdf),
[gated recurrent flow propagation](https://mlanthology.org/cvpr/2018/nilsson2018cvpr-semantic/),
and [surgical-instrument spatiotemporal consistency modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC12565326/).

Keep multi-tool video separation as future work. The frozen external-baseline
validation snapshot has seven two-tool stills from one capture and zero
multi-tool video frames. The challenge clip can illustrate leakage
qualitatively. For a pilot, extract keyframes spanning separated, touching,
and occluding tools, including same-class pairs. Annotate every visible tool
individually using the still-image workflow and keep derived frames grouped by
source recording. Visible tool masks suffice for this pilot. Pixels occupied
by hands are outside the visible tool masks, so no hand annotations or
synthetic videos are required. Add separately captured sessions for a credible
held-out comparison. Report class-aware mask AP, one-to-one matched Dice with
misses, and spill onto neighboring tools alongside target recall. Full-video
identity and recovery claims require reviewed multi-track intervals.

#### December 18 paper direction and first architectural experiments

Prioritize efficient instance-mask separation for visually similar objects in
cluttered scenes, with sterile processing as the motivating application.
The v3 audit found merged masks despite separately localized detector boxes,
and the completed capacity experiments failed to improve separation over
continued training. Native-grid temporal gains over base were small and the
recurrence-specific gains varied across seeds. These findings motivate a
specific mask-generation contribution and a secondary temporal evaluation.

The research hypothesis is that supplying a mask decoder with the spatial
relationship and evidence of competing instances improves pixel ownership
while retaining fine visible details and the efficiency of a shared image
encoder. Prior controls should include the inter-instance repulsion supervision
from [MDQE](https://arxiv.org/abs/2303.14395), instance-relative coordinates
from [CondInst](https://www.ecva.net/papers/eccv_2020/papers/123460273.pdf), and
the existing query-local and stronger box-prior approaches. Related work also
includes [instance-unique queries](https://arxiv.org/abs/2210.00911) and the
August 2026 [topology-aware surgical-instrument query selection preprint](https://arxiv.org/abs/2608.11607),
which learns a structured subset of fixed candidate masks. The candidate
FlowSIS contribution should learn to correct the masks themselves using the
target query's spatial coordinates and the evidence of other queries.
Evaluate a lightweight residual with an own-query-only control, alongside
repulsion supervision alone and their combination. Establish the distinct
effect of the proposed mechanism before claiming methodological novelty.

- [ ] Start with the v3 frozen detector and foundation. Use the saved
  four-epoch continued heads as historical controls, and train the repulsion,
  query-relative and competitor-aware variants at the same update budget. Measure
  class-independent one-to-one mask quality, merged scenes, neighbor spill,
  target recall and class-aware mask AP, with single-tool and latency controls.
  Replicate the capacity-matched relative and competitor variants with seed 43
  before testing the two decoder-and-repulsion combinations with seed 42.
  - Implemented the independent controls and competitor-aware candidate in the base trainer.
    `--neighbor-repulsion-weight 0.25` adds negative BCE, normalized by the
    visible pixels belonging exclusively to other annotated tools in the
    image, to the existing per-object/per-image loss. It applies to real
    scenes and overlap augmentation, with zero contribution from single-tool
    images. This is a lightweight adaptation of inter-instance repulsion.
    `--head-expansion relative` adds a zero-initialized mask-logit residual
    with an eight-channel shared appearance projection and query-conditioned
    coefficients for signed and squared box-relative x/y coordinates.
    A fifth spatial basis uses its own initial foreground probability,
    weighted by smooth box proximity and detector confidence. The
    residual operates at half mask-grid resolution and is upsampled into the
    original logits, including pixels outside the box.
    `--head-expansion competitor` uses the same architecture and
    parameter count, replacing the fifth basis with own support minus the
    strongest other query's support at each pixel. The strongest other
    query excludes the target itself, and invalid boxes contribute zero.
    Support is computed from the unrefined logits without gradient feedback.
    Both heads learn how to use this spatial evidence through the
    query-conditioned appearance projection and start with the same
    foundation predictions. The previous four-basis relative checkpoints
    remain loadable.
  - The original augmentation pipeline seeded the sampler but did not pass
    its generator to several random transforms. For the new arms,
    `--seeded-augmentations` seeds a separate augmentation stream per
    dataloader worker, pairing the augmented inputs across runs while
    retaining fresh draws across epochs. Train a fresh seed-42 continuation
    with this option for the paired control; the previous continuation
    checkpoints remain independent historical references from the same
    augmentation distribution. At seed 43, the two new spatial heads are
    paired with each other and the previous continuation is historical.
  - Run the matched experiment from the repository root:

    ```bash
    root=outputs/experiments/combined-unseen-tool-v3
    bash experiments/run_instance_separation_suite.sh \
      ../flowsis-data/exports/combined-unseen-tool-v3 \
      "$root"
    ```

    The runner validates the saved continuation arguments, four epochs and
    frozen detector, evaluates the original and continued checkpoints, then
    trains and evaluates each new variant. The comparison reports accepted
    mask AP50, matched Dice, multi-tool class-independent Dice (optimal
    one-to-one assignment at full target resolution with misses scored zero),
    merged scenes (any accepted mask covers at least 50% of two targets),
    neighboring-tool spill, visible-pixel recall and timings. The separation
    metrics are also available per multi-tool capture. Each seed gets its own
    incremental comparison JSON. Eight new four-epoch runs are planned:
    fresh continuation, repulsion, relative and competitor at seed 42;
    relative and competitor at seed 43; then relative+repulsion and
    competitor+repulsion at seed 42. The earlier
    capacity runs took 81–87 minutes apiece; budget approximately 12–14 hours
    and 6–7 GiB for checkpoints. Full GPU experiments are pending.
- [ ] Increase real multi-tool capture diversity, including repeated instances
  of one class, similar classes, separated/touching/occluding tools and multiple
  simultaneous tools. The 40 v3 multi-tool validation stills represent only
  four independent captures. Freeze independent evaluation groups and retain
  the unseen-tool test for the final selected recipe.
- [ ] Prepare an RGB-only [T-LESS](https://cmp.felk.cvut.cz/t-less/) benchmark
  using the existing [BOP 2D segmentation protocol](https://bop.felk.cvut.cz/challenges/bop-challenge-2022/).
  Train the baseline and proposed head separately on the same permitted
  training inputs and class vocabulary. Report standard mask AP and a
  predefined clutter/occlusion analysis, using the same evaluation and compute
  budget. This tests the spatial architecture on visually similar industrial
  objects beyond surgical instruments. For a full video contribution, add
  multi-instance track output and official OVIS evaluation; YouTube-VIS is
  useful as a complementary general-purpose benchmark.
- [ ] Before claiming real-time operation, measure batch-one end-to-end speed,
  including detection, mask generation, optional flow, and association at the
  intended input resolution and different instance counts. Use matched
  external baselines, repeated seeds and capture-level uncertainty.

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

### P1 Measure what temporal history adds

- [x] Start from the matched base and compare stateless base, tracking with
  identity refinement, a trained current-frame-only mask refiner, and the
  ungated recurrent refiner. Match the learned refiners' training budget and
  correction capacity as closely as practical. The current-frame-only
  refiner receives only current-frame features and base logits, with no
  propagated mask, previous-frame features or hidden state. Share detector
  outputs, selection rules and refined fallback across tracked arms. Score
  masks on common observed queries with associations held fixed as a diagnostic
  alongside end-to-end scores with live associations.
- [ ] Confirm the result on independent recordings. Measure Dice by recording,
  recovery after gaps and reappearance, drift over full intervals of hundreds
  of frames, and latency.

Run from the repository root in the FlowSIS environment.

```bash
matched=outputs/overnight/matched-flowsis-20261212-143833-cIyd5u
bash experiments/run_current_frame_refiner.sh \
  outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/training-data \
  "$matched/training/base/overlap25/best" \
  outputs/experiments/current-frame-refiner-seed42
```

The runner trains both refiners from the same initialization with the base
frozen, eight epochs of 75 training batches, 40 validation batches per epoch,
and the matched run's clip and corruption recipe. The current-frame arm
uses current RGB, base features, logits, and observation scores. Its history
inputs are zero, and it skips the training flow estimator. At inference all
tracked arms use the same flow-assisted tracker and refined-mask fallback.

Read `comparison.json` for the four runtime Dice scores, paired changes by
recording and interval position, recovery after consecutive missing or
wrong-class selections on scored frames, and synchronized median inference
latency. The oracle comparison scores the same ground-truth-matched current
queries after the interval start. An empty recovery section means there
were no qualifying recoveries. Set `EVAL_DATASET` to score a compatible
independent validation export. The matched clean-video cohort is a
development comparison.

Budget about 30 minutes on the RTX 5070, with 25–35 minutes as a planning
range. The saved matched run took about 13 minutes for recurrent training
and two minutes for a runtime-only pass. The current-frame arm skips
training flow, and the runner adds three runtime passes and two oracle
passes. The estimate assumes cached RAFT weights and a similar data-loading
rate.

#### Seed 42 matched-validation result, December 13

The run completed in 32 minutes 31 seconds with the command above and the
matched snapshot `f5ff0cb24f2a`. Both refiners completed 600 training batches
and selected epoch 8 by clean validation loss. The paired report verified
the same target frames and runtime selections across arms, with nine
interval-start fallbacks in each tracked arm.

| Arm | Runtime Dice, 472 frames | Observed-query Dice, 463 targets | Tracked inference median |
| --- | ---: | ---: | ---: |
| Stateless base | 93.32% | 93.34% | — |
| Tracking with identity refinement | 93.32% | — | 110.58 ms |
| Current-frame refiner | 94.49% | 94.49% | 112.64 ms |
| Recurrent refiner | 94.65% | 94.66% | 112.65 ms |

Current-frame correction delivered 1.17 of the recurrent arm's 1.33 runtime
Dice points above base (88%). Recurrence added 0.16 points by frame and
0.07 points with recordings weighted equally. It improved Dice over the
current-frame head in five of seven recordings, with recording deltas from
−0.78 to +0.70 points. It also scored below the base on two runtime frames,
compared with 41 for current-frame refinement. The fixed-query diagnostic
showed a similar 0.17-point advantage. Both tracked heads still ran RAFT for
association, and their measured runtime latencies were similar.

There were no stale selections, reviewed empty frames, or qualifying recovery
events. The longest interval in this split had 151 scored frames. This is
one seed on recordings seen during training. Carry both learned heads into
independent validation. Use real gaps and occlusions to measure where history
helps and where a reliability gate could improve it.

See the [paired comparison](../../outputs/experiments/current-frame-refiner-seed42/comparison.json),
[current-frame training log](../../outputs/experiments/current-frame-refiner-seed42/train-current.log),
and [recurrent training log](../../outputs/experiments/current-frame-refiner-seed42/train-recurrent.log).

### P1 Test base-head capacity against the current-frame refiner

Test whether a stronger single-frame base head recovers the gain from the
saved current-frame refiner. Continue training the existing head as the
compute and supervision control. Compare it with a residual stage that
corrects each query's initial logits using current pixel features, and with
a wider query mask MLP whose added parameter count is matched to the residual
stage. Both expansions start from the original mask function. The three
arms share frozen detector weights, training examples, augmentation, mask
loss, and the whole-validation matched Dice checkpoint rule. Fine-tuning
uses predicted text conditioning at a learning rate of 5e-5. For the matched
base, the residual stage adds 17,025 parameters and the wider head adds
16,929.

```bash
matched=outputs/overnight/matched-flowsis-20261212-143833-cIyd5u
bash experiments/run_base_head_capacity.sh \
  outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/training-data \
  "$matched/training/base/overlap25/best" \
  outputs/experiments/current-frame-refiner-seed42/current/temporal-best.pt \
  outputs/experiments/base-head-capacity-seed42
```

The saved base and saved current-frame refiner are reference checkpoints.
The evaluator applies the current-frame refiner to the same accepted queries
without the tracker. All five arms report stateless matched Dice with misses,
class-aware mask AP50 from detections at or above the 0.5 cutoff, visible-pixel
recall, neighbor spill, by-capture changes, and batch-one inference latency.
The latency excludes ground-truth scoring and mask upsampling for metrics.
Use `comparison.json` to compare with the continued head and each per-arm JSON
to inspect cohorts. These image metrics and latency use a common stateless
protocol, distinct from the earlier tracked-video evaluation.

The default matched validation is for development. Use `EVAL_DATASET` for a
compatible validation export from captures excluded from detector, base, and
current-frame refiner training. If an expanded head recovers the current-frame
gain and retains single-tool and cluttered-scene quality, use that stronger
head in the next paired temporal experiment.

Budget about 90–110 minutes on the RTX 5070 for four epochs per training arm
and five evaluation passes on the matched dataset. Earlier frozen-head
training used the same 1,477 batches per epoch and took about 6.7 minutes per
epoch for the original head and 7.3 minutes for the query-local variant.

### Overnight queue for head capacity and temporal history

```bash
bash experiments/run_overnight_head_and_history.sh \
  outputs/experiments/head-and-history-overnight
```

The queue runs one job at a time. It first compares the saved current-frame
and recurrent checkpoints under 2-, 5-, and 10-frame detection drops. The
three arms of the gap-length sweep use windows eligible for the longest
gap, with the same target, start, and flow. Read `detection-gaps-seed42/comparison.json`
for Dice during each gap, the first recovery frame, and the first five
recovery frames. Detailed reports include clean comparisons, recurrent-state
resets, and paired results by recording. The probe keeps target associations
fixed and drops detections on visible tools. Real occlusion, tracker failures,
and false persistence after exit require separate runtime evidence.

The queue then trains the capacity comparison at seeds 42 and 43 and repeats
the current-frame versus recurrent comparison at seed 43. The capacity seeds
share the same saved base initialization. Set `CAPACITY_SEED42_RUN` to a
completed four-epoch seed-42 capacity directory to reuse it. `RESULTS.txt`
lists the reports after the queue completes. With both capacity seeds, plan
for about 3½–4½ hours on the RTX 5070 with cached RAFT weights. Reusing
seed 42 saves about 90–110 minutes.

Use the capacity runs to check whether either expansion beats continued
training across seeds. If that holds on independent captures, repeat the
history comparison from the stronger base. Use the drop probe to determine
whether to investigate propagation during missed observations or recurrent
state after recovery. Reserve the adapted-gate comparison for a cohort with
real failure events and reviewed absence.

#### Overnight results, December 13

The [overnight queue](../../outputs/experiments/head-and-history-overnight/RESULTS.txt)
completed in about 3 hours 47 minutes. Both capacity seeds completed four
epochs per arm with byte-identical detector weights. Evaluation used 630
targets in 623 images, including 472 video targets across seven recordings.
The remaining targets span 22 still-image capture groups. All seven
multi-tool stills came from one capture.

| Capacity arm | Seed 42 matched Dice | Seed 43 matched Dice |
| --- | ---: | ---: |
| Saved base | 91.73% | 91.73% |
| Continued head | 91.65% | 91.89% |
| Integrated residual head | 91.29% | 91.39% |
| Wider head | 91.41% | 91.62% |
| Saved base with current-frame refiner | 90.85% | 90.85% |

Both expansions trailed continued training in pooled matched Dice and
mask AP50 at both seeds. The capture-weighted Dice changes varied around
zero. The residual head reduced multi-tool neighbor spill versus continued
training in both seeds (7.15% to 6.19% and 8.05% to 6.26%), while both
seeds lost video Dice and single-tool visible-pixel recall. Keep the saved
base as the reference for recurrence. Disentangle evaluation protocols
before trying another expansion. The saved current-frame refiner gained
Dice in the tracked video protocol and lost Dice in the stateless
capacity protocol, including on its video subset (94.74% to 93.81%).
The protocols differ in RGB and mask resizing and in query selection and
matching. Do the next head/refiner comparison on common pixel tensors,
target masks, queries, and thresholds.

A CPU diagnostic scored 21 video frames, three per recording, with the same
top-score query rule while crossing Lanczos and bilinear RGB resizing with
PIL nearest and PyTorch nearest target-mask resizing. The current-frame
gain was −0.44 points with Lanczos RGB and PIL masks, +1.37 with Lanczos RGB
and PyTorch masks, −0.73 with bilinear RGB and PIL masks, and +1.00 with
bilinear RGB and PyTorch masks. Changing only the target resize reversed
the sign with either RGB input. Verify image and mask coordinate alignment
against the original annotations before standardizing the evaluator.

On the same 472 runtime video frames, seed 43 reproduced the small
positive history gain. Current-frame and recurrent Dice were 94.56% and
94.93%. The recurrent gain was 0.37 points by frame and 0.32 points with
recordings weighted equally, with improvements on all seven recordings.
Seed 42 gave 0.16 and 0.07 points respectively. The scores are from the same
development recordings across the two seeds.

| Missing observations | Current-frame Dice during gap | Recurrent Dice during gap |
| --- | ---: | ---: |
| 2 frames | 86.18% | 85.56% |
| 5 frames | 86.23% | 83.17% |
| 10 frames | 86.16% | 82.13% |

The gap probe reused 17 starts across seven recordings. Recurrence led by
1.74 Dice points on the first dropped frame and trailed from the second
frame onward on average. On the ten-frame drops its mean Dice fell below the
current-frame result in every recording. In the five frames after detections
returned, recurrent Dice was within 0.02 points of its clean run at all
three lengths. Resetting state gave negligible recovery gains. The diagnostic
kept the tool visible and its association fixed. It points to mask quality
during consecutive misses as the next reliability question. Use independent
recordings with real misses and exits before selecting a history gate.

See the [capacity seed 42](../../outputs/experiments/head-and-history-overnight/base-head-capacity-seed42/comparison.json),
[capacity seed 43](../../outputs/experiments/head-and-history-overnight/base-head-capacity-seed43/comparison.json),
[history seed 43](../../outputs/experiments/head-and-history-overnight/current-frame-refiner-seed43/comparison.json),
and [detection-gap](../../outputs/experiments/head-and-history-overnight/detection-gaps-seed42/comparison.json)
reports.

#### Re-score the saved checkpoints on the original mask grid

```bash
python -m experiments.evaluate_aligned_refiners \
  --output-dir outputs/experiments/aligned-refiners-seed43
```

The evaluator uses the original base, continued head, current-frame refiner,
and recurrent refiner from seed 43 by default. Use `--seed 42` with a new
output directory for the other saved pair. A single frozen detector, tracker,
and fallback policy supply the same selection to all arms. The detector
receives one RGB tensor per frame, and both learned refiners use the same
frame and flow. All four arms project mask logits directly to the original
center-cropped annotation grid. Size checks confirm that source masks and
ignore regions match the decoded frame before applying the common crop.
The existing training and historical evaluation resize paths are separate.

`comparison.json` reports overall Dice, results by recording, and visible
target Dice split into observed, detector-miss, and selection-miss frames.
A detector miss means no accepted correct-class query overlaps the target
box at IoU 0.5 with the evaluation threshold and candidate limit. The
report records gaps after a valid observation, the next five recovery
frames, and selected foreground on annotated occlusions and reviewed
empty intervals. Reviewed empties directly following annotated presence
are reported as exit proxies. Dice covers one visible target with a valid
mask, and `frames.csv` records the shared selected query and track.

For independent recordings, pass `--dataset-path` for the reviewed export,
`--training-dataset` for the actual training manifest, and
`--require-independent` to reject overlapping recording, capture, sample,
video-path, or image identifiers available in both exports. The existing
combined validation and test exports audited on December 13 had no video
recordings outside the matched training recording and capture IDs. Collect
and review independent single-target intervals that include real misses,
occlusions, reappearance, and empty time after exit before evaluating the
reliability-gate hypothesis.

##### Native-grid result, seed 43

The [aligned comparison](../../outputs/experiments/aligned-refiners-seed43/comparison.json)
scored all 472 paired validation frames from seven recordings, with split
fingerprint `af838c3f009a1c27`. The frame keys, selected query IDs, and
selected track IDs match the earlier tracked seed-43 evaluation on every
frame.

| Arm | Native-grid Dice | Change from saved base |
| --- | ---: | ---: |
| Saved base | 94.75% | — |
| Continued head | 94.65% | −0.10 points |
| Current-frame refiner | 94.16% | −0.59 points |
| Recurrent refiner | 94.55% | −0.20 points |

The native-grid result reverses the earlier refiners' improvement over the
base on this clean cohort. Recurrence still beats current-frame refinement
by 0.39 Dice points, or 0.32 points with recordings weighted equally. The
recurrent arm beats the current-frame arm in all seven recordings and 413 of
472 frames. The continued head trails the base when weighting frames and
leads by 0.15 points when weighting recordings equally. Keep the saved base
as the reference checkpoint.

The recurrent mask beat the saved base on 177 of 472 frames. A ground-truth
oracle choosing between those two saved masks on each frame would reach 95.08%
Dice, 0.33 points above the base. This estimates the headroom of an output-only
selector over those two candidates on this cohort. See the
[paired frame scores](../../outputs/experiments/aligned-refiners-seed43/frames.csv).

Every scored target had a localized current observation. These recordings
were seen in training, and there were no real gaps, annotated occlusions,
recovery events, or reviewed empty frames. Re-score the saved arms on
independent recordings with reviewed failures and native annotation masks
while developing the supervision ablation below. Defer head expansion and
another learned fallback sweep until the independent comparison identifies a
failure mode and the candidate audit measures its headroom.

### P1 Align temporal supervision and preserve strong base masks

- [ ] Retrain the existing recurrent architecture with native-grid supervision.
  Project mask logits directly to the original cropped annotation grid using
  the evaluator's projection, and apply the native ignore mask to the loss.
  Compare with the current training path, which resizes reference masks to the
  input size and then to the logit size. Match the frozen base, initialization,
  sampled clips, corruption draws, and optimizer updates. Check alignment on
  thin and diagonal masks and at crop edges. Evaluate both checkpoints on the
  native grid and report Dice, boundary F1, and recall on annotated thin tips.
- [ ] With aligned supervision, train a bounded spatial residual initialized
  to reproduce the frozen base logits exactly on observed frames. Penalize
  corrections where the base is already confidently correct against the
  training label. Compare the recurrent arm with and without this retention
  term and train a current-frame-only arm with the same residual and loss.
  Report the numbers of improved and regressed masks and the sizes of their
  changes on the same observed queries. Keep the runtime fallback fixed.
- [ ] Compare the selected recipes against both the frozen base and the
  matched current-frame-only model on held-out recordings. Run fixed-query
  diagnostics and end-to-end runtime scoring. Report recording-weighted paired
  Dice with uncertainty by recording, alongside results for clean observations,
  real gaps, reappearance, same-class overlap, and reviewed exits. Report
  foreground on reviewed empties and inference latency. Repeat the promising
  pair with a second seed before freezing the recipe for the final test.

### P1 Train and evaluate through sustained detection gaps

- [ ] Compare the existing two-frame drop sampler with explicit 2-, 5-, and
  10-frame contiguous drops after a valid observation. Use the same clip
  geometry in both arms, with enough context for the full drop and recovery.
  Match the update budget and missed-observation rate as closely as practical
  and log realized gaps by length. Use the existing paired gap probe to measure
  per-offset Dice, Dice on the first five frames after recovery, and the clean
  control. Validate on real misses, occlusions, reappearance, and reviewed
  exits before choosing a recipe.
- [ ] If mask quality still degrades during gaps, add one cached tool embedding
  from the last reliable observation alongside the rolling state. Use the
  embedding to read current spatial features and predict the visible mask.
  Train visibility through occlusion and exit, and compare with the rolling
  model under the same sampler and update budget. Score recovery delay, mask
  spill and identity switches near similar tools, false persistence after
  exit, and drift over full intervals. Measure latency and memory before adding
  more anchors. See [Cutie's object-level memory](https://openaccess.thecvf.com/content/CVPR2024/papers/Cheng_Putting_the_Object_Back_into_Video_Object_Segmentation_CVPR_2024_paper.pdf).

### Development retraining budget after a dataset rebuild

Freeze validation by recording and capture session, and reserve the final test
split before training. Verify that reused checkpoints never saw the selected
held-out groups. If the extra data is all held-out evaluation footage, score
the saved models first. Keep the external YOLO26m-seg and D-FINE-seg-M runs as
historical references during FlowSIS development. Retrain and score both for
the paper on the final frozen dataset with the shared evaluator. FlowSIS's
internal D-FINE detector is a separate checkpoint decision.

| What the rebuild changes | First development run on the RTX 5070 |
| --- | --- |
| Adds temporal training clips and the current base still localizes the tools | Freeze the saved detector and base. Budget 30–45 minutes for one paired current-frame/recurrent run and native-grid validation. |
| Adds mask examples for clutter or overlap and the detector still localizes the tools | Reuse the detector and train one base head for 10 epochs, then rerun the paired refiners. Budget about 2–2½ hours for a modestly larger export. |
| Adds classes or exposes weak detector recall or class assignment | Refresh the internal detector for 20 epochs, the base head for 10, and the paired refiners. Budget about 4½–5½ hours for a modestly larger export. |

Start temporal screening at 8 × 75 training batches per arm, with 40
validation batches per epoch and full native-grid validation. Use that budget
for the aligned-supervision control and matched variants. Repeat the promising
pair at a second seed before expanding the sweep. If both arms are still
improving at the last checkpoint, or the rebuilt export has substantially more
training recordings, compare both at 1,200 updates. Log sampled clips by
recording and realized failure events. Fixed-step temporal training does not
automatically give each new recording sufficient exposure. Detector and base
epochs typically take longer as their training views and batches increase.

The previous 600-update pair took 32 minutes 31 seconds including evaluation.
On the matched snapshot with 2,953 training views, detector training took
2 hours 34 minutes and base-head training took 1 hour 22 minutes before their
evaluation passes. These estimates assume comparable image and clip sizes,
cached weights, and one job at a time. Profile the first epoch for native-grid
loss and longer-gap clips since their training cost has yet to be measured.
The timing ranges exclude dataset rebuilding and external benchmark runs.
See the [paired run](#seed-42-matched-validation-result-december-13) and
[matched training timings](../../outputs/overnight/matched-flowsis-20261212-143833-cIyd5u/training/REPORT.md#stage-outcomes).

### P2 Architecture follow-ups on independent captures

#### Retest the learned gate with base adaptation

Use the history ablation to interpret the clean-video baseline. Prioritize the
gate comparison once independent recordings cover stale detections, occlusions,
and exits. The matched clean-video run exercised fallback only at startup.

- [ ] Run a 2 × 2 comparison from the same matched base checkpoint. Cross the
  frozen versus fine-tuned mask head with the ungated versus learned scalar
  gate. Use `--finetune-mask-head` with still-image replay in the adapted arms
  and freeze the detector in all four. Initialize shared refiner weights
  identically within each seed. Match clip order, flow, corruption draws,
  temporal updates, checkpoint selection and refined fallback across arms.
  Use the same replay and learning rates in both adapted arms. Use runtime-style
  detector scores in all arms and check that score, observation and age
  inputs agree between training and inference on staged clips.
- [ ] Estimate the gate gain within each freezing policy and the change in
  that gain with adaptation. Compare with a fixed propagation multiplier
  chosen on development data and bypass the gate at inference on the trained
  checkpoint. Score each exported base head by itself to measure still-mask
  retention and how much improvement it contributes before refinement.
  Evaluate independent recordings with real detection gaps, occlusions,
  same-class confusion, exits and reviewed empty frames. Report paired
  per-recording Dice, recovery delay, false persistence and realized
  corruption counts. Repeat across seeds and select on development validation.
- [ ] Next test gradual unfreezing during temporal training. Warm up the
  refiner with the base frozen, then unfreeze the mask head at a lower learning
  rate. If detector adaptation merits its cost, release the detector neck
  next and test the backbone last. Pair learned-gate and ungated runs at each
  tested schedule. Compare a staged schedule with a from-start schedule for
  the same trainable modules under the same total temporal budget. Detector
  stages require lifting the unconditional `no_grad` in `_base_sequence`
  for those stages, adding the trainable parameters to the optimizer and
  retaining detection supervision on replay. Monitor box AP and target recall
  as well as mask quality. Keep any detector unfreezing during standalone
  base training as a separate ablation.

#### Re-evaluate query-local masks on clutter

- [ ] Re-score the saved baseline, stronger-prior, and query-local arms once
  labeled capture-held-out keyframes are available. The first run showed lower
  spill on three intersecting-box stills and higher spill on separated tools
  from the same capture. Include same-class pairs, both box-overlap strata,
  and single-tool controls. Compare spill, visible-pixel recall, matched Dice,
  mask AP50, and boundary quality by capture. The saved arms can be evaluated
  as soon as labels are ready, alongside the temporal work.
- [ ] Keep the existing head as the default. If the overlap benefit repeats
  and spill persists around correctly localized queries, test the neighbor-pixel
  loss with detector weights and augmentation fixed. Exclude ignored and
  ambiguous pixels. If the overlap gain holds and single-tool recall is
  preserved, repeat across seeds and profile latency before promoting the head.
  Compare changes to overlap augmentation in a separate ablation at matched
  updates and source sampling.

#### Later temporal architecture tests

Use the candidate audit on independently captured cluttered recordings to
choose between learned association, better gap masks and a reliability-conditioned
state update. Test a write gate if wrong associations or longer gaps contaminate
subsequent predictions. Test a bounded causal attention window if older clean
states improve recovery over the most recent state. Compare against the
last-state refiner at matched training budgets and measure latency, memory and
drift over full recordings.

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

Carry the ungated refiner with fallback forward as a control for independent
validation and the gate experiment with base adaptation. Measure true
disappearance, temporary detection gaps and wrong same-class associations.
The candidate audit below estimates how much a learned selector could gain
from the current and propagated masks. Revisit a longer history if older clean
states improve recovery.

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

### Stronger box-prior pilot

The mask head already adds a soft box prior to each query's logits. This
same-checkpoint experiment multiplies the saved prior strength by four
(0.319 to 1.275) and holds detector outputs, query matching, and thresholds
fixed. Run the dev-v5 seed 43 overlap25 comparison on all 14 labeled
multi-tool validation stills:

```bash
python -m flowsis.cli.eval.ablate_base \
  --model-path outputs/overnight/dev-v5-seed43/base/overlap25/best \
  --dataset-path ../flowsis-data/exports/combined-dev-sections-coarse-v5 \
  --split validation --conditions baseline stronger_box_prior \
  --multi-tool-only --device cpu --no-amp --num-workers 0 \
  --output-path outputs/experiments/instance-separation/box-prior-v5-validation-multi.json
```

| Cohort | Images | Matched Dice, saved → stronger | Mask AP50, saved → stronger | Union Dice, saved → stronger |
| --- | ---: | ---: | ---: | ---: |
| All multi-tool stills | 14 | 0.546 → 0.573 | 0.033 → 0.174 | 0.921 → 0.923 |
| Intersecting ground-truth boxes | 9 | 0.554 → 0.569 | 0.061 → 0.166 | 0.920 → 0.923 |
| Separate ground-truth boxes | 5 | 0.531 → 0.580 | 0.014 → 0.234 | 0.921 → 0.923 |
| Sampled single-tool controls | 28 | 0.834 → 0.833 | 0.831 → 0.795 | 0.935 → 0.933 |

These are development results from FlowSIS's base evaluator and compare two
settings of one checkpoint. The 14 stills represent two captures, with six
images of two scissors and eight images of forceps alongside a suction tube.
Matched Dice for the same-class scissors pair rose from 0.632 to 0.668.
The single-tool control used one still per sampled capture (14 captures, seed
42) and two frames per recording (seven recordings, at the one-third and
two-thirds positions among eligible frames). Its lower mask AP50 argues for
keeping the stronger prior as an experimental control. See the
[multi-tool ablation](../../outputs/experiments/instance-separation/box-prior-v5-validation-multi.json)
and [single-tool control](../../outputs/experiments/instance-separation/box-prior-v5-validation-single-control.json).

On the same 24 challenge frames as the earlier replay, median duplicate
coverage of the predicted union fell
from 79.5% to 55.6%, and median IoU between the two highest-scoring masks fell
from 0.597 to 0.231. Median union area also fell from 19,703 to 17,882 pixels.
With no reference masks, the area loss could include both spill and real tool
pixels. See the [challenge measurements](../../outputs/experiments/instance-separation/box-prior-challenge-unlabeled.json).

A query-specific mask head trained with an explicit penalty for assigning
pixels of other visible tools to the matched query is a candidate when spill
persists. Compare at fixed detector weights and training budget, and track
visible-target recall to catch erosion of thin tips.

### Query-local mask head experiment

The opt-in head samples a 4 × 4 feature grid inside each expanded detector
box and uses the query's mask embedding to pool sampled features. A
zero-initialized projection adds the pooled appearance to the existing mask
embedding. The resulting embedding still scores the whole image, including
pixels beyond the sampled box. The runner trains both heads from the same
shared-weight initialization with a frozen detector and the matched run's
head-only training recipe.

```bash
matched=outputs/overnight/matched-flowsis-20261212-143833-cIyd5u
bash experiments/run_query_local_masks.sh \
  outputs/benchmarks/matched-flowsis-data-f5ff0cb24f2a/training-data \
  "$matched/training/detector-training/checkpoint-028063" \
  "$matched/training/prompts/embeddings" \
  outputs/experiments/instance-separation/query-local-seed42
```

The runner scores both trained checkpoints plus the baseline with its soft box
prior multiplied by four. It writes `multi-tool.json` and `single-tool.json`
with class-aware mask AP50, matched Dice and boundary F1. The instance audit
reports missing and wrong-class boxes at IoU 0.5, duplicate accepted masks,
visible-pixel recall including misses, and the fraction of localized matched
mask pixels that spill onto other annotated tools. Neighbor spill excludes
pixels also labeled as part of the matched target. The audit includes
overlapping and same-class multi-tool cohorts where available. Use
`PROFILE_VIDEO=challenge.mp4` to measure end-to-end inference latency for
both trained heads on the same frames.

Rerunning the 14-still dev-v5 box-prior pilot with `--instance-diagnostics`
found 20 localized matches out of 28 targets in both arms, with one missing
box and seven wrong-class boxes. The stronger prior reduced neighbor spill
from 30.5% to 25.6% of localized mask pixels and reduced visible-pixel recall
from 71.4% to 70.8%. This is the two-capture development cohort.

The matched snapshot has only seven multi-tool validation stills from one
capture. Use this run for development and supply `EVAL_DATASET` with a
validation export whose captures were excluded from detector and mask training.
Keep the class order and include labeled single-tool and cluttered examples
for both cohort reports. Record the capture counts along with the scores and
repeat the pair with a second seed.

#### Seed 42 matched-validation result

Both arms completed ten head-only epochs with 14,770 batches each. The training
manifests record revision `1c145fe` with local changes. The two selected
checkpoints contain byte-identical detector weights. Whole-validation matched
Dice selected epoch 8 for the baseline (91.49%) and epoch 9 for the query-local
head (91.33%). The stronger prior uses the selected baseline checkpoint.
Both reports score validation at 0.5 detection and mask thresholds.

| Evaluation metric | Baseline | Stronger prior | Query-local |
| --- | ---: | ---: | ---: |
| Multi-tool mask AP50 | 51.17% | 63.43% | 56.95% |
| Multi-tool matched Dice | 78.89% | 79.79% | 79.97% |
| Multi-tool neighbor spill | 11.64% | 8.60% | 14.12% |
| Multi-tool visible-pixel recall | 79.82% | 79.16% | 82.91% |
| Intersecting-box neighbor spill, 3 stills | 13.87% | 13.56% | 3.58% |
| Separate-box neighbor spill, 4 stills | 10.57% | 6.11% | 18.29% |
| Single-tool matched Dice | 91.78% | 91.82% | 91.59% |
| Single-tool visible-pixel recall | 94.95% | 94.62% | 92.19% |

On the three intersecting-box stills, matched Dice rose from 69.05% to 74.22%
with the query-local head, and spill fell from 1,353 pixels to 331. On the
four separate-box stills, spill rose from 2,156 pixels to 4,265. All arms
had 12 localized matches, one missed box, and one wrong-class box across
the 14 multi-tool targets. All seven stills show a needle holder and an
osteotome from one capture. The 616 single-tool views include frames from
recordings seen in training. This run has no inference latency profile.

Keep the baseline as the default and retain both variants for a paired
re-evaluation on capture-held-out data. Include same-class pairs and both box
overlap strata. If the query-local head again helps intersecting tools while
increasing spill elsewhere, test the neighbor-pixel loss with single-tool
visible-pixel recall as a retention metric.

See the [multi-tool report](../../outputs/experiments/instance-separation/query-local-seed42/multi-tool.json)
and [single-tool report](../../outputs/experiments/instance-separation/query-local-seed42/single-tool.json).
Their evaluated cohort fingerprints are `ff8fbd8496d4b05f` and
`e4ce3589fd79c9eb`, respectively.

#### December 17 unseen-tool-v3 separation diagnostic

The fresh v3 foundation checkpoint was scored on all 40 multi-tool validation
stills (80 targets, four held-out capture groups). Two accepted queries were
available in 36 images. In 22 images an accepted mask covered at least half
of both annotated instances. Of these 22 images, 19 had two distinct boxes
localized to their respective tools at IoU ≥ 0.5. Even spatially separated
tools produced near-identical masks. Keeping the matched, accepted masks and
correcting their labels raised matched Dice from 37.68% to 64.27%; optimizing
one-to-one assignment independently of class reached 68.36%.

The CPU controls reused the detector outputs across all arms. All 40 multi-tool
stills and a 14-still single-tool control sampled across available class/capture
groups were scored at the saved 0.5 thresholds. Mask metrics use the historical
640-pixel evaluation grid. The stronger prior multiplies the saved strength
0.485 by four; hard clipping to the expanded detector box is a diagnostic.

| Condition | Multi-tool matched Dice | Class-independent optimal Dice | Neighbor spill | Images with merged masks | Single-tool matched Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 37.68% | 68.36% | 31.43% | 22 | 81.23% |
| Stronger box prior | 39.80% | 72.37% | 20.38% | 15 | 81.17% |
| Oracle text | 37.88% | 68.76% | 31.14% | 22 | 81.23% |
| No text | 37.24% | 67.61% | 32.28% | 24 | 81.23% |
| Hard expanded-box clipping | 42.31% | 76.39% | 10.09% | 10 | 81.23% |

With disjoint GT boxes, clipping reduced merged scenes from 8/16 to 1/16;
with intersecting boxes, it reduced them from 14/24 to 9/24. This motivates
learned per-pixel spatial conditioning and neighbor exclusion. The v3 training
split has only 115 real multi-tool stills from 17 samples (about 8.1% of draws
under the existing sample-balanced sampler, prior to synthetic augmentation).
There are no annotated multi-tool training videos. Repeat the earlier
query-local arm on v3 using the existing seed-42 foundation as the matched
control. Then compare a neighbor-mask repulsion objective inspired by
[MDQE](https://arxiv.org/abs/2303.14395), and a relative-coordinate mask head
inspired by [CondInst](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123460273.pdf).
Use all other visible annotated tools as negatives, excluding any shared
annotation pixels, because leakage also occurs between disjoint boxes.
Evaluate accepted class-independent mask quality, spill, visible-pixel recall,
matched Dice, and latency, stratified by capture and box overlap.
Consider mask-aware query matching inspired by
[Mask DINO](https://arxiv.org/abs/2206.02777) and, subsequently, test the selected
architecture on [OVIS](https://arxiv.org/abs/2102.01558).

The controls used revision `1e2748b` with local changes, the v3 foundation
seed-42 base, and the export fingerprint recorded in its `dataset_audit.json`.
The diagnostic scripts and per-image results are preserved in
[audit output](../../outputs/experiments/combined-unseen-tool-v3/audit-multitool-foundation/).
Run from the repository root with the FlowSIS environment active:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python \
  outputs/experiments/combined-unseen-tool-v3/audit-multitool-foundation/controls.py
```

The trained query-local replication and the new loss/architecture ablations
are pending.

#### Unseen-tool-v3 capacity and native-grid results, December 18

The seed-42 capacity run completed, with the detector frozen and identical
localization counts across all arms. Continued training, the integrated
residual and the wider head scored 81.33%, 81.38% and 81.24% whole-validation
matched Dice respectively, versus 80.92% for the original. Multi-tool Dice
was 38.74%, 38.97% and 39.32%, versus 37.40% originally. Neighbor spill on
localized multi-tool masks was 30.72%, 33.13% and 31.34%, versus 31.89%
originally. Capacity expansion has so far provided little benefit over the
continued control and the residual's spill increased, reversing the previous
matched-data spill improvement. See
[capacity seed 42](../../outputs/experiments/combined-unseen-tool-v3/capacity-seed42/comparison.json).

Both seed-43 capacity expansions completed. All six training arms across both
seeds finished four epochs and satisfy the detector guardrails. SHA-256
verification found identical detector weights in the original and all six
selected capacity checkpoints. The full-validation scores cover 1,902 targets
in 1,863 images, with 80 multi-tool targets from four capture groups.

| Model | Overall Dice, 42 | Overall Dice, 43 | Multi-tool Dice, 42 | Multi-tool Dice, 43 | Neighbor spill, 42 | Neighbor spill, 43 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 80.92% | 80.92% | 37.40% | 37.40% | 31.89% | 31.89% |
| Continued | 81.33% | 81.19% | 38.74% | 39.71% | 30.72% | 30.54% |
| Residual | 81.38% | 81.31% | 38.97% | 39.88% | 33.13% | 30.63% |
| Wide | 81.24% | 81.34% | 39.32% | 39.28% | 31.34% | 31.56% |

The capacity expansions differ from continued training by at most 0.16 Dice
points overall and 0.58 points in multi-tool Dice. The residual and wider
heads both increase neighbor spill relative to continued training at both
seeds. Every arm has 42 correctly localized matches, 30 wrong-class box
targets and seven missing-box targets in the multi-tool cohort. The primary
instance-separation problem persists, so continue the supervised neighbor
exclusion and spatial conditioning experiments. See
[capacity seed 43](../../outputs/experiments/combined-unseen-tool-v3/capacity-seed43/comparison.json).

A shared-detector CPU replay of all 40 multi-tool stills confirmed the mask
merging issue after capacity training. The optimal class-independent score
uses one-to-one accepted-mask assignment, and a merged image contains at
least one accepted mask covering at least half of both annotated tools.

| Head | Merged images, 42 | Merged images, 43 | Class-independent Dice, 42 | Class-independent Dice, 43 |
| --- | ---: | ---: | ---: | ---: |
| Original | 22/40 | 22/40 | 68.36% | 68.36% |
| Continued | 24/40 | 22/40 | 70.16% | 70.98% |
| Residual | 25/40 | 23/40 | 69.97% | 71.33% |
| Wide | 25/40 | 23/40 | 70.72% | 70.59% |

The expansions actually merge one additional scene relative to the continued
head in each seed. The original stronger-box-prior control reduced this count
from 22 to 15. Keep the continued head as the compute-matched reference and
prioritize explicit spatial/instance discrimination. See the
[repeat audit](../../outputs/experiments/combined-unseen-tool-v3/audit-multitool-foundation/capacity-controls.json).
Reproduce it from the repository root with:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python \
  outputs/experiments/combined-unseen-tool-v3/audit-multitool-foundation/capacity-controls.py
```

The seed-42 native-grid comparison scored 1,645 frames across four recordings
with no recording or capture overlap with training. The shared-selection
protocol reports:

| Cohort | Frames | Base Dice | Continued | Current-frame | Recurrent |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1,645 | 83.65% | 84.15% | 84.01% | 84.02% |
| Observed | 1,398 | 94.01% | 94.62% | 93.36% | 93.38% |
| Detector miss | 214 | 28.45% | 28.41% | 35.50% | 35.42% |
| Selection miss | 33 | 2.56% | 2.50% | 2.56% | 2.55% |

At seed 42 the refiners improve native-grid masks on detector-miss frames and
reduce Dice on observed frames. Recurrence contributes essentially zero
additional Dice across the full cohort. The seed-43 native-grid comparison
used identical frame keys, event categories, selected queries, tracks and base
scores, and has the following results:

| Cohort | Frames | Base Dice | Continued | Current-frame | Recurrent |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1,645 | 83.65% | 83.95% | 84.18% | 84.46% |
| Observed | 1,398 | 94.01% | 94.24% | 93.72% | 94.36% |
| Detector miss | 214 | 28.45% | 29.24% | 34.43% | 32.41% |
| Selection miss | 33 | 2.56% | 2.63% | 2.59% | 2.60% |

Native-grid recurrence improved over the original base by 0.38 and 0.81
Dice points at seeds 42 and 43, and over current-frame correction by 0.007
and 0.28 points. The recording-weighted recurrence-minus-current gains are
−0.022 and +0.24 points. Seed 43 improves all four recordings over the original
base; seed 42 improves two. The earlier resized-mask, tracked protocol gave
recurrence-minus-current changes of +0.07 and −0.61 points, respectively.
The ranking is sensitive to the evaluation protocol, so retain the native
grid and shared selection when comparing mask architectures. The earlier
matched-data native-grid comparison found both refiners below the base.

Both seeds show refinement gains during actual detector misses. Recurrence
trails current-frame refinement on this event cohort by 0.08 and 2.02 points,
respectively, despite its seed-42 advantage in the synthetic drop probe.
Actual misses include incorrect classification and localization. At seed 43,
recurrence improves the observed masks by 0.35 points over base, and leads
current-frame correction by 0.64 points. Current-frame refinement reduces
observed Dice at both seeds. There are 41 scored gap events, 39 recoveries and
no reviewed empty exits. See the
[seed-42 native-grid comparison](../../outputs/experiments/combined-unseen-tool-v3/aligned-seed42/comparison.json)
and [seed-43 comparison](../../outputs/experiments/combined-unseen-tool-v3/aligned-seed43/comparison.json).

##### P1 Learn when mask refinement is beneficial

Both v3 refiner pairs used the refined-mask fallback for unconfirmed or stale
track selections. It fired on 23 of 1,645 validation frames (six without a
selection and 17 stale selections). On those same frames with matched runtime
selections, the native-grid raw base Dice was 89.22%, versus 88.69% and 89.58%
for recurrent masks at seeds 42 and 43. This fixed-selection replay measures
the existing candidates. The fallback primarily repairs selection failures.
The recurrent training runs did not use the learned history-reliability gate.

The native-grid results motivate learning how strongly to refine each current
observation. An oracle choosing the better existing base or recurrent mask
would score 84.73% Dice, compared with 83.65% for the shared-selection base
and 84.02% for recurrence. A diagnostic rule using the ground-truth observed
event category to retain the base and the refined mask otherwise would reach
84.55%. At seed 43, the two-candidate oracle reaches 84.61%, versus 84.46% for
recurrence alone. The same ground-truth event rule reaches 84.16%, because
recurrence also helps observed frames in that seed. This motivates a learned
quality estimate that accounts for both observation reliability and the
predicted value of the correction. These are fixed-output estimates of
headroom using validation labels.

- [ ] Compare an unconditionally refined mask, a detector-confidence threshold
  control, and a learned gate that scales the residual correction between the
  current base and refined masks. Keep the startup/stale-selection fallback
  and training budget matched. Use the refiner's existing missing-observation
  path when a usable current base mask is unavailable.
- [ ] Train the gate with supervised base-mask quality and refinement gain on
  training clips. Consider detector confidence/class ambiguity, query and mask
  features, mask uncertainty, observation age and current/history agreement.
  Preserve an already accurate base mask with a retention loss. Detector
  confidence alone can be high for an incorrect or merged instance mask.
- [ ] Compare current-frame and recurrent versions of the gated correction.
  Use native-grid evaluation on independent captures, including observed
  targets, detector and selection misses, recovery, and multi-tool scenes.
  Report paired mask changes, confidence calibration, recording-weighted Dice,
  mask spill, visible-pixel recall and latency across seeds. Reserve the
  unseen-tool test cohort for the selected recipe.

The objective is a learned, base-preserving refinement that applies substantial
corrections when warranted and attenuates corrections on already good masks.
See the [native-grid frame scores](../../outputs/experiments/combined-unseen-tool-v3/aligned-seed42/frames.csv)
and [runtime selection diagnostics](../../outputs/experiments/combined-unseen-tool-v3/history-seed42/eval-recurrent/runtime_diagnostics.csv).

Seed 43 continued training completed all four epochs (epoch 3 selected).
The first residual attempt stopped during epoch 1 at the second WSL
system-memory OOM at 22:38 EST on December 17, 2026, before writing an epoch
checkpoint. It was restarted from the original foundation and the interrupted
logs were archived. Both seed-43 capacity and native-grid reports completed
by 02:00 EST on December 18. The complete v3 suite used validation only,
reserving the unseen-tool split. The v3 runs used torch 2.15.0/CUDA 13.2,
whereas the earlier matched-data capacity runs used torch 2.12.1/CUDA 13.0.
The changed cohort, taxonomy and software environment constrain causal
attribution of differences between the two campaigns. The run resumed with:

```bash
bash outputs/experiments/combined-unseen-tool-v3/resume-capacity43.sh
```

For each run, add the hypothesis, status, exact command, code revision, dataset
fingerprint and split, seed, checkpoint paths, matched baselines, results by
cohort, and decision. Mark development findings separately from held-out
confirmation. Keep runs that fail to improve and record why a variant was
retained, revised, or dropped. Reference this roadmap from `AGENTS.md` and
update the roadmap as evidence changes.
