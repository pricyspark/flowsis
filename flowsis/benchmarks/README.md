# Segmentation benchmarks

This suite compares single-frame FlowSIS with external instance-segmentation
models on identical samples and existing dataset splits. It leaves FlowSIS's
normal inference API and legacy evaluator unchanged. Component and temporal
ablation orchestration are future work; their results should remain separate
from this external comparison.

Run commands from the FlowSIS repository root, with the repository installed or
on `PYTHONPATH`. In the existing FlowSIS environment, install the shared evaluator
with `pip install -e '.[benchmark]'` (or use
`flowsis/benchmarks/requirements.txt`). Add the dependencies for the chosen backend. Dependencies are imported on demand.
The installed `flowsis-benchmark` command accepts the same arguments as
`python -m flowsis.benchmarks`. Separate model environments can exchange the prepared dataset and prediction
artifacts; offline evaluation only needs the shared evaluation dependencies.

The base `environment.yml` does not install the optional YOLO or D-FINE-seg
packages. Pulling the repository also does not update an existing environment.
To run both bitmap backends, activate the intended training environment and run
from the repository root:

```bash
python -m pip install -e '.[benchmark,yolo,dfine-seg]'
python -c 'import sys, ultralytics, dfine_seg; print(sys.executable); print("Both benchmark backends import successfully")'
```

Use that same interpreter for downloading weights and launching the GPU-sharing
test. The temporary benchmark environment used during development is local to
that machine and is not included in Git.

## Prepare the dataset once

```bash
python -m flowsis.benchmarks prepare \
  --source /path/to/flowsis-data-output \
  --output data/segmentation-benchmark \
  --dataset-version YOUR_DATASET_VERSION
```

The input is a saved Hugging Face `DatasetDict` using the existing FlowSIS image
and mask-bundle schema. The snapshot preserves every existing split and class ID,
applies `base_eligible` uniformly when present, and retains annotated empty images.
It materializes complete RGB images, including decoded video frames, and exact
COCO RLE masks. Boxes and areas are derived from those masks. Original source
files are not changed. Snapshot files are content-hashed and checked at each stage.
Saved-frame exports may contain multiple short runs per original recording,
including single-frame runs. All eligible frames are retained; manifest samples
preserve `video_id`, `sequence_id`, frame index, and timestamp. Bootstrap grouping
uses capture session or original video, so separate runs are not independent recordings.
By default, whole original recordings must remain in one split; section exports
sharing a recording between training and evaluation fail the grouping checks.
Preparation defaults to requiring session separation too. For sample holdouts,
pass `--split-by sample` to `prepare` or the pilot runner: shared sessions and
physical tools are allowed, while sample IDs and original videos remain disjoint.
This option validates existing assignments; it never changes the source splits.

For development comparisons or GPU memory/throughput diagnostics using an
existing section-split export, explicitly pass `--split-by section`:

```bash
python -m flowsis.benchmarks prepare \
  --source ../flowsis-data/exports/combined-sections \
  --output outputs/benchmarks/combined-sections-snapshot \
  --dataset-version combined-sections-development-v1 \
  --split-by section
```

This option preserves every existing split assignment and the shared class
vocabulary. It permits shared original recordings and video capture IDs, but
requires each video frame to have a recording identity, a split-disjoint
`sequence_id` and a nonnegative integer `frame_index`. Repeated frames identified
by video ID or video path are rejected. Still-image capture IDs remain disjoint,
and duplicate image identities/pixels, invalid masks and unsupported ignored
regions remain errors. The manifest records `split_grouping: section` and
`evaluation_scope: within_recording_sections`. The session default is unchanged.

Use the resulting snapshot as the GPU-sharing script's first argument. The
source export's referenced image/mask assets must exist locally; preparation
materializes them into the snapshot without changing the source export. Results
from this snapshot describe held-out sections of familiar recordings, not
generalization to recordings absent from training.

Missing or duplicate image IDs, capture groups crossing splits, identical images crossing
splits, invalid masks, explicitly incomplete annotations, and nonempty ignored
regions fail preparation. An absent annotation-completeness flag is an assertion
by the dataset producer that annotations are complete. Verify that assumption.
Image identity uses `image_id`, falling back to `sample_id` for legacy exports.
Repeated `sample_id` values group captures and are valid within a split; they are
retained for bootstrap grouping when session/video metadata is absent.
Grouping checks use sample and video IDs, plus capture-session IDs in session mode; they cannot infer
patient, subject, or acquisition relationships missing from the source metadata.

The full-image snapshot can be larger than the source. Store it, model weights,
native exports, and prediction caches outside Git.

## Configure and train

### YouTube-VIS 2021

Download and extract the train and validation frame archives from the
[official release](https://youtube-vos.org/dataset/vis/), and get the labeled
ground-truth JSON for each split. The preparation command reads local files.
Set the four input paths below to match your extracted release. The validation
JSON must include per-track `segmentations`. Each frame directory should
directly contain the paths listed in its JSON's `videos[].file_names`, typically
under `JPEGImages`.

```bash
train_json=/path/to/extracted/train/instances.json
train_frames=/path/to/extracted/train/JPEGImages
validation_json=/path/to/ground-truth/valid.json
validation_frames=/path/to/extracted/valid/JPEGImages
snapshot=/path/to/extracted/youtube-vis-2021-benchmark

python -m flowsis.benchmarks prepare-youtube-vis \
  --train-json "$train_json" \
  --train-frames "$train_frames" \
  --validation-json "$validation_json" \
  --validation-frames "$validation_frames" \
  --output "$snapshot" --include-flowsis

bash experiments/train_shared_gpu.sh \
  "$snapshot" /path/to/yolo26m-seg.pt /path/to/dfine_seg_m_coco.pt 0 100
```

The launcher starts both training jobs on the specified physical GPU. The
snapshot also works with individual `train --config` runs. The optional
`--test-json` and `--test-frames` pair imports a labeled test split for later
evaluation. Checkpoint selection uses per-frame COCO mask AP on official
validation. Both trainers receive only train and validation frames.

The snapshot records original category IDs, video IDs, frame order and track
IDs, along with copies of the original annotation JSONs. By default, it hard-links
the extracted frames, so the source and both baseline trainers use one set of
image bytes. Put the snapshot on the same filesystem as the extracted frames.
In-place edits through either path change the shared data and invalidate the
snapshot hash. Use `--copy-frames` only when you need independent image storage.
A null segmentation leaves that instance absent from the frame,
and frames with zero instances are kept. The frame index is the zero-based
position in the release's `file_names` list. Preserve this cadence for the later
video evaluation.

`--include-flowsis` writes a portable dataset to `"$snapshot/flowsis"`.
It adds Arrow metadata and packed mask bundles, and reads images from the
same snapshot.
Use it with the [FlowSIS training commands](../../README.md#train). Generate a
prompt bank for the YouTube-VIS taxonomy and train the matching detector,
base head, and temporal refiner. Use dataset-specific paths for the prompt
suite and embeddings. Clip strides count released frames. The snapshot retains
source filenames for checking the actual sampling interval.

### Surgical-tool snapshots

After a successful co-location test, train both medium models on the complete
prepared snapshot using the tested 640-pixel, FP32, batch-one recipes:

```bash
bash experiments/train_shared_gpu.sh \
  outputs/benchmarks/combined-sections-snapshot \
  pretrained/yolo26m-seg.pt pretrained/dfine_seg_m_coco.pt 1 100
```

This launcher uses physical GPU 1 for both independent processes;
each sees only logical `cuda:0`. It starts from the original medium pretrained
weights, creates fresh output directories, and retains the snapshot's original
split assignments. Pass the full snapshot, not the subset created by the
co-location test. The epoch target defaults to 100, with no wall-clock limit.
The initial epoch horizon does not establish convergence.

Both jobs train concurrently and select checkpoints using shared validation
mask AP. After both training jobs finish, validation scoring and inference
profiling run serially, without a competing training job. A failed job does not
prevent the other job from finishing and being scored; the launcher returns a
failure status if either training or scoring fails. Test is not evaluated.
Results are under `outputs/benchmarks/full-shared-TIMESTAMP/{yolo,dfine-seg}`;
watch `training/native.log`, `training/epochs.jsonl` and `summary.json` there.
Use `nohup` or a persistent terminal session for long runs.

For an initial timing and training-behavior check, run this pilot from the repository
root in the FlowSIS environment (with the benchmark extra installed):

```bash
python -m experiments.pilot_benchmark --source /path/to/export \
  --output outputs/benchmarks/maskrcnn-pilot --epochs 3 --max-minutes 30
```

The pilot downloads official torchvision Mask R-CNN ResNet50 FPN v2 weights unless
`--checkpoint /path/to/official-weights.pth` is provided. It prepares a checked
snapshot, trains with batch size one at 640 pixels, selects on validation, scores
validation, and profiles inference. It requires nonempty train/validation/test
splits and never evaluates the test set. `pilot.json` records elapsed preparation,
training/epoch-validation and scoring time, epoch loss/AP, inference speed and peak
CUDA allocation. The default device is `cuda:0`; CPU requires `--device cpu`.
The 30-minute target applies to training at boundaries, so one epoch plus validation
can overrun it; preparation, download, final scoring and profiling take extra time.
Use a fresh output directory for each pilot. These runs diagnose throughput and
failures; they do not establish model rankings or convergence. The generated
`train.json` and `eval.json` preserve separate initial and selected checkpoints.

Copy [example.json](example.json) and adjust its paths. Paths are relative to the
configuration file. `model.checkpoint` is initially the pretrained checkpoint;
download weights explicitly before starting a run. Local checkpoints are hashed.
Remote Transformers checkpoints require a full 40-character commit in
`model.options.revision`; their processors use that revision too.

For an overnight preflight of the bitmap integrations, reuse a pilot's frozen
`dataset` directory. Use an environment containing both optional backends and
run from the repository root:

```bash
timeout --signal=TERM --kill-after=30s 359m \
  python -u -m experiments.benchmark_preflight \
  --dataset outputs/benchmarks/YOUR_COARSE_PILOT/dataset \
  --output outputs/benchmarks/YOUR_FRESH_PREFLIGHT \
  --max-hours 5.8
```

This runner checks CUDA and dependencies, runs regression tests,
verifies the snapshot hashes, and selects 16 training and 32 validation images
covering represented classes and still/video sources. Original split membership
is preserved. For YOLO26n-seg and D-FINE-seg nano, it downloads official initial
weights, runs a small-set learning diagnostic with augmentation disabled and
then a six-epoch full-dataset pilot with a 60-minute native training budget.
Each stage has an external timeout, and the overall command stops within six
hours, including its termination grace period. Download failures and stage
timeouts are recorded; later independent stages can continue. Timed-out stages
can leave partial artifacts.

Inspect `status.json`, per-stage logs and each experiment's `summary.json`.
Small-set summaries include training AP for the validation-selected checkpoint;
pilot summaries include validation AP and profiling. A completed stage does not
establish adequate learning: inspect its curves and training AP. No test-set
evaluation is run. Other backends and visual augmentation review are separate
preflight tasks.

To repeat the YOLO small-set learning diagnostic after an accumulation-limited
run, use the existing `small-dataset` and original COCO weights:

```bash
timeout --signal=TERM --kill-after=30s 359m \
  python -u -m experiments.benchmark_preflight \
  --yolo-learning-check \
  --dataset outputs/benchmarks/PREVIOUS_PREFLIGHT/small-dataset \
  --weights outputs/benchmarks/PREVIOUS_PREFLIGHT/weights/yolo26n-seg.pt \
  --output outputs/benchmarks/FRESH_YOLO_LEARNING_CHECK \
  --max-hours 5.8
```

This mode runs two fresh AdamW recipes at learning rates `1e-4` and `3e-4`.
Each has a 90-minute native training budget, batch size one, `nbs=1` (one
optimizer update per image), zero warmup, constant learning rate, zero weight
decay and disabled augmentation. It reports both the validation-selected
checkpoint (`summary.json`) and the last checkpoint (`latest-summary.json`),
including its optimizer-update count. `overlays/train` and `overlays/validation`
contain original/ground-truth/prediction panels using the validation-calibrated
confidence threshold. Test evaluation remains untouched. This is a memorization
diagnostic recipe, not a proposed full-benchmark training configuration.

The repository includes `experiments/test_gpu_colocation.sh`, an experimental
development utility for hardware/model sizing, to test whether medium YOLO and
D-FINE-seg jobs can share one GPU. It is separate from the final accuracy
benchmark and can be removed when superseded; generated artifacts live under
ignored `outputs/` directories. Run
`bash experiments/test_gpu_colocation.sh DATASET YOLO_MEDIUM_WEIGHTS
DFINE_MEDIUM_WEIGHTS GPU_INDEX` from the repository root in an environment with
both backends installed. `DATASET` is the frozen benchmark snapshot. The weights
must be local `yolo26m-seg.pt` and `dfine_seg_m_coco.pt` checkpoints. The GPU index
defaults to 1; all training processes see only that GPU.

This diagnostic selects 128 training and 64 validation images,
covering represented classes, still/video sources, large images and images with
many instances. It runs three epochs per model alone, then both concurrently,
at 640 pixels, batch size one, zero loader workers and the current FP32 pilot
recipes. Each job has a 45-minute external limit. It records sampled whole-GPU
memory/utilization, per-process peak host RSS, elapsed time and completion status.
`report.json` compares serial baseline time with concurrent pair completion time;
speedup greater than one favors sharing for this test. A failed or timed-out job
invalidates that comparison. Short subsets and sampled memory peaks do not
guarantee that longer full-data runs will fit, and concurrent validation peaks
are not forced to coincide. Leave GPU memory headroom and keep final inference
profiling separate from this contention test.

```bash
python -m flowsis.benchmarks train --config /path/to/train.json
python -m flowsis.benchmarks train --config /path/to/train.json --resume
```

Keep the training configuration fixed for resume, including its initial
checkpoint. Use a separate evaluation configuration pointing at the checkpoint
reported in `training.output_dir/result.json`. Give repeated seeds distinct
training and evaluation directories, and the same `model.name` for aggregation.

| Backend | Training and checkpoint requirements |
| --- | --- |
| `flowsis` | Train with the existing `flowsis-train-base` command; pass its checkpoint directory for evaluation. |
| `yolo` | Native Ultralytics trainer, e.g. local `yolo26s-seg.pt`, with a bitmap dataset adapter; optional `training.native` holds supported arguments such as `imgsz`, `optimizer`, and `patience`. |
| `dfine-seg` | Native `dfine-seg==0.8.2` trainer with a bitmap dataset adapter and a local instance-segmentation checkpoint. `training.native` is a nested native configuration. Optimizer-state resume is unavailable and rejected explicitly. |
| `maskrcnn` | Torchvision Mask R-CNN ResNet-50-FPN v2, initialized from a local official COCO state dict. The classification and mask predictors are replaced for this dataset. A small explicit PyTorch loop uses AdamW and cosine scheduling. Evaluation accepts the suite's `best.pt` format. |
| `mask2former` | Transformers model/processor directory or pinned Hub checkpoint. Native Transformers `Trainer`, with the model's native segmentation loss and exact independent target masks. |
| `rf-detr` | Transformers RF-DETR instance-segmentation checkpoint and processor. Uses native Transformers `Trainer`, rather than Roboflow's separate training recipe. |

For Transformers and Mask R-CNN, the initial recipe uses learning rate `1e-4`,
weight decay `.01`, and horizontal flip probability `.5`; configure these per
model using validation results. These are starting recipes, not claims of tuned
or paper-equivalent performance. Transformers training requires `accelerate` and
currently supports CPU or one visible CUDA device. Set model-specific inference
resolution in `model.options` (processor settings under `processor` for
Transformers). Mask R-CNN inference supports `min_size` and `max_size`.

Every integrated external trainer selects its best checkpoint using the shared
full-image validation COCO mask AP, including native YOLO and D-FINE-seg runs.
Training exports contain train and validation samples only. The original test
annotations are never passed to a trainer. Native transforms and augmentations
may differ, but source sample membership and validation ground truth do not.

YOLO and D-FINE-seg training decode the frozen RLE masks directly into independent
instance bitmaps. There is no polygon round trip: holes, disconnected regions and
overlapping instances are retained. Models, native losses and optimizer code are
unchanged. Source masks are exact before spatial transforms; normal training
resizing can still alter pixel geometry.

YOLO's bitmap recipe uses square letterboxing, nearest-neighbor mask resizing,
horizontal flips (`fliplr`, default 0.5) and optional vertical flips (`flipud`).
It uses independent full-resolution masks (`overlap_mask=False`, `mask_ratio=1`)
and supplies the native semantic auxiliary target. Polygon-dependent geometry,
mosaic, mixup, copy-paste, color augmentation and multiscale are disabled;
unsupported nonzero settings are rejected. Its final native evaluation is skipped;
the suite still selects checkpoints on original-mask validation AP. Native
per-epoch validation uses bitmap targets too. The resolved input settings are
saved in `native-input.json` and the native trainer's `args.yaml`.

D-FINE-seg uses its native image/mask augmentation pipeline with nearest-neighbor
mask interpolation, retaining instance identities after bbox filtering and
recomputing boxes from transformed masks. Mosaic and batch multiscale are
disabled; batch multiscale is rejected if requested. Its native sampling,
normalization and collation remain in use. Both adapters expose train and
validation only, and evaluation continues to use the original RLE masks.
Remove nonzero `training.max_polygon_pixel_error` from old training configurations.
Use fresh training directories for the changed input pipeline.

Polygon export remains an optional compatibility diagnostic, independent of
training. It audits rasterized polygons against source masks and rejects any
pixel change by default. To inspect an export:

```bash
python -m flowsis.benchmarks export-yolo --config /path/to/train.json \
  --output /path/to/polygon-export
```

## Predict and evaluate

```bash
python -m flowsis.benchmarks predict --config /path/to/eval.json --split validation
python -m flowsis.benchmarks calibrate --config /path/to/eval.json
python -m flowsis.benchmarks evaluate --config /path/to/eval.json --split validation
python -m flowsis.benchmarks predict --config /path/to/eval.json --split test
python -m flowsis.benchmarks evaluate --config /path/to/eval.json --split test
```

Use `predict --resume` to fill missing images after interruption. Predictions are
compressed per image using RLE, written atomically, and bound to the dataset,
checkpoint, class mapping, and inference settings. Evaluation can be rerun without
loading a model. Retain the snapshot, configuration, checkpoint and `run.json`.
An interrupted final file is never treated as a completed prediction.

Defaults are confidence cutoff `.001`, mask probability threshold `.5`, and at
most 100 predictions per image. Ultralytics returns native binary masks and only
supports `.5` in this adapter. Class names are checked and reordered explicitly;
`model.model_labels`, if necessary, declares the native class order and is
recorded as an assertion. It does not fine-tune a model for new classes.

COCO mask and box AP/AP50/AP75 and AR use official `pycocotools` matching and
101-point interpolation, with per-class results. Classes without ground truth
have `null` AP. Mask2Former has no box head; its box metrics use mask-derived
bounding boxes. They should be identified as such when reporting box performance.
Increasing `evaluation.max_detections` changes the protocol from standard AP100.

Calibration maximizes class-aware instance mask F1 at IoU `.5` over a fixed
validation threshold grid; ties prefer higher confidence. Test evaluation requires
that validation artifact. Thresholded metrics include mask precision/recall/F1,
foreground-union Dice/IoU, union boundary F1 with one-pixel tolerance, and false
positives on empty images. Both-empty union masks score one. Union metrics ignore
class identity and complement instance AP rather than replacing it.

Union Dice/IoU intervals bootstrap capture sessions, falling back to video IDs and
then individual samples. These are image-weighted 95% percentile intervals;
they are not confidence intervals for COCO AP. Reusing a seed and the same groups
supports paired analyses; the suite does not claim a significance test.

For checkpoints trained elsewhere, select among them on validation only:

```bash
python -m flowsis.benchmarks select --config /path/to/eval.json \
  --checkpoints /path/to/epoch10 /path/to/epoch20
```

Selection is written alongside the run directory as `RUN.selection.json`. Update
the evaluation configuration with the selected path before generating predictions.

## Compare and profile

```bash
python -m flowsis.benchmarks compare --runs outputs/run-a outputs/run-b \
  --split test --output outputs/comparison.json
python -m flowsis.benchmarks profile --config /path/to/eval.json \
  --split validation --warmup 5 --iterations 50
```

Comparison rejects different datasets, splits, score cutoffs, mask thresholds, and
detection limits. It reports per-run scores and mean/sample standard deviation
for model names with distinct training seeds verified against the declared
training output's checkpoint hash. Externally trained checkpoints can be compared
individually; their seeds are not inferred from filenames. Match resolutions or
measured latency deliberately when choosing model variants.

Profiling measures a fixed decoded image batch: preprocessing, inference,
postprocessing and conversion to original-resolution CPU masks. It excludes disk
decoding and model loading. Forward timing is measured in a separate pass using
native module hooks; end-to-end timing includes host transfers. CUDA/MPS work is
synchronized. Hardware, input sizes, batch size, package versions and peak CUDA
allocation are recorded. This is a controlled microbenchmark, not a workload-wide
latency distribution. `training.max_minutes` requests stopping at a training
boundary; an epoch/validation pass may overrun it.

## Storage and validation

The suite keeps two bounded native log segments (2 MiB each by default),
epoch-level summaries, and best/latest checkpoints. Transformers retains up to
two native checkpoint directories plus the final inference export. Native
configuration files preserve resolved trainer settings. Mask R-CNN and
Transformers retain optimizer/RNG state. YOLO retains its native EMA/optimizer
checkpoint, whose resume does not guarantee the same trajectory as uninterrupted
training. Checkpoints remain much larger than logs.

Run the local tests with:

```bash
python -m pytest flowsis/benchmarks/tests -q
```

The tests use synthetic data and small randomly initialized networks; they do
not establish accuracy or performance on the custom dataset. See
[DESIGN.md](DESIGN.md) for the consequential tradeoffs.
