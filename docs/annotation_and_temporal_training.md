# Reviewed data and temporal training

Collect and review annotations in the neighboring `flowsis-data` repository.
Use its reviewed export with the [shared dataset workflow](shared_dataset.md).
The FlowSIS dataset builders below import legacy reviewed manifests.

Frames with ignore regions remain available to temporal mask training, whose
pixel loss masks those regions. They are excluded from base detector training
because the current DETR loss has no pixel-level ignore contract; this prevents
unknown tool fragments from silently becoming background targets.

The visibility contract is:

- `clear`: mask, class, and base losses are valid.
- `partial`: every visible fragment belongs to one instance mask; all losses
  remain valid.
- `severe`: the neighboring track establishes identity; temporal mask loss is
  valid, but current-frame base/class losses are disabled.
- `occluded`: keep the track with visibility false and no positive mask.

Build separate Arrow datasets after review:

```bash
flowsis-build-annotated-dataset
flowsis-author-text-prompts
# Review/edit data/text_prompts.json.
flowsis-embed-text-prompts
flowsis-build-temporal-dataset
```

The model label combines the manifest's descriptive `Tool Name` with its coarse
`Tool Class`: `iris` plus `scissors` becomes `iris scissors`, and an already
complete name such as `mayo scissors` is not duplicated. The original columns
remain separate and unchanged in the manifests and Arrow object metadata.

`flowsis-author-text-prompts` interactively asks for one visual description per
class and writes three prompts per class to `data/text_prompts.json`: the
full canonical label, the exact Transformers SigLIP2 pipeline template (`This
is a photo of {label}.`), and the manually authored description. Progress is
saved after every description, and rerunning the command resumes the existing
file. No external service or API key is required.

Automatic draft generation is optional rather than part of the reproducible
core environment:

```bash
pip install -e '.[prompt-generation]'
export OPENAI_API_KEY="..."
flowsis-generate-text-prompts
# Review/edit data/text_prompts.json before embedding it.
```

The generator sends only the canonical taxonomy, not images or annotations. It
uses a pinned model snapshot and strict structured output, requests that the
response is not stored, and records the model and exact instructions in
`text_prompts.provenance.json`. It refuses to overwrite an existing suite
unless `--force` is supplied. Generated descriptions remain drafts because an
API response is neither deterministic research data nor a substitute for
checking the actual physical instruments.

To edit JSON directly instead, first write a scaffold:

```bash
flowsis-author-text-prompts --scaffold
$EDITOR data/text_prompts.json
```

Fill the third string for every class. The embedding command rejects empty or
malformed entries, so a partially edited scaffold cannot silently enter
training. `--scaffold` refuses to replace an existing file unless `--force` is
explicitly supplied.

Review or edit each description (the third string) before running
`flowsis-embed-text-prompts`. Embedding is deliberately a separate,
deterministic step: it validates all three prompt types against the current
Arrow taxonomy, then stores their pooled SigLIP2 vectors in
`data/text-embeddings`. Use `--prompt-suite PATH` to embed a different
reviewed suite with the same contract.

Write the description as a compact noun phrase beginning with the complete
label. Prefer stable visible morphology that distinguishes sibling classes:
blade or jaw proportions, tip shape, curvature, serrations, teeth,
fenestrations, shaft length, and handle geometry. Check every statement against
the physical instrument. Avoid intended use, eponyms without the coarse class,
procedure or anatomy, background, occlusion state, temporary reflections,
variable color, and negation. Keep descriptions comparably specific across
classes so one category does not receive much richer language supervision than
another.

Treat the suite as a hypothesis rather than ground truth. On validation data,
compare label-only, template-only, description-only, and all-three prompt
banks. Select wording and prompt count using validation results, never the test
set. If more descriptions are tested later, add the same number and level of
detail for every class and retain each embedding separately for the existing
query-conditioned prompt attention.

Create single-type ablation banks from the same reviewed suite with, for
example:

```bash
flowsis-embed-text-prompts \
  --prompt-type description \
  --output-dir data/text-embeddings-description-only
```

Repeat `--prompt-type` to test a subset; omitting it embeds all three.

For a public experiment, commit the final reviewed prompt JSON used for the
reported run somewhere outside the ignored `data/` tree, such as
`configs/prompt_suites/<experiment>.json`, along with its generation provenance
when applicable. Reproduction should embed this checked-in artifact rather than
regenerating prompts from an external service.

Both builders split connected physical-tool/capture-session groups as units.
The base loader samples physical tools, then samples, then rotations
hierarchically. The temporal loader dynamically emits clips of 4–8 frames with
default stride probabilities 0.7/0.2/0.1 for strides 1/2/3. It keeps masks as
external per-frame bundles, avoiding decompression of unrelated video frames.

Train the base first, then freeze the entire base and flow models for initial
temporal training:

```bash
flowsis-train-temporal \
  --dataset-path data/temporal-dataset \
  --base-model outputs/base/best \
  --output-dir outputs/temporal
```

If validation justifies mask-head adaptation, use the one-tenth-rate option
with mandatory still-image replay:

```bash
flowsis-train-temporal \
  --dataset-path data/temporal-dataset \
  --base-model outputs/base/best \
  --finetune-mask-head \
  --still-dataset-path data/segmentation-dataset
```

Preferred-track labels are stored but have weight 1 by default. A controlled
2× ablation uses `--preferred-track-weight 2`; it is not part of the initial
training recipe.

Frozen optical-flow inference can be cached persistently, on demand:

```bash
flowsis-train-temporal \
  --dataset-path data/temporal-dataset \
  --base-model outputs/base/best \
  --output-dir outputs/temporal \
  --flow-cache-dir data/flow-cache \
  --flow-cache-batch-size 2
```

Both training and validation reuse this cache. The batch-size option limits
the number of cache misses evaluated in one flow forward pass. Entries store
backward flow at the training image resolution and estimator output precision.
Keys include the actual ordered input tensors, so each stride, crop, resize,
and flipped orientation is computed separately; adjacent flows are not composed
to approximate larger strides. Model weights and execution precision distinguish
cache namespaces/entries. The cache remains usable with mask-head fine-tuning
because the flow estimator stays frozen. Recurrent logits and hidden states are
still warped online.

Caching is optional: full-resolution flows can consume substantial disk space,
and hashing, disk reads, and host/device transfers can outweigh inference savings
on slow storage. The first encounter with a pair computes and atomically saves
it; later encounters load it. Cache files can be removed to reclaim space.
Base-output caching is deferred because the current refiner also requires shared
pixel features and observation metadata, beyond mask logits.

Future sampling experiment: compare the current uniform-video random sampler
with nonoverlapping snippets partitioned within continuous annotated runs.
Randomize offsets each training epoch, shuffle snippets across videos, and keep
validation partitions fixed. Normalize each video's total contribution by its
snippet count so long videos do not receive more weight. Compare at equal compute
or supervised-frame budgets and measure discarded-tail coverage, long-sequence
accuracy, recovery, and temporal consistency before changing the default.
Disjoint sampling is not implemented yet.

Measure the complete detector, mask head, flow, tracking, recurrence, and
selection path rather than extrapolating from component timings:

```bash
flowsis-profile-temporal \
  --base-model outputs/base/best \
  --temporal-model outputs/temporal/temporal-best.pt \
  --video-source data/videos/20260901_191034.mp4
```
