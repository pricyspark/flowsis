# Segmentation benchmark decisions

The first experiment compares complete single-frame systems on identical source
samples. Shared full-image evaluation is the authority for reported scores and
checkpoint selection. Native FlowSIS inference remains usable independently.

| Decision | Benefit | Cost and consequence |
| --- | --- | --- |
| Freeze decoded full images and exact masks once | Every model sees the same source pixels, classes and splits; video decoding and later source edits cannot change an existing snapshot. | Uses additional disk space and preparation time. Full-image results differ from the existing crop-based FlowSIS evaluator and must be rerun for every model. |
| Preserve original masks for training and evaluation | Bitmap adapters retain holes, separate regions and independent instances without polygon conversion. | YOLO uses a restricted bitmap augmentation recipe; D-FINE-seg uses its native mask transforms. Normal resizing remains model-specific. Optional polygon export still audits conversion loss. |
| Reject ignored regions for the initial benchmark | Avoids inventing incompatible ignore semantics across frameworks. | Partially annotated samples require a future, explicit evaluation/training policy. COCO crowd annotations are not a substitute for arbitrary ignored pixels. |
| Use native losses and framework trainers where practical | Reduces model-porting errors and permits useful model-specific recipes. | This measures trained systems, including pretraining and optimization, rather than isolating architecture. Mask R-CNN uses an explicit PyTorch recipe; RF-DETR uses Transformers rather than Roboflow's recipe. Tune on validation and disclose those differences. |
| Select by shared validation mask AP | Prevents differing native metrics from choosing checkpoints inconsistently. | Adds a full-image validation pass each epoch, which can be expensive. Native model inference and postprocessing still differ and remain recorded model choices. |
| Calibrate confidence separately from AP | Each system receives the same opportunity to choose its operating point. | F1 optimization may not select the best threshold for union Dice or an application-specific cost. Keep the objective fixed across the comparison. |
| Keep a thin benchmark adapter | Avoids changing normal inference and preserves model-specific APIs behind one measurable prediction contract. | Adapters must be checked for label order, padding, mask thresholds and geometry; a shared interface alone does not guarantee equivalent behavior. |
| Retain compressed predictions | Metrics can be recomputed without another GPU inference run. | Many images produce many small files, and cache size grows with instance count. Keep RLE caches outside Git and remove them only after deciding whether future evaluation is needed. |
| Preserve native resume semantics | Distinguishes optimizer-state continuation from a weights-only restart. | D-FINE-seg currently rejects resume. YOLO resumes native EMA/optimizer state without guaranteeing identical trajectory replay. Restarting from weights is a new training run, requiring a new output directory and provenance. |

Classical baselines, modern real-time models, and controlled FlowSIS ablations
answer different questions. The snapshot and evaluator can be reused for component
ablations later. Temporal experiments will additionally need sequence-aware inputs
and a declared frame/history budget; they should not be silently folded into the
single-frame comparison.

The suite records training seeds and offers group bootstrap intervals for union
metrics. A small number of independent capture sessions limits uncertainty
estimation regardless of the number of extracted frames. Dataset provenance and
annotation quality remain part of the scientific claim.

Upstream integration references: [Ultralytics segmentation](https://docs.ultralytics.com/tasks/segment/),
[D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg),
[Transformers Mask2Former](https://huggingface.co/docs/transformers/model_doc/mask2former),
[Transformers RF-DETR](https://huggingface.co/docs/transformers/model_doc/rf_detr),
and [Torchvision Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn_v2.html).
