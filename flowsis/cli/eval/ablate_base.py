from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import cast

import torch
from datasets import Dataset

from flowsis.artifacts import atomic_write_text
from flowsis.base_checkpoint import load_base
from flowsis.cli.common import dataset_from_args, ensure_split_exists
from flowsis.cli.eval.evaluate_base import evaluate_model
from flowsis.cli.train.train_base import (
    build_dataloader,
    build_dataset,
    load_label_names,
)
from flowsis.utils import get_device, set_seed

CONDITIONS = ("baseline", "oracle_text", "no_text", "no_box_prior", "stride8")
STRONGER_BOX_PRIOR = "stronger_box_prior"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run set-mask interventions and optionally score a trained query-local head."
        )
    )
    parser.add_argument("--model-path", type=Path, default=Path("outputs/base/final"))
    parser.add_argument("--query-local-model-path", type=Path)
    parser.add_argument("--dataset-path", default="data/segmentation-dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=(*CONDITIONS, STRONGER_BOX_PRIOR),
        default=CONDITIONS,
    )
    parser.add_argument(
        "--box-prior-multiplier",
        type=float,
        default=4.0,
        help="Multiply the saved box-prior strength in the stronger_box_prior arm.",
    )
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument(
        "--multi-tool-only",
        action="store_true",
        help="Select images with at least two annotated instances.",
    )
    cohort.add_argument(
        "--single-tool-only",
        action="store_true",
        help="Select images with exactly one annotated instance.",
    )
    parser.add_argument(
        "--output-path", type=Path, default=Path("outputs/base-ablation.json")
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--detection-threshold", type=float)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--overlap-iou-threshold", type=float, default=0.0)
    parser.add_argument("--instance-diagnostics", action="store_true")
    parser.set_defaults(oracle_target_text=False)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--device")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--detector-amp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.box_prior_multiplier) or args.box_prior_multiplier <= 1:
        parser.error("--box-prior-multiplier must be finite and greater than 1.")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    model = load_base(
        args.model_path,
        device=device,
        use_amp=args.amp,
        detector_amp=args.detector_amp,
    )
    if STRONGER_BOX_PRIOR in args.conditions and not model.head.use_box_prior:
        raise SystemExit(
            "The stronger_box_prior arm requires a checkpoint with a box prior."
        )
    dataset = dataset_from_args(args)
    ensure_split_exists(dataset, args.split, role="evaluation")
    split = cast(Dataset, dataset[args.split])
    if args.single_tool_only or args.multi_tool_only:
        counts = [len(objects or ()) for objects in split["objects"]]
        split = split.select(
            [
                index
                for index, count in enumerate(counts)
                if (count >= 2 if args.multi_tool_only else count == 1)
            ]
        )
        if not len(split):
            raise SystemExit(
                f"No images in the requested cohort of split {args.split!r}."
            )
    if args.max_images is not None:
        split = split.select(range(min(args.max_images, len(split))))
    if args.query_local_model_path is not None:
        if model.head.query_local_projection is not None:
            raise SystemExit(
                "--model-path must be the base head without query-local features."
            )
        if model.label_names != load_label_names(split):
            raise SystemExit(
                "The evaluation dataset and baseline checkpoint class orders differ."
            )
        if args.detection_threshold is None:
            args.detection_threshold = model.detection_threshold
        args.instance_diagnostics = True
    data_args = argparse.Namespace(
        image_size=model.detector.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
    )
    loader = build_dataloader(
        build_dataset(split, data_args, training=False), data_args, training=False
    )
    original_conditioning = model.head.query_text_fusion.conditioning
    original_box_prior = model.head.use_box_prior
    original_max_strength = model.head.box_prior_max_strength
    original_detail = model.head.pixel_decoder.use_detail_features
    results = {}
    for condition in args.conditions:
        model.head.query_text_fusion.conditioning = original_conditioning
        model.head.use_box_prior = original_box_prior
        model.head.box_prior_max_strength = original_max_strength
        model.head.pixel_decoder.use_detail_features = original_detail
        args.oracle_target_text = condition == "oracle_text"
        if condition == "no_text":
            model.head.query_text_fusion.conditioning = "none"
        elif condition == "no_box_prior":
            model.head.use_box_prior = False
        elif condition == STRONGER_BOX_PRIOR:
            model.head.box_prior_max_strength *= args.box_prior_multiplier
        elif condition == "stride8":
            model.head.pixel_decoder.use_detail_features = False
        results[condition] = evaluate_model(model, loader, args)
        results[condition]["box_prior_strength"] = model.head.box_prior_strength.item()
    if args.query_local_model_path is not None:
        label_names = model.label_names
        del model
        local_model = load_base(
            args.query_local_model_path,
            device=device,
            use_amp=args.amp,
            detector_amp=args.detector_amp,
        )
        if local_model.head.query_local_projection is None:
            raise SystemExit("--query-local-model-path must have query-local features.")
        if (
            local_model.label_names != label_names
            or local_model.detector.image_size != data_args.image_size
        ):
            raise SystemExit(
                "Both checkpoints must share class order and input resolution."
            )
        args.oracle_target_text = False
        results["query_local"] = evaluate_model(local_model, loader, args)
        results["query_local"][
            "box_prior_strength"
        ] = local_model.head.box_prior_strength.item()
    output = {
        "comparison_type": "same_checkpoint_intervention",
        "multi_tool_only": args.multi_tool_only,
        "single_tool_only": args.single_tool_only,
        "warning": "Retraining is required for causal architectural comparisons.",
        "conditions": results,
    }
    if args.query_local_model_path is not None:
        output.update(
            comparison_type="trained_head_with_same_checkpoint_controls",
            warning="The stronger box prior is an inference intervention.",
            model_path=str(args.model_path),
            query_local_model_path=str(args.query_local_model_path),
            dataset_path=args.dataset_path,
            split=args.split,
            dataset_fingerprint=split._fingerprint,
            detection_threshold=args.detection_threshold,
            mask_threshold=args.mask_threshold,
        )
    text = json.dumps(output, indent=2, sort_keys=True) + "\n"
    print(text, end="")
    atomic_write_text(args.output_path, text)


if __name__ == "__main__":
    main()
