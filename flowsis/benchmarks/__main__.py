from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-image external segmentation benchmarks."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare", help="Freeze existing splits and exact full-image masks."
    )
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--dataset-version", required=True)
    prepare.add_argument(
        "--split-by",
        choices=("sample", "session", "section"),
        default="session",
        help="Validate existing sample/video or session separation (default); section explicitly allows shared recordings with disjoint sequences/frames. Never reassigns splits.",
    )
    youtube_vis = commands.add_parser(
        "prepare-youtube-vis",
        help="Freeze labeled YouTube-VIS 2021 splits for benchmark training.",
    )
    youtube_vis.add_argument("--output", type=Path, required=True)
    for split in ("train", "validation", "test"):
        youtube_vis.add_argument(f"--{split}-json", type=Path, required=split != "test")
        youtube_vis.add_argument(
            f"--{split}-frames", type=Path, required=split != "test"
        )
    youtube_vis.add_argument(
        "--include-flowsis",
        action="store_true",
        help="Write a native FlowSIS training dataset alongside the benchmark snapshot.",
    )
    youtube_vis.add_argument(
        "--copy-frames",
        action="store_true",
        help="Copy the image files. The default uses hard links on the same filesystem.",
    )
    comparison = commands.add_parser(
        "compare", help="Compare completed runs with identical evaluation protocols."
    )
    comparison.add_argument("--runs", nargs="+", type=Path, required=True)
    comparison.add_argument("--split", default="test")
    comparison.add_argument("--output", type=Path, required=True)
    for name in (
        "predict",
        "calibrate",
        "evaluate",
        "select",
        "profile",
        "train",
        "export-yolo",
    ):
        command = commands.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        if name in ("predict", "evaluate", "profile"):
            command.add_argument(
                "--split", help="Defaults to validation; specify the actual split name."
            )
        if name in ("predict", "train"):
            command.add_argument("--resume", action="store_true")
        if name == "select":
            command.add_argument("--checkpoints", nargs="+", type=Path, required=True)
        if name == "profile":
            command.add_argument("--warmup", type=int, default=5)
            command.add_argument("--iterations", type=int, default=50)
        if name == "export-yolo":
            command.add_argument("--output", type=Path, required=True)
            command.add_argument("--max-polygon-pixel-error", type=float, default=0.0)
    args = parser.parse_args()
    if args.command == "compare":
        from .reporting import compare

        print(
            json.dumps(compare(args.runs, args.split, args.output)["summary"], indent=2)
        )
        return
    if args.command == "prepare":
        from .data import prepare_dataset

        prepare_dataset(
            args.source.resolve(),
            args.output.resolve(),
            args.dataset_version,
            split_by=args.split_by,
        )
        print(f"Prepared {args.output}")
        return
    if args.command == "prepare-youtube-vis":
        if (args.test_json is None) != (args.test_frames is None):
            youtube_vis.error(
                "--test-json and --test-frames must be supplied together."
            )
        for split in ("train", "validation", "test"):
            annotation = getattr(args, f"{split}_json")
            frames = getattr(args, f"{split}_frames")
            if annotation is None:
                continue
            if not annotation.is_file():
                youtube_vis.error(
                    f"--{split}-json requires a local ground-truth JSON file. "
                    f"File not found: {annotation}"
                )
            if not frames.is_dir():
                youtube_vis.error(
                    f"--{split}-frames requires the extracted frames directory. "
                    f"Directory not found: {frames}"
                )
        from .youtube_vis import prepare_youtube_vis

        prepare_youtube_vis(
            args.output.resolve(),
            (args.train_json, args.train_frames),
            (args.validation_json, args.validation_frames),
            (args.test_json, args.test_frames) if args.test_json else None,
            include_flowsis=args.include_flowsis,
            copy_frames=args.copy_frames,
        )
        print(f"Prepared {args.output}")
        return
    from .runner import (
        calibrate,
        evaluate,
        load_config,
        predict,
        profile,
        select_checkpoint,
    )

    config = load_config(args.config.resolve())
    split = getattr(args, "split", None) or config["splits"]["validation"]
    if args.command == "predict":
        print(predict(config, split, resume=args.resume))
    elif args.command == "calibrate":
        print(json.dumps(calibrate(config), indent=2))
    elif args.command == "evaluate":
        result = evaluate(config, split)
        print(
            json.dumps(
                {key: value for key, value in result.items() if key != "operating"},
                indent=2,
            )
        )
    elif args.command == "select":
        print(json.dumps(select_checkpoint(config, args.checkpoints), indent=2))
    elif args.command == "profile":
        print(
            json.dumps(profile(config, split, args.warmup, args.iterations), indent=2)
        )
    elif args.command == "train":
        from .training import train

        print(json.dumps(train(config, args.resume), indent=2))
    elif args.command == "export-yolo":
        from .data import BenchmarkDataset, export_yolo

        export_yolo(
            BenchmarkDataset(Path(config["dataset"])),
            args.output.resolve(),
            config["splits"]["train"],
            config["splits"]["validation"],
            args.max_polygon_pixel_error,
        )


if __name__ == "__main__":
    main()
