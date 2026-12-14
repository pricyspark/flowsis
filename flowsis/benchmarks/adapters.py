from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .contracts import Prediction, Segmenter


def names_in_order(names: dict | list | tuple) -> tuple[str, ...]:
    if isinstance(names, dict):
        indexed = {int(key): value for key, value in names.items()}
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError(
                "Model class IDs must be contiguous; supply model_labels explicitly."
            )
        return tuple(indexed[index] for index in range(len(indexed)))
    return tuple(names)


def tensor_prediction(
    boxes: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor, masks: torch.Tensor
) -> Prediction:
    return Prediction(
        boxes.detach().float().cpu().numpy(),
        labels.detach().long().cpu().numpy(),
        scores.detach().float().cpu().numpy(),
        masks.detach().bool().cpu().numpy(),
    )


def mask_boxes(masks: torch.Tensor) -> torch.Tensor:
    # torchvision's masks_to_boxes excludes the last pixel, whereas benchmark
    # boxes use exclusive upper bounds, consistent with COCO mask bounding boxes.
    boxes = masks.new_zeros((len(masks), 4), dtype=torch.float32)
    for index, mask in enumerate(masks):
        rows, cols = torch.where(mask)
        if len(rows):
            boxes[index] = torch.stack(
                (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1)
            )
    return boxes


def restore_masks(
    logits: torch.Tensor,
    pixel_size: tuple[int, int],
    valid_size: tuple[int, int],
    image: Image.Image,
    threshold: float,
) -> torch.Tensor:
    logits = F.interpolate(
        logits[None], size=pixel_size, mode="bilinear", align_corners=False
    )[0]
    logits = logits[:, : valid_size[0], : valid_size[1]]
    return (
        F.interpolate(
            logits[None],
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )[0].sigmoid()
        >= threshold
    )


class FlowSISAdapter:
    def __init__(
        self,
        source: str,
        device: str,
        cutoff: float,
        limit: int,
        mask_threshold: float,
        options: dict,
    ) -> None:
        from flowsis.base_checkpoint import load_base

        self.model = load_base(source, device=device, **options)
        self.label_names = self.model.label_names
        self.cutoff, self.limit, self.mask_threshold = cutoff, limit, mask_threshold

    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        outputs = self.model.infer(
            images, detection_threshold=self.cutoff, max_detections=self.limit
        )
        predictions = []
        for output in outputs:
            boxes = output.instances.boxes.clone()
            # Low-confidence D-FINE queries can have negative box extents.
            # Export those extents as zero area, retaining every mask and score
            # so invalid boxes do not silently remove mask false positives.
            boxes[:, 2:] = torch.maximum(boxes[:, 2:], boxes[:, :2])
            predictions.append(
                tensor_prediction(
                    boxes,
                    output.instances.labels,
                    output.instances.scores,
                    output.instances.mask_logits.sigmoid() >= self.mask_threshold,
                )
            )
        return predictions


class YoloAdapter:
    def __init__(
        self,
        source: str,
        device: str,
        cutoff: float,
        limit: int,
        mask_threshold: float,
        options: dict,
    ) -> None:
        from ultralytics import YOLO

        if mask_threshold != 0.5:
            raise ValueError(
                "Ultralytics native inference uses binary masks at threshold .5."
            )
        protected = {
            "conf",
            "max_det",
            "device",
            "classes",
            "save",
            "save_txt",
            "save_crop",
            "save_json",
            "stream",
            "retina_masks",
        }
        if protected & options.keys():
            raise ValueError(
                f"YOLO inference options override benchmark settings: {protected & options.keys()}"
            )
        self.model = YOLO(source, task="segment")
        self.label_names = names_in_order(self.model.names)
        self.options = {
            "device": device,
            "conf": cutoff,
            "max_det": limit,
            "retina_masks": True,
            "verbose": False,
            **options,
        }
        if self.options["retina_masks"] is not True:
            raise ValueError(
                "YOLO benchmarking requires retina_masks=True for original-image geometry."
            )

    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        outputs = self.model.predict(images, **self.options)
        result = []
        for image, output in zip(images, outputs, strict=True):
            if output.masks is None:
                if len(output.boxes):
                    raise ValueError("YOLO returned boxes without instance masks.")
                result.append(Prediction.empty(image.height, image.width))
            else:
                result.append(
                    tensor_prediction(
                        output.boxes.xyxy,
                        output.boxes.cls,
                        output.boxes.conf,
                        output.masks.data > 0.5,
                    )
                )
        return result


class DFineSegAdapter:
    def __init__(
        self,
        source: str,
        device: str,
        cutoff: float,
        limit: int,
        mask_threshold: float,
        options: dict,
    ) -> None:
        from dfine_seg import load_model
        from dfine_seg.api.ckpt import load_and_describe

        state, description = load_and_describe(source)
        del state
        if description["task"] != "segment":
            raise ValueError(
                "D-FINE-seg evaluation requires trained instance-segmentation weights."
            )

        self.model = load_model(
            source,
            task="segment",
            device=device,
            conf_thresh=cutoff,
            binarize_masks=True,
            mask_threshold=mask_threshold,
            **options,
        )
        self.label_names = names_in_order(self.model.names or {})

    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        # Its native ndarray loader expects BGR, unlike PIL / Transformers.
        # Native 0.8.2 accepts HWC/BHWC arrays, not lists. Individual calls also
        # support batches containing different original image sizes.
        outputs = [
            self.model(np.asarray(image)[..., ::-1].copy())[0] for image in images
        ]
        result = []
        for image, output in zip(images, outputs, strict=True):
            if not len(output["scores"]):
                result.append(Prediction.empty(image.height, image.width))
            else:
                result.append(
                    tensor_prediction(
                        output["boxes"],
                        output["labels"],
                        output["scores"],
                        output["masks"] > 0,
                    )
                )
        return result


class TorchvisionAdapter:
    def __init__(
        self,
        source: str,
        device: str,
        cutoff: float,
        limit: int,
        mask_threshold: float,
        options: dict,
    ) -> None:
        from torchvision.models.detection import maskrcnn_resnet50_fpn_v2

        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        self.label_names = tuple(checkpoint["label_names"])
        self.model = maskrcnn_resnet50_fpn_v2(
            weights=None,
            weights_backbone=None,
            num_classes=len(self.label_names) + 1,
            box_score_thresh=cutoff,
            box_detections_per_img=limit,
            **options,
        )
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(device).eval()
        self.device, self.mask_threshold = device, mask_threshold

    @torch.inference_mode()
    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        from torchvision.transforms.functional import pil_to_tensor

        outputs = self.model(
            [pil_to_tensor(image).to(self.device).float() / 255 for image in images]
        )
        return [
            tensor_prediction(
                output["boxes"],
                output["labels"] - 1,
                output["scores"],
                output["masks"][:, 0] >= self.mask_threshold,
            )
            for output in outputs
        ]


class TransformersAdapter:
    def __init__(
        self,
        source: str,
        device: str,
        cutoff: float,
        limit: int,
        mask_threshold: float,
        options: dict,
        *,
        backend: str,
    ) -> None:
        from transformers import (
            AutoImageProcessor,
            AutoModelForInstanceSegmentation,
            Mask2FormerForUniversalSegmentation,
        )

        processor_options = options.pop("processor", {})
        self.processor = AutoImageProcessor.from_pretrained(source, **processor_options)
        model_class = (
            Mask2FormerForUniversalSegmentation
            if backend == "mask2former"
            else AutoModelForInstanceSegmentation
        )
        self.model = model_class.from_pretrained(source, **options).to(device).eval()
        architectures = self.model.config.architectures or []
        if (
            backend == "rf-detr"
            and architectures
            and "RfDetrForInstanceSegmentation" not in architectures
        ):
            raise ValueError(
                "RF-DETR evaluation requires an instance-segmentation checkpoint, rather than a detection checkpoint with a new mask head."
            )
        self.label_names = names_in_order(self.model.config.id2label)
        self.device, self.backend = device, backend
        self.cutoff, self.limit, self.mask_threshold = cutoff, limit, mask_threshold

    @torch.inference_mode()
    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        result = []
        # Process independently: universal segmentation processors can pad images
        # of different shapes; removing that padding is essential before resizing.
        for image in images:
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            pixel_size = tuple(inputs.pixel_values.shape[-2:])
            valid_size = pixel_size
            if "pixel_mask" in inputs:
                valid = inputs.pixel_mask[0]
                valid_size = (int(valid.any(dim=1).sum()), int(valid.any(dim=0).sum()))
            if self.backend == "mask2former":
                logits = outputs.masks_queries_logits[0]
                probabilities = outputs.class_queries_logits[0].softmax(-1)[:, :-1]
                count = min(
                    outputs.class_queries_logits.shape[1], probabilities.numel()
                )
                scores, indices = probabilities.flatten().topk(count)
                labels = indices % probabilities.shape[-1]
                logits = logits[indices // probabilities.shape[-1]]
                # Native mask classification confidence includes mask quality.
                foreground = logits > 0
                scores = scores * (
                    (logits.sigmoid() * foreground).flatten(1).sum(1)
                    / foreground.flatten(1).sum(1).clamp_min(1)
                )
                masks = restore_masks(
                    logits, pixel_size, valid_size, image, self.mask_threshold
                )
                result.append(
                    tensor_prediction(mask_boxes(masks), labels, scores, masks)
                )
            else:
                probabilities = outputs.logits[0].sigmoid()
                scores, indices = probabilities.flatten().topk(
                    min(self.limit, probabilities.numel())
                )
                labels = indices % probabilities.shape[-1]
                queries = indices // probabilities.shape[-1]
                logits = outputs.pred_masks[0, queries]
                masks = restore_masks(
                    logits, pixel_size, valid_size, image, self.mask_threshold
                )
                center, size = outputs.pred_boxes[0, queries].split(2, dim=-1)
                boxes = torch.cat((center - size / 2, center + size / 2), dim=-1)
                scale_x = image.width * pixel_size[1] / valid_size[1]
                scale_y = image.height * pixel_size[0] / valid_size[0]
                boxes *= boxes.new_tensor((scale_x, scale_y, scale_x, scale_y))
                result.append(tensor_prediction(boxes, labels, scores, masks))
        return result


class MappedAdapter:
    def __init__(
        self,
        adapter: Segmenter,
        names: tuple[str, ...],
        model_labels: list[str] | None = None,
    ) -> None:
        native_names = (
            tuple(model_labels) if model_labels is not None else adapter.label_names
        )
        if len(native_names) != len(names) or set(native_names) != set(names):
            raise ValueError(
                f"Model vocabulary {native_names!r} differs from dataset {names!r}; fine-tune the model or explicitly declare model_labels in native class order."
            )
        self.mapping = np.array(
            [names.index(name) for name in native_names], dtype=np.int64
        )
        self.adapter, self.label_names = adapter, names

    def predict(self, images: list[Image.Image]) -> list[Prediction]:
        result = self.adapter.predict(images)
        for image, prediction in zip(images, result, strict=True):
            prediction.validate((image.height, image.width), len(self.mapping))
        return [
            Prediction(
                prediction.boxes,
                self.mapping[prediction.labels],
                prediction.scores,
                prediction.masks,
            )
            for prediction in result
        ]


BACKENDS = ("flowsis", "yolo", "dfine-seg", "maskrcnn", "mask2former", "rf-detr")


def load_adapter(
    config: dict,
    names: tuple[str, ...],
    cutoff: float,
    limit: int,
    mask_threshold: float,
) -> MappedAdapter:
    backend = config["backend"]
    options = dict(config.get("options", {}))
    if config["backend"] in ("mask2former", "rf-detr") and "revision" in options:
        options["processor"] = {
            "revision": options["revision"],
            **options.get("processor", {}),
        }
    arguments = (
        str(config["checkpoint"]),
        config.get("device", "cpu"),
        cutoff,
        limit,
        mask_threshold,
        options,
    )
    if backend in ("mask2former", "rf-detr"):
        adapter = TransformersAdapter(*arguments, backend=backend)
    else:
        classes = {
            "flowsis": FlowSISAdapter,
            "yolo": YoloAdapter,
            "dfine-seg": DFineSegAdapter,
            "maskrcnn": TorchvisionAdapter,
        }
        if backend not in classes:
            raise ValueError(f"Unknown backend {backend!r}; choose from {BACKENDS}.")
        adapter = classes[backend](*arguments)
    return MappedAdapter(adapter, names, config.get("model_labels"))
