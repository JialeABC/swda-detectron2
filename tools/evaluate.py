import os
import sys
import json
import argparse
import time
import numpy as np
import torch

# ============================================================
# Project path
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

# ============================================================
# Detectron2
# ============================================================

from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import (
    DatasetCatalog,
    MetadataCatalog,
    build_detection_test_loader,
)
from detectron2.modeling import build_model
from detectron2.evaluation import COCOEvaluator
from detectron2.structures import Boxes, BoxMode, pairwise_iou
from detectron2.utils.logger import setup_logger

# ============================================================
# SWDA registration
# ============================================================

import faster_rcnn.data.register

from faster_rcnn.meta_archs.swda_rcnn import SWDARCNN
from faster_rcnn.backbones.fpn_da import build_resnet_fpn_da_backbone
from faster_rcnn.da_head.da_head import AlignmentHead
from faster_rcnn.da_head.da_roi_head import DAROIHeads

# Reuse SWDA configuration
from train_net import add_swdarcnn_config


# ============================================================
# Arguments
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="SWDA RGB-to-IR evaluation"
    )

    parser.add_argument(
        "--config-file",
        type=str,
        default="configs/swda_rgb2ir.yaml"
    )

    parser.add_argument(
        "--weights",
        type=str,
        default="./work_dirs/swda_rgb2ir/model_final.pth"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="ir_val"
    )

    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--iou-thres",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--nms-thres",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--ap-conf-thres",
        type=float,
        default=0.001
    )

    parser.add_argument(
        "--max-det",
        type=int,
        default=100
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./work_dirs/swda_evaluation"
    )

    return parser.parse_args()


# ============================================================
# Configuration
# ============================================================

def setup_cfg(args):

    cfg = get_cfg()

    add_swdarcnn_config(cfg)

    cfg.merge_from_file(args.config_file)

    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.DEVICE = args.device

    cfg.DATASETS.TEST = (args.dataset,)

    # Keep low-confidence predictions for COCO AP.
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.ap_conf_thres

    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = args.nms_thres

    cfg.TEST.DETECTIONS_PER_IMAGE = args.max_det

    cfg.DATALOADER.NUM_WORKERS = 0

    cfg.OUTPUT_DIR = args.output_dir

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    cfg.freeze()

    return cfg


# ============================================================
# Load ground truth
# ============================================================

def load_ground_truth(dataset_name):

    dataset_dicts = DatasetCatalog.get(dataset_name)

    gt_dict = {}

    total_gt = 0

    for record in dataset_dicts:

        image_id = record["image_id"]

        boxes = []
        classes = []
        crowd_boxes = []
        crowd_classes = []

        for ann in record.get("annotations", []):

            bbox = BoxMode.convert(
                ann["bbox"],
                ann["bbox_mode"],
                BoxMode.XYXY_ABS
            )

            if ann.get("iscrowd", 0) == 1:

                crowd_boxes.append(bbox)
                crowd_classes.append(ann["category_id"])

                continue

            boxes.append(bbox)
            classes.append(ann["category_id"])

        gt_dict[image_id] = {
            "boxes": torch.as_tensor(
                boxes,
                dtype=torch.float32
            ).reshape(-1, 4),

            "classes": torch.as_tensor(
                classes,
                dtype=torch.int64
            ),

            "crowd_boxes": torch.as_tensor(
                crowd_boxes,
                dtype=torch.float32
            ).reshape(-1, 4),

            "crowd_classes": torch.as_tensor(
                crowd_classes,
                dtype=torch.int64
            )
        }

        total_gt += len(boxes)

    return gt_dict, total_gt


# ============================================================
# Prediction matching
# ============================================================

def match_predictions(
    pred_boxes,
    pred_scores,
    pred_classes,
    gt_boxes,
    gt_classes,
    crowd_boxes,
    crowd_classes,
    iou_threshold
):

    num_pred = len(pred_boxes)
    num_gt = len(gt_boxes)

    order = torch.argsort(
        pred_scores,
        descending=True
    )

    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]
    pred_classes = pred_classes[order]

    matched_gt = set()

    results = []

    if num_pred == 0:
        return results

    if num_gt > 0:

        iou_matrix = pairwise_iou(
            Boxes(pred_boxes),
            Boxes(gt_boxes)
        )

    else:

        iou_matrix = torch.zeros(
            (num_pred, 0)
        )

    for i in range(num_pred):

        score = float(pred_scores[i])

        pred_class = int(pred_classes[i])

        best_iou = 0.0
        best_gt = -1

        # Match prediction with unmatched GT of the same class.
        for j in range(num_gt):

            if j in matched_gt:
                continue

            if pred_class != int(gt_classes[j]):
                continue

            current_iou = float(iou_matrix[i, j])

            if current_iou > best_iou:

                best_iou = current_iou
                best_gt = j

        if best_gt >= 0 and best_iou >= iou_threshold:

            matched_gt.add(best_gt)

            results.append({
                "score": score,
                "tp": 1,
                "fp": 0,
                "iou": best_iou
            })

        else:

            # Ignore detections sufficiently covered by
            # same-class crowd regions.

            ignore = False

            if len(crowd_boxes) > 0:

                box = pred_boxes[i]

                pred_area = (
                    (box[2] - box[0]).clamp(min=0)
                    * (box[3] - box[1]).clamp(min=0)
                )

                for k in range(len(crowd_boxes)):

                    if pred_class != int(crowd_classes[k]):
                        continue

                    crowd = crowd_boxes[k]

                    lt = torch.maximum(
                        box[:2], crowd[:2]
                    )

                    rb = torch.minimum(
                        box[2:], crowd[2:]
                    )

                    wh = (rb - lt).clamp(min=0)

                    intersection = wh[0] * wh[1]

                    ioa = float(
                        intersection / (pred_area + 1e-12)
                    )

                    if ioa >= iou_threshold:

                        ignore = True
                        break

            if not ignore:

                results.append({
                    "score": score,
                    "tp": 0,
                    "fp": 1,
                    "iou": 0.0
                })

    return results


# ============================================================
# Precision / Recall / F1 / Mean IoU
# ============================================================

def calculate_metrics(
    all_matches,
    total_gt,
    conf_threshold
):

    selected = [
        item for item in all_matches
        if item["score"] >= conf_threshold
    ]

    tp = sum(item["tp"] for item in selected)
    fp = sum(item["fp"] for item in selected)

    fn = max(total_gt - tp, 0)

    precision = tp / max(tp + fp, 1)

    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )

    matched_ious = [
        item["iou"]
        for item in selected
        if item["tp"] == 1
    ]

    mean_iou = (
        float(np.mean(matched_ious))
        if matched_ious else None
    )

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "Mean_IoU": mean_iou
    }


# ============================================================
# Best F1 operating point
# ============================================================

def calculate_best_f1(all_matches, total_gt):

    if not all_matches:

        return {
            "Best_F1": 0.0,
            "Best_Precision": 0.0,
            "Best_Recall": 0.0,
            "Best_Confidence": None
        }

    sorted_matches = sorted(
        all_matches,
        key=lambda x: x["score"],
        reverse=True
    )

    scores = np.asarray(
        [item["score"] for item in sorted_matches]
    )

    tp = np.asarray(
        [item["tp"] for item in sorted_matches]
    )

    fp = np.asarray(
        [item["fp"] for item in sorted_matches]
    )

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp,
        1e-12
    )

    recall = cumulative_tp / max(total_gt, 1)

    f1 = (
        2 * precision * recall
        / np.maximum(precision + recall, 1e-12)
    )

    # Evaluate only complete groups of equal confidence.
    valid_indices = np.flatnonzero(
        np.r_[scores[:-1] != scores[1:], True]
    )

    best_index = valid_indices[
        np.argmax(f1[valid_indices])
    ]

    return {
        "Best_F1": float(f1[best_index]),
        "Best_Precision": float(precision[best_index]),
        "Best_Recall": float(recall[best_index]),
        "Best_Confidence": float(scores[best_index])
    }


# ============================================================
# Main evaluation
# ============================================================

def evaluate(args):

    setup_logger()

    if not os.path.isfile(args.weights):

        raise FileNotFoundError(
            "Model weights not found: {}".format(args.weights)
        )

    if args.ap_conf_thres > args.conf_thres:

        raise ValueError(
            "ap-conf-thres must not exceed conf-thres."
        )

    cfg = setup_cfg(args)

    print("\n" + "=" * 65)
    print("SWDA RGB-to-IR Evaluation")
    print("=" * 65)

    print("Config          :", args.config_file)
    print("Weights         :", args.weights)
    print("Dataset         :", args.dataset)
    print("Device          :", args.device)
    print("Confidence      :", args.conf_thres)
    print("Matching IoU    :", args.iou_thres)
    print("NMS threshold   :", args.nms_thres)
    print("AP confidence   :", args.ap_conf_thres)
    print("Max detections  :", args.max_det)

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(cfg)

    DetectionCheckpointer(model).load(
        cfg.MODEL.WEIGHTS
    )

    model.eval()

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    gt_dict, total_gt = load_ground_truth(
        args.dataset
    )

    data_loader = build_detection_test_loader(
        cfg,
        args.dataset
    )

    metadata = MetadataCatalog.get(args.dataset)

    print("Images          :", len(gt_dict))
    print("GT objects      :", total_gt)

    print(
        "Classes         :",
        metadata.get("thing_classes", [])
    )

    # --------------------------------------------------------
    # COCO evaluator
    # Compatible with old Detectron2 API
    # --------------------------------------------------------

    try:

        evaluator = COCOEvaluator(
            args.dataset,
            tasks=("bbox",),
            distributed=False,
            output_dir=args.output_dir
        )

    except TypeError:

        evaluator = COCOEvaluator(
            args.dataset,
            cfg,
            False,
            args.output_dir
        )

    evaluator.reset()

    all_matches = []

    total_images = 0
    total_inference_time = 0.0

    use_cuda = args.device.startswith("cuda")

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    print("\nStarting evaluation...\n")

    with torch.no_grad():

        for inputs in data_loader:

            if use_cuda:
                torch.cuda.synchronize()

            start_time = time.perf_counter()

            outputs = model(inputs)

            if use_cuda:
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start_time

            total_inference_time += elapsed

            # COCO mAP calculation
            evaluator.process(inputs, outputs)

            # Custom P/R/F1/IoU calculation
            for input_item, output_item in zip(
                inputs, outputs
            ):

                image_id = input_item["image_id"]

                instances = output_item[
                    "instances"
                ].to("cpu")

                pred_boxes = instances.pred_boxes.tensor

                pred_scores = instances.scores

                pred_classes = instances.pred_classes

                gt = gt_dict[image_id]

                matches = match_predictions(
                    pred_boxes,
                    pred_scores,
                    pred_classes,
                    gt["boxes"],
                    gt["classes"],
                    gt["crowd_boxes"],
                    gt["crowd_classes"],
                    args.iou_thres
                )

                all_matches.extend(matches)

                total_images += 1

                if total_images % 100 == 0:

                    print(
                        "Evaluated: {}/{}".format(
                            total_images,
                            len(gt_dict)
                        )
                    )

    # --------------------------------------------------------
    # COCO metrics
    # --------------------------------------------------------

    coco_results = evaluator.evaluate()

    bbox_results = coco_results.get("bbox", {})

    map50 = float(bbox_results.get("AP50", float("nan")))
    map75 = float(bbox_results.get("AP75", float("nan")))
    map5095 = float(bbox_results.get("AP", float("nan")))

    # --------------------------------------------------------
    # Custom metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        all_matches,
        total_gt,
        args.conf_thres
    )

    best_metrics = calculate_best_f1(
        all_matches,
        total_gt
    )

    fps = total_images / max(
        total_inference_time, 1e-12
    )

    latency = (
        total_inference_time
        / max(total_images, 1)
        * 1000
    )

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    results = {

        "Method": "SWDA",

        "Dataset": args.dataset,

        "Weights": args.weights,

        "Images": total_images,

        "GT_Objects": total_gt,

        "Confidence_Threshold": args.conf_thres,

        "IoU_Threshold": args.iou_thres,

        "NMS_Threshold": args.nms_thres,

        "AP_Confidence_Threshold": args.ap_conf_thres,

        "Max_Detections": args.max_det,

        "TP": metrics["TP"],

        "FP": metrics["FP"],

        "FN": metrics["FN"],

        "Precision": metrics["Precision"] * 100,

        "Recall": metrics["Recall"] * 100,

        "F1": metrics["F1"] * 100,

        "mAP50": map50,

        "mAP75": map75,

        "mAP50-95": map5095,

        "Mean_IoU": (
            metrics["Mean_IoU"] * 100
            if metrics["Mean_IoU"] is not None
            else None
        ),

        "Best_Precision": (
            best_metrics["Best_Precision"] * 100
        ),

        "Best_Recall": (
            best_metrics["Best_Recall"] * 100
        ),

        "Best_F1": (
            best_metrics["Best_F1"] * 100
        ),

        "Best_Confidence": (
            best_metrics["Best_Confidence"]
        ),

        "FPS": fps,

        "Latency_ms": latency
    }

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    for key, value in results.items():

        if isinstance(value, float):

            print("{:<26}: {:.4f}".format(key, value))

        else:

            print("{:<26}: {}".format(key, value))

    print("=" * 65)

    # --------------------------------------------------------
    # Save JSON
    # --------------------------------------------------------

    json_path = os.path.join(
        args.output_dir,
        "evaluation_results.json"
    )

    # Convert undefined COCO metrics to JSON null.
    for key, value in results.items():

        if isinstance(value, float) and not np.isfinite(value):

            results[key] = None

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    # --------------------------------------------------------
    # Save TXT
    # --------------------------------------------------------

    txt_path = os.path.join(
        args.output_dir,
        "evaluation_results.txt"
    )

    with open(
        txt_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("SWDA Evaluation Results\n")
        f.write("=" * 65 + "\n")

        for key, value in results.items():

            if isinstance(value, float):

                f.write(
                    "{:<26}: {:.4f}\n".format(
                        key, value
                    )
                )

            else:

                f.write(
                    "{:<26}: {}\n".format(
                        key, value
                    )
                )

    print("\nResults saved to:")
    print(json_path)
    print(txt_path)

    return results


if __name__ == "__main__":

    args = parse_args()

    evaluate(args)