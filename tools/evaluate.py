#python tools/evaluate.py --mode metrics  计算指标#
#python tools/evaluate.py --mode visualize --vis-max-images 100 --vis-conf 0.25 --vis-seed 42可视化#
import argparse
import json
from pathlib import Path

import numpy as np


# ==========================================================
# 1. Configuration
# ==========================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "tools" else SCRIPT_DIR

import sys
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
WORK_DIR = PROJECT_ROOT / "work_dirs" / "swda_rgb2ir"
WEIGHTS = WORK_DIR / "model_final.pth"
CONFIG_FILE = PROJECT_ROOT / "configs" / "swda_rgb2ir.yaml"
OUTPUT_DIR = WORK_DIR / "evaluation_final"

DATASET_NAME = "ir_val"
GT_JSON = Path(
    "D:/Deeplearning_code/yolov8/OSSA/dataset/annotations/ir_val.json"
)
PRED_JSON = OUTPUT_DIR / "predictions.json"

SCORE_THRESHOLD = 0.001
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
RPN_NMS_THRESHOLD = 0.7
RCNN_NMS_THRESHOLD = 0.5
MAX_DETECTIONS = 300

VISUALIZE = True

VIS_MAX_IMAGES = 100

VIS_CONF_THRESHOLD = 0.25

DRAW_GT = True

RANDOM_SEED = 42


# ==========================================================
# 2. Inference (Detectron2 environment)
# ==========================================================
def run_inference():
    import torch
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import (
        MetadataCatalog, build_detection_test_loader
    )
    from train_net import add_swdarcnn_config
    import faster_rcnn.data.register
    from faster_rcnn.meta_archs.swda_rcnn import SWDARCNN
    from faster_rcnn.backbones.fpn_da import build_resnet_fpn_da_backbone
    from faster_rcnn.da_head.da_head import AlignmentHead
    from faster_rcnn.da_head.da_roi_head import DAROIHeads

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    for path in (WEIGHTS, CONFIG_FILE, GT_JSON):
        if not path.is_file():
            raise FileNotFoundError(path)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = get_cfg()
    add_swdarcnn_config(cfg)
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.defrost()
    cfg.MODEL.DEVICE = "cuda"
    cfg.DATASETS.TEST = (DATASET_NAME,)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.OUTPUT_DIR = str(OUTPUT_DIR)

    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESHOLD
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = RCNN_NMS_THRESHOLD
    cfg.MODEL.RPN.NMS_THRESH = RPN_NMS_THRESHOLD
    cfg.TEST.DETECTIONS_PER_IMAGE = MAX_DETECTIONS

    # Load SWDA checkpoint separately after constructing the model.
    cfg.freeze()

    print("Backbone:", cfg.MODEL.BACKBONE.NAME)
    print("Original weights:", cfg.MODEL.WEIGHTS)
    print("Evaluation weights:", WEIGHTS)

    model = build_model(cfg)
    DetectionCheckpointer(model).load(str(WEIGHTS))
    model.eval()

    loader = build_detection_test_loader(cfg, DATASET_NAME)
    metadata = MetadataCatalog.get(DATASET_NAME)
    category_map = {
        v: k for k, v in
        metadata.thing_dataset_id_to_contiguous_id.items()
    }

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt_reference = json.load(f)
    gt_images = {int(im["id"]): im for im in gt_reference["images"]}
    predictions = []
    processed_ids = []

    with torch.no_grad():
        for inputs in loader:
            outputs = model(inputs)

            for item, output in zip(inputs, outputs):
                image_id = int(item["image_id"])
                processed_ids.append(image_id)
                ref = gt_images[image_id]
                if (int(item["width"]), int(item["height"])) != (
                    int(ref["width"]), int(ref["height"])
                ):
                    raise RuntimeError(f"Image size mismatch for image_id={image_id}")
                if Path(item["file_name"]).name != Path(ref["file_name"]).name:
                    raise RuntimeError(f"Image filename mismatch for image_id={image_id}")

                instances = output["instances"].to("cpu")
                boxes = instances.pred_boxes.tensor.numpy()
                scores = instances.scores.numpy()
                labels = instances.pred_classes.numpy()

                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = map(float, box)
                    predictions.append({
                        "image_id": image_id,
                        "category_id": int(category_map[int(label)]),
                        "bbox": [x1, y1, x2-x1, y2-y1],
                        "score": float(score)
                    })

                if len(processed_ids) % 500 == 0:
                    print(f"Inference: {len(processed_ids)} images")

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    expected_ids = {int(im["id"]) for im in gt["images"]}
    if (set(processed_ids) != expected_ids
            or len(processed_ids) != len(expected_ids)):
        raise RuntimeError("Validation image IDs do not match GT.")

    payload = {
        "image_ids": processed_ids,
        "predictions": predictions,
        "score_threshold": SCORE_THRESHOLD,
        "max_detections": MAX_DETECTIONS
    }

    with PRED_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, allow_nan=False)

    print("Images:", len(processed_ids))
    print("Predictions saved:", PRED_JSON)


# ==========================================================
# 3. Convert COCO data to MMDetection eval_map format
# ==========================================================
def prepare_eval_data():
    from collections import defaultdict

    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)

    with PRED_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    image_ids = [int(im["id"]) for im in gt["images"]]
    if (set(payload["image_ids"]) != set(image_ids)
            or len(payload["image_ids"]) != len(image_ids)):
        raise RuntimeError("Saved predictions do not cover the validation set.")

    if (payload["score_threshold"] != SCORE_THRESHOLD
            or payload["max_detections"] != MAX_DETECTIONS):
        raise RuntimeError("Saved inference settings do not match configuration.")

    categories = gt["categories"]
    if len(categories) != 1 or categories[0]["name"].lower() != "vehicle":
        raise ValueError("Expected a single vehicle category.")

    category_id = int(categories[0]["id"])
    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)

    def xywh_to_xyxy(box):
        x, y, w, h = map(float, box)
        return [x, y, x+w, y+h]

    for ann in gt["annotations"]:
        if int(ann["category_id"]) != category_id:
            raise ValueError("Unexpected GT category.")
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            raise ValueError(
                "Ignored/crowd GT found. Verify LabelMe conversion "
                "before comparing with the DINOv2 evaluation."
            )
        box = xywh_to_xyxy(ann["bbox"])
        if box[2] > box[0] and box[3] > box[1]:
            gt_by_image[int(ann["image_id"])].append(box)

    for pred in payload["predictions"]:
        if int(pred["category_id"]) != category_id:
            raise ValueError("Unexpected prediction category.")
        box = xywh_to_xyxy(pred["bbox"])
        pred_by_image[int(pred["image_id"])].append(
            box + [float(pred["score"])]
        )

    det_results = []
    annotations = []

    for image_id in image_ids:
        boxes = np.asarray(
            gt_by_image[image_id], dtype=np.float32
        ).reshape(-1, 4)

        detections = np.asarray(
            pred_by_image[image_id], dtype=np.float32
        ).reshape(-1, 5)

        det_results.append([detections])
        annotations.append({
            "bboxes": boxes,
            "labels": np.zeros(len(boxes), dtype=np.int64)
        })

    return det_results, annotations


# ==========================================================
# 4. Same metric calculation as DINOv2 do_evaluate()
# ==========================================================
def run_metrics():
    """
    Compute metrics directly from COCO GT + predictions.json.
    No MMDetection dependency is required.

    AP uses continuous area under the interpolated precision-recall curve,
    matching the common VOC-style eval_map convention.
    """
    from collections import defaultdict

    det_results, annotations = prepare_eval_data()

    # Recover the COCO image order and category ID.
    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)
    with PRED_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    image_ids = [int(im["id"]) for im in gt["images"]]
    category_id = int(gt["categories"][0]["id"])

    gt_by_image = {
        image_id: annotations[i]["bboxes"]
        for i, image_id in enumerate(image_ids)
    }
    pred_by_image = defaultdict(list)
    for pred in payload["predictions"]:
        if int(pred["category_id"]) != category_id:
            raise ValueError("Unexpected prediction category.")
        x, y, w, h = map(float, pred["bbox"])
        pred_by_image[int(pred["image_id"])].append(
            ([x, y, x + w, y + h], float(pred["score"]))
        )

    total_gt = sum(len(boxes) for boxes in gt_by_image.values())

    def box_iou_one_to_many(box, boxes):
        if len(boxes) == 0:
            return np.zeros((0,), dtype=np.float64)
        box = np.asarray(box, dtype=np.float64)
        boxes = np.asarray(boxes, dtype=np.float64)
        lt = np.maximum(box[:2], boxes[:, :2])
        rb = np.minimum(box[2:], boxes[:, 2:])
        wh = np.maximum(rb - lt, 0.0)
        inter = wh[:, 0] * wh[:, 1]
        area1 = max((box[2] - box[0]) * (box[3] - box[1]), 0.0)
        area2 = np.maximum(
            (boxes[:, 2] - boxes[:, 0]) *
            (boxes[:, 3] - boxes[:, 1]), 0.0
        )
        return inter / np.maximum(area1 + area2 - inter, 1e-12)

    # Flatten all detections and sort globally by confidence.
    all_dets = []
    for image_id in image_ids:
        for box, score in pred_by_image[image_id]:
            all_dets.append((score, image_id, box))
    all_dets.sort(key=lambda x: x[0], reverse=True)

    def evaluate_at_iou(iou_thr, conf_floor=None, return_matches=False):
        matched = {image_id: set() for image_id in image_ids}
        tp_flags = []
        fp_flags = []
        matched_ious = []
        used_dets = []

        for score, image_id, box in all_dets:
            if conf_floor is not None and score < conf_floor:
                continue

            gt_boxes = gt_by_image[image_id]
            ious = box_iou_one_to_many(box, gt_boxes)

            if len(ious):
                # Highest-IoU ground truth first, as in standard eval_map.
                order = np.argsort(-ious, kind="stable")
                chosen = None
                for gt_idx in order:
                    if ious[gt_idx] >= iou_thr:
                        chosen = int(gt_idx)
                        break
                if chosen is not None and chosen not in matched[image_id]:
                    matched[image_id].add(chosen)
                    tp_flags.append(1)
                    fp_flags.append(0)
                    matched_ious.append(float(ious[chosen]))
                    used_dets.append((score, image_id, box, 1))
                    continue

            tp_flags.append(0)
            fp_flags.append(1)
            used_dets.append((score, image_id, box, 0))

        if not tp_flags:
            precision = recall = ap = 0.0
            tp = fp = 0
            fn = total_gt
        else:
            tp_cum = np.cumsum(np.asarray(tp_flags, dtype=np.float64))
            fp_cum = np.cumsum(np.asarray(fp_flags, dtype=np.float64))
            precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
            recall_curve = tp_cum / max(total_gt, 1)
            precision = float(precision_curve[-1])
            recall = float(recall_curve[-1])
            tp = int(tp_cum[-1])
            fp = int(fp_cum[-1])
            fn = max(total_gt - tp, 0)

            # VOC-style continuous AP: precision envelope integration.
            mrec = np.concatenate(([0.0], recall_curve, [1.0]))
            mpre = np.concatenate(([0.0], precision_curve, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            change = np.where(mrec[1:] != mrec[:-1])[0]
            ap = float(np.sum(
                (mrec[change + 1] - mrec[change]) * mpre[change + 1]
            ))

        if return_matches:
            mean_iou = (
                float(np.mean(matched_ious)) if matched_ious else None
            )
            return {
                "precision": precision,
                "recall": recall,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "mean_iou": mean_iou
            }
        return ap

    # Fixed operating point for Precision / Recall / F1 / Mean IoU.
    pr = evaluate_at_iou(
        IOU_THRESHOLD,
        conf_floor=CONF_THRESHOLD,
        return_matches=True
    )
    precision = pr["precision"]
    recall = pr["recall"]
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # AP uses all predictions from the low-score inference output.
    map50 = evaluate_at_iou(0.50)
    map75 = evaluate_at_iou(0.75)
    ap_list = [
        evaluate_at_iou(float(iou))
        for iou in np.arange(0.50, 0.951, 0.05)
    ]
    map5095 = float(np.mean(ap_list))

    results = {
        "Method": "SWDA",
        "Images": len(annotations),
        "Confidence": CONF_THRESHOLD,
        "MatchingIoU": IOU_THRESHOLD,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "mAP50": float(map50),
        "mAP75": float(map75),
        "mAP50_95": map5095,
        "Mean_IoU": pr["mean_iou"],
        "TP": pr["tp"],
        "FP": pr["fp"],
        "FN": pr["fn"]
    }

    print("\n========== IR validation results ==========")
    print("Images:       {}".format(len(annotations)))
    print("Confidence:   {:.2f}".format(CONF_THRESHOLD))
    print("Precision:    {:.4f}".format(precision))
    print("Recall:       {:.4f}".format(recall))
    print("mAP@0.5:      {:.4f}".format(map50))
    print("mAP@0.75:     {:.4f}".format(map75))
    print("mAP@0.5:0.95: {:.4f}".format(map5095))
    print("F1:           {:.4f}".format(f1))
    print("Mean IoU:     {}".format(
        "{:.4f}".format(pr["mean_iou"])
        if pr["mean_iou"] is not None else "N/A"
    ))
    print("TP: {} | FP: {} | FN: {}".format(
        pr["tp"], pr["fp"], pr["fn"]
    ))

    print("\n========== Paper results (%) ==========")
    for key in (
        "Precision", "Recall", "F1", "mAP50",
        "mAP75", "mAP50_95", "Mean_IoU"
    ):
        value = results[key]
        print("{:<12}: {}".format(
            key,
            "{:.2f}%".format(value * 100) if value is not None else "N/A"
        ))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / "evaluation_results.json"
    with result_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, allow_nan=False)

    print("\nResults saved:", result_path)


# ==========================================================
# 5. Entry point
# ==========================================================

# ==========================================================
# Detection visualization (no model inference required)
# ==========================================================
def run_visualization(max_images=VIS_MAX_IMAGES,
                      conf=VIS_CONF_THRESHOLD, seed=RANDOM_SEED,
                      selection="random", draw_gt=DRAW_GT):
    import random
    from collections import defaultdict
    import cv2

    image_root = GT_JSON.parent.parent / "ir_val"
    with GT_JSON.open("r", encoding="utf-8") as f:
        gt = json.load(f)
    with PRED_JSON.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    images = gt["images"]
    ids = {int(im["id"]) for im in images}
    if set(payload["image_ids"]) != ids:
        raise RuntimeError("Prediction image IDs do not match GT.")

    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)
    for ann in gt["annotations"]:
        gt_by_image[int(ann["image_id"])].append(ann)
    for pred in payload["predictions"]:
        if pred["score"] >= conf:
            pred_by_image[int(pred["image_id"])].append(pred)

    if selection == "dense":
        selected = sorted(
            images,
            key=lambda im: len(pred_by_image[int(im["id"])]),
            reverse=True
        )[:max_images]
    else:
        selected = random.Random(seed).sample(
            images, min(max_images, len(images))
        )

    save_dir = OUTPUT_DIR / "visualizations" / (
        f"{selection}_conf_{conf:g}"
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    category_names = {int(c["id"]): c["name"] for c in gt["categories"]}
    saved = 0

    for im in selected:
        image_id = int(im["id"])
        path = image_root / im["file_name"]
        if not path.is_file():
            print("Missing image:", path)
            continue
        image = cv2.imdecode(
            np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if image is None:
            print("Cannot decode:", path)
            continue

        h, w = image.shape[:2]
        sx = w / float(im.get("width", w))
        sy = h / float(im.get("height", h))
        thickness = max(1, round(min(h, w) / 400))
        font_scale = max(0.4, thickness * 0.3)

        def coords(box):
            x, y, bw, bh = box
            return (
                int(np.clip(round(x*sx), 0, w-1)),
                int(np.clip(round(y*sy), 0, h-1)),
                int(np.clip(round((x+bw)*sx), 0, w-1)),
                int(np.clip(round((y+bh)*sy), 0, h-1))
            )

        if draw_gt:
            for ann in gt_by_image[image_id]:
                x1, y1, x2, y2 = coords(ann["bbox"])
                cv2.rectangle(image, (x1, y1), (x2, y2),
                              (0, 255, 0), thickness)

        for pred in sorted(pred_by_image[image_id],
                           key=lambda p: p["score"]):
            x1, y1, x2, y2 = coords(pred["bbox"])
            cv2.rectangle(image, (x1, y1), (x2, y2),
                          (0, 0, 255), thickness)
            name = category_names.get(int(pred["category_id"]), "vehicle")
            text = f"{name} {pred['score']:.2f}"
            (tw, th), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            tx = min(x1, max(0, w-tw-4))
            ty = min(max(y1, th+baseline+4), h-1)
            cv2.rectangle(image, (tx, max(0, ty-th-baseline-4)),
                          (min(w-1, tx+tw+4), ty), (0, 0, 255), -1)
            cv2.putText(image, text, (tx+2, max(th, ty-baseline-2)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)

        out = save_dir / f"{image_id}_{path.stem}.png"
        ok, encoded = cv2.imencode(".png", image)
        if ok:
            encoded.tofile(str(out))
            saved += 1
            print(f"[{saved}/{len(selected)}] {out.name} | "
                  f"GT={len(gt_by_image[image_id])} | "
                  f"Pred={len(pred_by_image[image_id])}")
        else:
            print("Cannot encode:", out)

    print(f"Saved {saved}/{len(selected)} images to: {save_dir}")
    if saved != len(selected):
        print("Warning: some selected images could not be saved.")


def main():
    global WEIGHTS, CONFIG_FILE, OUTPUT_DIR, PRED_JSON, GT_JSON
    parser = argparse.ArgumentParser(description="SWDA RGB-to-IR evaluation")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--config-file", type=Path, default=CONFIG_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--gt-json", type=Path, default=GT_JSON)
    parser.add_argument(
        "--mode", choices=["infer", "metrics", "visualize", "all"],
        default="all"
    )
    parser.add_argument("--vis-max-images", type=int, default=VIS_MAX_IMAGES)
    parser.add_argument("--vis-conf", type=float, default=VIS_CONF_THRESHOLD)
    parser.add_argument("--vis-seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--vis-selection", choices=["random", "dense"],
                        default="random")
    parser.add_argument("--no-gt", action="store_true")
    args = parser.parse_args()
    WEIGHTS = args.weights
    CONFIG_FILE = args.config_file
    OUTPUT_DIR = args.output_dir
    GT_JSON = args.gt_json
    PRED_JSON = OUTPUT_DIR / "predictions.json"
    if args.vis_max_images <= 0:
        parser.error("--vis-max-images must be positive")
    if not 0 <= args.vis_conf <= 1:
        parser.error("--vis-conf must be between 0 and 1")

    if args.mode in ("infer", "all"):
        run_inference()

    if args.mode in ("metrics", "all"):
        run_metrics()

    if args.mode == "visualize" or (args.mode == "all" and VISUALIZE):
        run_visualization(
            max_images=args.vis_max_images,
            conf=args.vis_conf,
            seed=args.vis_seed,
            selection=args.vis_selection,
            draw_gt=DRAW_GT and not args.no_gt
        )


if __name__ == "__main__":
    main()
