
from pathlib import Path

from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances


# ==========================================
# Dataset root
# ==========================================
DATA_ROOT = Path(
    r"D:\Deeplearning_code\yolov8\OSSA\dataset"
)


# ==========================================
# Dataset registration
# ==========================================
def register_vehicle_dataset(
    dataset_name,
    annotation_file,
    image_dir
):

    annotation_file = DATA_ROOT / annotation_file
    image_dir = DATA_ROOT / image_dir

    if not annotation_file.is_file():
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_file}"
        )

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if dataset_name not in DatasetCatalog.list():

        register_coco_instances(
            dataset_name,
            {"thing_classes": ["vehicle"]},
            str(annotation_file),
            str(image_dir),
        )


# ==========================================
# Source domain: labeled RGB images
# ==========================================
register_vehicle_dataset(
    dataset_name="rgb_train",
    annotation_file="annotations/rgb_train.json",
    image_dir="rgb_train",
)


# ==========================================
# Target domain: unlabeled IR images
# ==========================================
register_vehicle_dataset(
    dataset_name="ir_train",
    annotation_file="annotations/ir_train.json",
    image_dir="ir_train",
)


# ==========================================
# Target domain: labeled IR validation images
# ==========================================
register_vehicle_dataset(
    dataset_name="ir_val",
    annotation_file="annotations/ir_val.json",
    image_dir="ir_val",
)