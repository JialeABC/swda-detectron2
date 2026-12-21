
import logging
import torch.utils.data as torchdata

from detectron2.config import configurable
from detectron2.data import (
    get_detection_dataset_dicts,
    DatasetMapper,
    build_batch_data_loader,
)
from detectron2.data.samplers import (
    TrainingSampler,
    RepeatFactorTrainingSampler,
    RandomSubsetTrainingSampler,
)
from detectron2.utils.logger import _log_api_usage
from detectron2.data.common import DatasetFromList, MapDataset


def _DA_train_loader_from_config(
    cfg,
    mapper=None,
    *,
    dataset_domain=None,
    dataset=None,
    sampler=None
):
    logger = logging.getLogger(__name__)

    # ==========================================
    # Load source and target domain datasets
    # ==========================================
    if dataset is None:

        if dataset_domain == "source":

            dataset_names = cfg.DATASETS.SOURCE_DOMAIN.TRAIN

            dataset = get_detection_dataset_dicts(
                dataset_names,
                filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
                min_keypoints=(
                    cfg.MODEL.ROI_KEYPOINT_HEAD.MIN_KEYPOINTS_PER_IMAGE
                    if cfg.MODEL.KEYPOINT_ON
                    else 0
                ),
                proposal_files=(
                    cfg.DATASETS.PROPOSAL_FILES_TRAIN
                    if cfg.MODEL.LOAD_PROPOSALS
                    else None
                ),
            )

        elif dataset_domain == "target":

            dataset_names = cfg.DATASETS.TARGET_DOMAIN.TRAIN

            # Keep all unlabeled target-domain images.
            dataset = get_detection_dataset_dicts(
                dataset_names,
                filter_empty=False,
                min_keypoints=0,
                proposal_files=None,
            )

        else:
            raise ValueError(
                f"Unknown dataset domain: {dataset_domain}"
            )

        _log_api_usage("dataset." + dataset_names[0])

    # ==========================================
    # Dataset information
    # ==========================================
    logger.info(
        f"[SWDA] Domain: {dataset_domain}, "
        f"Number of images: {len(dataset)}"
    )

    if len(dataset) == 0:
        raise RuntimeError(
            f"Empty dataset for domain: {dataset_domain}"
        )

    # ==========================================
    # Dataset mapper
    # ==========================================
    if mapper is None:
        mapper = DatasetMapper(cfg, True)

    # ==========================================
    # Training sampler
    # ==========================================
    if sampler is None:

        sampler_name = cfg.DATALOADER.SAMPLER_TRAIN

        # Unlabeled target data does not require
        # category-frequency-based sampling.
        if dataset_domain == "target":
            sampler_name = "TrainingSampler"

        logger.info(
            f"[SWDA] {dataset_domain} sampler: "
            f"{sampler_name}"
        )

        if sampler_name == "TrainingSampler":

            sampler = TrainingSampler(len(dataset))

        elif sampler_name == "RepeatFactorTrainingSampler":

            repeat_factors = (
                RepeatFactorTrainingSampler
                .repeat_factors_from_category_frequency(
                    dataset,
                    cfg.DATALOADER.REPEAT_THRESHOLD
                )
            )

            sampler = RepeatFactorTrainingSampler(
                repeat_factors
            )

        elif sampler_name == "RandomSubsetTrainingSampler":

            sampler = RandomSubsetTrainingSampler(
                len(dataset),
                cfg.DATALOADER.RANDOM_SUBSET_RATIO
            )

        else:
            raise ValueError(
                f"Unknown training sampler: {sampler_name}"
            )

    return {
        "dataset": dataset,
        "sampler": sampler,
        "mapper": mapper,
        "total_batch_size": cfg.SOLVER.IMS_PER_BATCH,
        "aspect_ratio_grouping": (
            cfg.DATALOADER.ASPECT_RATIO_GROUPING
        ),
        "num_workers": cfg.DATALOADER.NUM_WORKERS,
    }


@configurable(from_config=_DA_train_loader_from_config)
def build_DA_detection_train_loader(
    dataset,
    *,
    mapper,
    sampler=None,
    total_batch_size,
    aspect_ratio_grouping=True,
    num_workers=0
):

    if isinstance(dataset, list):
        dataset = DatasetFromList(
            dataset,
            copy=False
        )

    if mapper is not None:
        dataset = MapDataset(dataset, mapper)

    if isinstance(dataset, torchdata.IterableDataset):

        assert sampler is None, (
            "sampler must be None "
            "if dataset is IterableDataset"
        )

    else:

        if sampler is None:
            sampler = TrainingSampler(len(dataset))

        assert isinstance(sampler, torchdata.Sampler), (
            f"Expect a Sampler but got {type(sampler)}"
        )

    return build_batch_data_loader(
        dataset,
        sampler,
        total_batch_size,
        aspect_ratio_grouping=aspect_ratio_grouping,
        num_workers=num_workers,
    )