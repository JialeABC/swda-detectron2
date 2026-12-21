from detectron2.utils import comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.engine import default_argument_parser, default_setup, launch, DefaultPredictor
from detectron2.evaluation import verify_results

import os
import sys
from datetime import datetime
sys.path.append(os.getcwd())

from faster_rcnn.trainer import DATrainer, FewShotTuner, DefaultTrainer_, DATuner

# register datasets
import faster_rcnn.data.register

# register compoments
from faster_rcnn.meta_archs.swda_rcnn import SWDARCNN
from faster_rcnn.backbones.fpn_da import build_resnet_fpn_da_backbone
from faster_rcnn.da_head.da_head import AlignmentHead
from faster_rcnn.da_head.da_roi_head import DAROIHeads


def add_swdarcnn_config(cfg):
    from detectron2.config import CfgNode as CN
    _C = cfg
    _C.MODEL.DA_HEADS = CN()
    _C.MODEL.DOMAIN_ADAPTATION_ON = True
    _C.MODEL.DA_HEADS.LOCAL_ALIGNMENT_ON = True
    _C.MODEL.DA_HEADS.GLOBAL_ALIGNMENT_ON = True
    _C.MODEL.DA_HEADS.GAMMA = 5.0
    _C.MODEL.ROI_HEADS.CONTEXT_REGULARIZATION_ON = True
    _C.MODEL.ROI_HEADS.CONTEXT_REGULARIZATION_FEATURES = ['local_head_feature', 'global_head_feature']
    _C.DATASETS.SOURCE_DOMAIN = CN()
    _C.DATASETS.SOURCE_DOMAIN.TRAIN = ()
    _C.DATASETS.TARGET_DOMAIN = CN()
    _C.DATASETS.TARGET_DOMAIN.TRAIN = ()

    _C_ = _C.clone()
    _C.FEWSHOT_TUNING = CN()
    _C.FEWSHOT_TUNING.SOLVER = _C_.SOLVER # can not copy directly, because node is same, right one will be modified
    _C.FEWSHOT_TUNING.DATASETS = _C_.DATASETS
    
    # design for inverse domain tuning
    _C.FEWSHOT_TUNING.DOMAIN_ADAPTATION_TUNING = True
    _C.FEWSHOT_TUNING.DATASETS.SOURCE_DOMAIN = CN()
    _C.FEWSHOT_TUNING.DATASETS.SOURCE_DOMAIN.TRAIN = ()
    _C.FEWSHOT_TUNING.DATASETS.TARGET_DOMAIN = CN()
    _C.FEWSHOT_TUNING.DATASETS.TARGET_DOMAIN.TRAIN = ()

    _C.FEWSHOT_TUNING.MODEL = CN()
    _C.FEWSHOT_TUNING.MODEL.WEIGHTS = ''
    _C.FEWSHOT_TUNING.MODEL.DA_HEADS_FROZEN = False
    _C.FEWSHOT_TUNING.MODEL.BACKBONE_FROZEN = True
    _C.FEWSHOT_TUNING.TEST = _C_.TEST
    _C.FEWSHOT_TUNING.TEST.EVAL_PERIOD = 1000


def setup(args):
    cfg = get_cfg()
    add_swdarcnn_config(cfg)

    # Load configuration
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    # Use OUTPUT_DIR defined in YAML or command line
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    cfg.freeze()

    assert (
        cfg.MODEL.DOMAIN_ADAPTATION_ON
        or not cfg.MODEL.ROI_HEADS.CONTEXT_REGULARIZATION_ON
    ), "Context regularization requires domain adaptation heads."

    if cfg.MODEL.DOMAIN_ADAPTATION_ON:
        assert (
            cfg.MODEL.DA_HEADS.LOCAL_ALIGNMENT_ON
            or cfg.MODEL.DA_HEADS.GLOBAL_ALIGNMENT_ON
        ), "At least one alignment head must be enabled."

    if args.tuning_only:
        assert (
            cfg.MODEL.DOMAIN_ADAPTATION_ON
            or not cfg.FEWSHOT_TUNING.MODEL.DA_HEADS_FROZEN
        )

        assert (
            not cfg.FEWSHOT_TUNING.DOMAIN_ADAPTATION_TUNING
            or cfg.MODEL.DOMAIN_ADAPTATION_ON
        )

    if not args.test_images:
        default_setup(cfg, args)

    return cfg

def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = DATrainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = DATrainer.test(cfg, model)
        if comm.is_main_process():
            verify_results(cfg, res)
        return res
    if args.test_images:
        test_images(cfg)
        return

    if args.tuning_only:
        assert cfg.FEWSHOT_TUNING.MODEL.WEIGHTS, 'FEWSHOT_TUNING.MODEL.WEIGHTS is needed'
        assert os.path.isfile(cfg.FEWSHOT_TUNING.MODEL.WEIGHTS), '{} not found'.format(cfg.FEWSHOT_TUNING.MODEL.WEIGHTS)
        if cfg.FEWSHOT_TUNING.DOMAIN_ADAPTATION_TUNING:
            trainer = DATuner(cfg)
        else:
            trainer = FewShotTuner(cfg)
        trainer.resume_or_load(resume=args.resume)
        if cfg.FEWSHOT_TUNING.MODEL.DA_HEADS_FROZEN:
            FewShotTuner.freeze_da_heads(trainer)
        if cfg.FEWSHOT_TUNING.MODEL.BACKBONE_FROZEN:
            FewShotTuner.freeze_backbone(trainer)
        return trainer.train()

    if cfg.MODEL.DOMAIN_ADAPTATION_ON:
        trainer = DATrainer(cfg)
    else:
        trainer = DefaultTrainer_(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--tuning-only", action="store_true", help="perform few-shot tuning only")
    parser.add_argument("--test-images", action="store_true", help="output predicted bbox to test images")
    parser.add_argument("--setting-token", help="add some simple profile about this experiment to output directory name")
    args = parser.parse_args()
    print("Command Line Args:", args)

    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
