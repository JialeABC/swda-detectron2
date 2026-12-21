import logging
import weakref
import time
from detectron2.utils import comm
from detectron2.utils.logger import setup_logger
from detectron2.engine import DefaultTrainer, create_ddp_model, SimpleTrainer, hooks
from detectron2.checkpoint import DetectionCheckpointer
from fvcore.nn.precise_bn import get_bn_modules
from .evaluation.test import PascalVOCDetectionEvaluator_
from .data.build import build_DA_detection_train_loader

import os
import json

from detectron2.evaluation import COCOEvaluator
from detectron2.data import MetadataCatalog

class _DATrainer(SimpleTrainer):
    # one2one domain adpatation trainer
    def __init__(self, model, source_domain_data_loader, target_domain_data_loader, loss_weight, optimizer):
        """
        Args:
            model: a torch Module. Takes a data from data_loader and returns a
                dict of losses.
            data_loader: an iterable. Contains data to be used to call model.
            optimizer: a torch optimizer.
        """
        super(SimpleTrainer).__init__()

        """
        We set the model to training mode in the trainer.
        However it's valid to train a model that's in eval mode.
        If you want your model (or a submodule of it) to behave
        like evaluation during training, you can overwrite its train() method.
        """
        model.train()

        self.model = model
        self.source_domain_data_loader = source_domain_data_loader
        self.target_domain_data_loader = target_domain_data_loader
        self._source_domain_data_loader_iter = iter(source_domain_data_loader)
        self._target_domain_data_loader_iter = iter(target_domain_data_loader)
        self.loss_weight = loss_weight
        self.optimizer = optimizer

    def run_step(self):
        assert self.model.training, "[DASimpleTrainer] model was changed to eval mode!"

        start = time.perf_counter()
        data = next(self._source_domain_data_loader_iter)
        data_time = time.perf_counter() - start

        # source domain data loss
        loss_dict_source = self.model(data, input_domain='source')

        start = time.perf_counter()
        data = next(self._target_domain_data_loader_iter)
        data_time = time.perf_counter() - start + data_time

        # target domain data loss
        loss_dict_target = self.model(data, input_domain='target')

        # loss_dict = {l: self.loss_weight[l] * (loss_dict_source[l] + loss_dict_target[l]) if loss_dict_target.get(l) else self.loss_weight[l] * loss_dict_source[l] for l in self.loss_weight}
        loss_dict = {}

        for loss_name, weight in self.loss_weight.items():
            loss_value = loss_dict_source[loss_name]

            if loss_name in loss_dict_target:
                loss_value = loss_value + loss_dict_target[loss_name]

            loss_dict[loss_name] = weight * loss_value
        losses = sum(loss_dict.values())
        self.optimizer.zero_grad()
        losses.backward()
        self._write_metrics(loss_dict, data_time)
        self.optimizer.step()


class DATrainer(DefaultTrainer):
    # one2one domain adpatation trainer
    def __init__(self, cfg):
        """
        Args:
            cfg (CfgNode):
        """
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        source_domain_data_loader = self.build_train_loader(cfg, 'source')
        target_domain_data_loader = self.build_train_loader(cfg, 'target')

        model = create_ddp_model(model, broadcast_buffers=False)

        loss_weight = {'loss_cls': 1, 'loss_box_reg': 1, 'loss_rpn_cls': 1, 'loss_rpn_loc': 1, \
            'loss_local_alignment': 0.5, 'loss_global_alignment': 0.5, \
        }
        if not cfg.MODEL.DA_HEADS.LOCAL_ALIGNMENT_ON:
            loss_weight.pop('loss_local_alignment')
        if not cfg.MODEL.DA_HEADS.GLOBAL_ALIGNMENT_ON:
            loss_weight.pop('loss_global_alignment')
        self._trainer = _DATrainer(
            model, source_domain_data_loader, target_domain_data_loader, loss_weight, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.register_hooks(self.build_hooks())
    
    @classmethod
    def build_train_loader(cls, cfg, dataset_domain):
        if dataset_domain == 'source':
            return build_DA_detection_train_loader(cfg, dataset_domain=dataset_domain)
        elif dataset_domain == 'target':
            return build_DA_detection_train_loader(cfg, dataset_domain=dataset_domain)

    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        evaluator_type = MetadataCatalog.get(
            dataset_name
        ).evaluator_type

        if evaluator_type == "coco":
            return COCOEvaluator(
                dataset_name,
                tasks=("bbox",),
                distributed=True,
                output_dir=os.path.join(
                    cfg.OUTPUT_DIR, "inference"
                )
            )

        elif evaluator_type == "pascal_voc":
            return PascalVOCDetectionEvaluator_(
                dataset_name
            )

        else:
            raise NotImplementedError(
                f"Unsupported evaluator: {evaluator_type}"
            )

    
    def build_hooks(self):
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0

        # =====================================
        # Best model tracking
        # =====================================
        self.best_ap50 = float("-inf")
        self.best_iter = 0

        best_metrics_path = os.path.join(
            cfg.OUTPUT_DIR,
            "best_metrics.json"
        )

        # =====================================
        # Basic training hooks
        # =====================================
        ret = [
            hooks.IterationTimer(),
            hooks.LRScheduler(),
        ]

        # =====================================
        # Periodic checkpoint
        # =====================================
        if comm.is_main_process():
            ret.append(
                hooks.PeriodicCheckpointer(
                    self.checkpointer,
                    cfg.SOLVER.CHECKPOINT_PERIOD
                )
            )

        # =====================================
        # Evaluation and best model saving
        # =====================================
        def test_and_save_results():

            self._last_eval_results = self.test(
                self.cfg,
                self.model
            )

            if comm.is_main_process():

                logger = logging.getLogger("detectron2")

                # Restore historical best metrics
                if (
                    self.best_ap50 == float("-inf")
                    and self.start_iter > 0
                    and os.path.isfile(best_metrics_path)
                ):
                    with open(
                        best_metrics_path,
                        "r",
                        encoding="utf-8"
                    ) as f:
                        saved_metrics = json.load(f)

                    self.best_ap50 = float(
                        saved_metrics["AP50"]
                    )

                    self.best_iter = int(
                        saved_metrics["best_iteration"]
                    )

                    logger.info(
                        f"Restored best AP50: "
                        f"{self.best_ap50:.4f}%"
                    )

                results = self._last_eval_results

                if "bbox" in results:

                    bbox_results = results["bbox"]

                    current_ap50 = float(
                        bbox_results["AP50"]
                    )

                    current_iter = self.iter + 1

                    logger.info(
                        f"Current iteration: {current_iter}"
                    )

                    logger.info(
                        f"Current AP50: {current_ap50:.4f}%"
                    )

                    if current_ap50 > self.best_ap50:

                        self.best_ap50 = current_ap50
                        self.best_iter = current_iter

                        # Save best weights independently.
                        # Do not overwrite last_checkpoint.
                        best_checkpointer = DetectionCheckpointer(
                            self.model,
                            save_dir=cfg.OUTPUT_DIR,
                            save_to_disk=True
                        )

                        best_checkpointer.tag_last_checkpoint = (
                            lambda filename: None
                        )

                        best_checkpointer.save("model_best")

                        best_metrics = {
                            "best_iteration": self.best_iter,
                            "AP": float(bbox_results["AP"]),
                            "AP50": self.best_ap50,
                            "AP75": float(bbox_results["AP75"])
                        }

                        with open(
                            best_metrics_path,
                            "w",
                            encoding="utf-8"
                        ) as f:
                            json.dump(
                                best_metrics,
                                f,
                                indent=4
                            )

                        logger.info(
                            "Best model saved successfully!"
                        )

                    logger.info(
                        f"Best AP50: {self.best_ap50:.4f}% "
                        f"at iteration {self.best_iter}"
                    )

            return self._last_eval_results

        # =====================================
        # Periodic evaluation
        # =====================================
        ret.append(
            hooks.EvalHook(
                cfg.TEST.EVAL_PERIOD,
                test_and_save_results
            )
        )

        # =====================================
        # Training log
        # =====================================
        if comm.is_main_process():
            ret.append(
                hooks.PeriodicWriter(
                    self.build_writers(),
                    period=20
                )
            )

        return ret

def fewshot_tuning_cfg(cfg):
    # update some settings for few-shot tuning
    cfg = cfg.clone()
    frozen = cfg.is_frozen()
    cfg.defrost()
    cfg.SOLVER = cfg.FEWSHOT_TUNING.SOLVER
    cfg.DATASETS = cfg.FEWSHOT_TUNING.DATASETS
    cfg.TEST = cfg.FEWSHOT_TUNING.TEST
    if frozen:
        cfg.freeze()
    return cfg

class FewShotTuner(DefaultTrainer):
    # Target domain few-shot tuner
    def __init__(self, cfg):
        """
        Args:
            cfg (CfgNode):
        """
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = fewshot_tuning_cfg(cfg)
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)

        model = create_ddp_model(model, broadcast_buffers=False)
        self._trainer = SimpleTrainer(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.register_hooks(self.build_hooks())

    @classmethod
    def freeze_da_heads(cls, trainer):
        assert isinstance(trainer, DefaultTrainer)
        cfg = trainer.cfg.clone()
        assert cfg.MODEL.DOMAIN_ADAPTATION_ON or not cfg.FEWSHOT_TUNING.MODEL.DA_HEADS_FROZEN, 'network has no domain adaptation head, so it can not be frozen'
        del cfg
        for p in trainer.model.da_heads.parameters():
            p.requires_grad = False

    @classmethod
    def freeze_backbone(cls, trainer):
        assert isinstance(trainer, DefaultTrainer)
        for p in trainer.model.backbone.parameters():
            p.requires_grad = False

    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        return PascalVOCDetectionEvaluator_(dataset_name)

    def resume_or_load(self, resume=True):
        """
        If `resume==True` and `cfg.OUTPUT_DIR` contains the last checkpoint (defined by
        a `last_checkpoint` file), resume from the file. Resuming means loading all
        available states (eg. optimizer and scheduler) and update iteration counter
        from the checkpoint. ``cfg.MODEL.WEIGHTS`` will not be used.

        Otherwise, this is considered as an independent training. The method will load model
        weights from the file `cfg.MODEL.WEIGHTS` (but will not load other states) and start
        from iteration 0.

        Args:
            resume (bool): whether to do resume or not
        """
        self.checkpointer.resume_or_load(self.cfg.FEWSHOT_TUNING.MODEL.WEIGHTS, resume=resume)
        if resume and self.checkpointer.has_checkpoint():
            # The checkpoint stores the training iteration that just finished, thus we start
            # at the next iteration
            self.start_iter = self.iter + 1

class DefaultTrainer_(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name):
        return PascalVOCDetectionEvaluator_(dataset_name)

class DATuner(DATrainer):
     # one2one domain adpatation tuner
    def __init__(self, cfg):
        """
        Args:
            cfg (CfgNode):
        """
        assert not cfg.FEWSHOT_TUNING.DOMAIN_ADAPTATION_TUNING or cfg.MODEL.DOMAIN_ADAPTATION_ON, \
            'to do domain adaptaion tuning (for inverse domain tuning), network must have domain adaptation head'
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):  # setup_logger is not called for d2
            setup_logger()
        cfg = fewshot_tuning_cfg(cfg)
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        # Assume these objects must be constructed in this order.
        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        source_domain_data_loader = self.build_train_loader(cfg, 'source')
        target_domain_data_loader = self.build_train_loader(cfg, 'target')

        model = create_ddp_model(model, broadcast_buffers=False)

        loss_weight = {'loss_cls': 1, 'loss_box_reg': 1, 'loss_rpn_cls': 1, 'loss_rpn_loc': 1, \
            'loss_local_alignment': 0.5, 'loss_global_alignment': 0.5, \
        }
        if not cfg.MODEL.DA_HEADS.LOCAL_ALIGNMENT_ON:
            loss_weight.pop('loss_local_alignment')
        if not cfg.MODEL.DA_HEADS.GLOBAL_ALIGNMENT_ON:
            loss_weight.pop('loss_global_alignment')
        self._trainer = _DATrainer(
            model, source_domain_data_loader, target_domain_data_loader, loss_weight, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)
        self.checkpointer = DetectionCheckpointer(
            # Assume you want to save checkpoints together with logs/statistics
            model,
            cfg.OUTPUT_DIR,
            trainer=weakref.proxy(self),
        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.register_hooks(self.build_hooks())   
