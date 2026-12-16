"""
Stratum-Wise Difference Learning (SWDL) Method for Semi-Supervised 3D Medical Segmentation.
Reference: Wang et al., "SWDL: Stratum-Wise Difference Learning with Deep Laplacian Pyramid
for Semi-Supervised 3D Intracranial Hemorrhage Segmentation", BSPC 2026.

Integrates:
- Multi-step iterative feedback loop between Dual Decoders.
- Deep Laplacian Pyramid edge reconstruction with multi-stratum feature consistency.
- Deep supervision across all hierarchical feature levels.
"""

from typing import Dict, Tuple, List, Optional, Iterator
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import METHODS
from core.constants import (
    DEFAULT_CONSISTENCY_DICE_WEIGHT,
    DEFAULT_CONSISTENCY_MSE_WEIGHT,
    DEFAULT_FG_CONFIDENCE_MAX_THRESH,
    DEFAULT_SUPERVISED_CE_WEIGHT,
    DEFAULT_SUPERVISED_DICE_WEIGHT,
)
from methods.base_method import BaseMethod
from losses import MaskDiceLoss, ConsistencyLoss
from utils.ramps import compute_rampup_factor, resolve_rampup_unit

DEFAULT_SWDL_DS_WEIGHTS = [0.8, 0.6, 0.4, 0.2, 0.1]


@METHODS.register("swdl")
class SWDLMethod(BaseMethod):
    """
    SWDL Semi-Supervised Learning Framework:
    - Multi-step feedback loop (default 3 steps per batch).
    - Laplacian Pyramid dual-decoder difference supervision.
    - Consistency regularization across dual branches.
    """
    REQUIRED_MODEL_CAPABILITIES = {"segmentation", "dual_feedback"}
    DEFAULT_MODEL_ALIAS = {"swdl": "swdl_net", "vnet": "swdl_net"}

    def __init__(self, model: nn.Module, cfg):
        super(SWDLMethod, self).__init__(model, cfg)

        self.consistency = float(getattr(self.cfg.method, 'consistency', 1.0))
        self.consistency_rampup = float(getattr(self.cfg.method, 'consistency_rampup', 40.0))
        self.consistency_rampup_unit = resolve_rampup_unit(
            getattr(self.cfg.method, 'consistency_rampup_unit', None),
            self.consistency_rampup,
            default_unit='epoch',
        )
        self.feedback_steps = int(getattr(self.cfg.method, 'feedback_steps', 3))
        self.feedback_scale = float(getattr(self.cfg.method, 'feedback_scale', 1e-3))
        self.ds_weights = getattr(self.cfg.method, 'ds_weights', DEFAULT_SWDL_DS_WEIGHTS)
        self.original_loss_mode = bool(getattr(self.cfg.method, 'original_loss_mode', False))
        self.sup_branch_mode = str(getattr(self.cfg.method, 'sup_branch_mode', 'standard')).lower()

        swdl_cons_type = getattr(self.cfg.method, 'consistency_type', None)
        self.consistency_type = str(swdl_cons_type).lower() if swdl_cons_type is not None else 'mse'
        self.confidence_thresh = float(getattr(self.cfg.method, 'confidence_thresh', 0.0))

        sup_ce_cfg = getattr(self.cfg.method, 'sup_ce_weight', None)
        sup_dice_cfg = getattr(self.cfg.method, 'sup_dice_weight', None)
        self.sup_ce_weight = DEFAULT_SUPERVISED_CE_WEIGHT if sup_ce_cfg is None else float(sup_ce_cfg)
        self.sup_dice_weight = DEFAULT_SUPERVISED_DICE_WEIGHT if sup_dice_cfg is None else float(sup_dice_cfg)

        self.dice_loss = MaskDiceLoss(
            nclass=self.num_classes,
            include_background=False,
            batch_dice=self.batch_dice,
            ddp=self.is_ddp
        )

        if self.consistency_type != 'mse':
            if self.num_classes >= 2:
                bg_weight = float(getattr(self.cfg.method, 'bg_consistency_weight', 0.05))
                weights = [bg_weight] + [1.0] * (self.num_classes - 1)
                self.class_weights = torch.tensor(weights, device=self.device).view(1, -1, 1, 1, 1)
            else:
                self.class_weights = None

            fg_conf_cfg = getattr(self.cfg.method, 'fg_confidence_max_thresh', None)
            cons_dice_cfg = getattr(self.cfg.method, 'consistency_dice_weight', None)
            cons_mse_cfg = getattr(self.cfg.method, 'consistency_mse_weight', None)
            self.consistency_loss = ConsistencyLoss(
                consistency_type=self.consistency_type,
                num_classes=self.num_classes,
                is_binary=self.is_binary,
                confidence_thresh=self.confidence_thresh,
                class_weights=self.class_weights,
                fg_confidence_max_thresh=(
                    DEFAULT_FG_CONFIDENCE_MAX_THRESH if fg_conf_cfg is None else float(fg_conf_cfg)
                ),
                weight_dice=(
                    DEFAULT_CONSISTENCY_DICE_WEIGHT if cons_dice_cfg is None else float(cons_dice_cfg)
                ),
                weight_mse=(
                    DEFAULT_CONSISTENCY_MSE_WEIGHT if cons_mse_cfg is None else float(cons_mse_cfg)
                ),
                batch_dice=self.batch_dice,
                ddp=self.is_ddp,
            )
        else:
            self.class_weights = None
            self.consistency_loss = None

    def get_current_consistency_weight(self, epoch: float, iter_num: int = 0) -> float:
        return self.consistency * compute_rampup_factor(
            iter_num, epoch, self.consistency_rampup, self.consistency_rampup_unit
        )

    @staticmethod
    def _squared_dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-5) -> torch.Tensor:
        """Original SWDL squared-denominator foreground Dice loss (losses.dice_loss)."""
        probs = F.softmax(logits.float(), dim=1)
        num_fg = probs.shape[1] - 1
        loss_sum = torch.tensor(0.0, device=logits.device, dtype=torch.float32)
        for cls_idx in range(1, probs.shape[1]):
            score = probs[:, cls_idx]
            tgt = (target == cls_idx).float()
            intersect = torch.sum(score * tgt)
            y_sum = torch.sum(tgt * tgt)
            z_sum = torch.sum(score * score)
            loss_sum = loss_sum + (1.0 - (2.0 * intersect + smooth) / (z_sum + y_sum + smooth))
        return loss_sum / max(num_fg, 1)

    def _feedback_steps(
        self,
        sampled_batch: Dict,
        iter_num: int,
        mim_mask: Optional[torch.Tensor] = None
    ) -> Iterator[Tuple[torch.Tensor, Dict[str, float]]]:
        volume_batch = sampled_batch['image'].to(self.device, non_blocking=True)
        label_batch = sampled_batch['label'].to(self.device, non_blocking=True)

        cur_epoch = iter_num / max(len(self.trainloader), 1)
        consistency_weight = self.get_current_consistency_weight(cur_epoch, iter_num=iter_num)

        en: Optional[List[torch.Tensor]] = None

        for step in range(self.feedback_steps):
            if step == 0:
                outputs1, outputs2, masks, deep_outs = self.model(volume_batch, None, labeled_bs=self.labeled_bs)
            else:
                outputs1, outputs2, masks, deep_outs = self.model(volume_batch, en, labeled_bs=self.labeled_bs)

            # Compute Stratum-Wise Difference Signal: en = scale * (feat2 - feat1)
            en = []
            feat2_list, feat1_list = masks[0], masks[1]
            for idx in range(len(feat1_list)):
                m1 = feat1_list[idx].detach()
                m2 = feat2_list[idx].detach()
                en.append(self.feedback_scale * (m2 - m1))

            # 1. Supervised loss on labeled partition (0..labeled_bs)
            out1_lab = outputs1[:self.labeled_bs]
            out2_lab = outputs2[:self.labeled_bs]
            target_lab = label_batch[:self.labeled_bs]

            if self.original_loss_mode:
                # Original SWDL: Squared-Dice on Decoder 1 + Cross-Entropy on Decoder 2
                loss_sup1 = self._squared_dice_loss(out1_lab, target_lab)
                loss_sup2 = F.cross_entropy(out2_lab, target_lab)
                loss_sup = loss_sup1 + loss_sup2
            elif self.sup_branch_mode == 'soft_differential':
                # BHSD-adapted Differential Loss: Dec1 pure Dice, Dec2 0.8 CE + 0.2 Dice anchor
                loss_sup1 = self.dice_loss(out1_lab, target_lab)
                loss_sup2 = 0.8 * F.cross_entropy(out2_lab, target_lab) + 0.2 * self.dice_loss(out2_lab, target_lab)
                loss_sup = loss_sup1 + loss_sup2
            else:
                l_ce1 = F.cross_entropy(out1_lab, target_lab)
                l_dice1 = self.dice_loss(out1_lab, target_lab)
                loss_sup1 = self.sup_ce_weight * l_ce1 + self.sup_dice_weight * l_dice1

                l_ce2 = F.cross_entropy(out2_lab, target_lab)
                l_dice2 = self.dice_loss(out2_lab, target_lab)
                loss_sup2 = self.sup_ce_weight * l_ce2 + self.sup_dice_weight * l_dice2

                loss_sup = loss_sup1 + loss_sup2

            # 2. Multi-level deep supervision
            loss_ds = torch.tensor(0.0, device=self.device)
            for ds_idx, ds_out in enumerate(deep_outs):
                ds_lab = ds_out[:self.labeled_bs]
                w = self.ds_weights[ds_idx] if ds_idx < len(self.ds_weights) else 0.1
                if self.original_loss_mode:
                    loss_ds = loss_ds + w * self._squared_dice_loss(ds_lab, target_lab)
                else:
                    l_ce = F.cross_entropy(ds_lab, target_lab)
                    l_dice = self.dice_loss(ds_lab, target_lab)
                    loss_ds = loss_ds + w * (self.sup_ce_weight * l_ce + self.sup_dice_weight * l_dice)

            # 3. Stratum-wise consistency between Decoder 1 and Decoder 2
            if self.consistency_loss is not None:
                loss_cons = self.consistency_loss(outputs1, outputs2)
            else:
                prob1 = F.softmax(outputs1, dim=1)
                prob2 = F.softmax(outputs2, dim=1)
                loss_cons = torch.mean((prob1 - prob2) ** 2)

            loss_step = loss_sup + loss_ds + consistency_weight * loss_cons

            yield loss_step, {
                'total': loss_step.detach(),
                'supervised': loss_sup.detach(),
                'deep_supervision': loss_ds.detach(),
                'consistency': loss_cons.detach(),
                'weight': float(consistency_weight),
            }

    @staticmethod
    def _mean_logs(steps) -> Dict[str, float]:
        n = float(len(steps))
        keys = list(steps[0][1].keys())
        tensor_keys: List[str] = []
        tensor_means: List[torch.Tensor] = []
        result: Dict[str, float] = {}
        for key in keys:
            vals = [log[key] for _, log in steps]
            if isinstance(vals[0], torch.Tensor):
                tensor_keys.append(key)
                tensor_means.append(torch.stack([v.float() for v in vals]).mean())
            else:
                result[key] = float(sum(vals) / n)
        if tensor_means:
            synced = torch.stack(tensor_means).detach().cpu().tolist()
            for key, val in zip(tensor_keys, synced):
                result[key] = float(val)
        return result

    def train_step(
        self,
        sampled_batch: Dict,
        iter_num: int,
        mim_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        steps = list(self._feedback_steps(sampled_batch, iter_num, mim_mask))
        mean_loss = sum(loss for loss, _ in steps) / len(steps)
        return mean_loss, self._mean_logs(steps)

    def optimize_batch(self, sampled_batch, iter_num, mim_mask=None, step_fn=None):
        """Execute gradient updates across feedback steps with AMP support."""
        if step_fn is not None and step_fn != self.train_step:
            return super().optimize_batch(sampled_batch, iter_num, mim_mask, step_fn)
        steps = []
        generator = self._feedback_steps(sampled_batch, iter_num, mim_mask)
        while True:
            with torch.amp.autocast(self.device.type, enabled=self.use_amp):
                try:
                    loss, logs = next(generator)
                except StopIteration:
                    break
            self.apply_gradients(loss, iter_num)
            steps.append((loss.detach(), logs))
        return steps[-1][0], self._mean_logs(steps)
