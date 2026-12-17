"""
Cross Pseudo Supervision (CPS) Method for Semi-Supervised 3D Medical Segmentation.
Reference: Chen et al., "Semi-Supervised Semantic Segmentation with Cross Pseudo Supervision", CVPR 2021.
"""

from typing import Dict, Tuple, Optional
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import METHODS
from core.constants import DEFAULT_SUPERVISED_CE_WEIGHT, DEFAULT_SUPERVISED_DICE_WEIGHT
from methods.base_method import BaseMethod
from methods.ssl_utils import compute_masked_ce_loss
from losses import MaskDiceLoss, extract_multiscale_outputs, resolve_ds_weights
from losses.deep_supervision import downsample_target_for_ds
from utils.ramps import compute_rampup_factor, resolve_rampup_unit
from utils.checkpoint import get_raw_model
from core.optimizers import build_optimizer

DEFAULT_CPS_DS_WEIGHTS = [0.533, 0.267, 0.133, 0.067]


@METHODS.register("cps")
class CPSMethod(BaseMethod):
    """
    Cross Pseudo Supervision: Two networks with different initializations cross-supervise each other on unlabeled data.
    """
    def __init__(self, model: nn.Module, cfg):
        super(CPSMethod, self).__init__(model, cfg)

        self.cps_weight = float(getattr(self.cfg.method, 'cps_weight', 1.5))
        self.confidence_thresh = float(getattr(self.cfg.method, 'confidence_thresh', 0.0))
        self.cps_use_dice = bool(getattr(self.cfg.method, 'cps_use_dice', False))
        self.cps_ce_weight = float(getattr(self.cfg.method, 'cps_ce_weight', 0.5))
        self.cps_dice_weight = float(getattr(self.cfg.method, 'cps_dice_weight', 0.5))
        self.consistency_rampup = float(getattr(self.cfg.method, 'consistency_rampup', 40.0))
        self.consistency_rampup_unit = resolve_rampup_unit(
            getattr(self.cfg.method, 'consistency_rampup_unit', None),
            self.consistency_rampup,
            default_unit='epoch',
        )

        # Build second network model2 with independent weights
        raw_net1 = get_raw_model(self.model)
        self.model2 = copy.deepcopy(raw_net1).to(self.device)

        # Re-initialize weights of model2 aligned with configured activation
        activation = str(getattr(self.cfg.model, 'activation', 'relu')).lower()
        nonlinearity = 'relu' if activation == 'relu' else 'leaky_relu'
        neg_slope = 0.0 if nonlinearity == 'relu' else 0.01
        for m in self.model2.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=neg_slope, mode='fan_out', nonlinearity=nonlinearity)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        if self.is_ddp:
            model_name = str(getattr(self.cfg.model, 'name', '')).lower()
            ds_model_cfg = getattr(self.cfg.model, 'deep_supervision', False)
            has_ds = bool(ds_model_cfg.get('enabled', False) if isinstance(ds_model_cfg, dict) else ds_model_cfg)
            find_unused = not (model_name in {'vnet', 'unet3d', 'unetr'} and not has_ds)
            dev_idx = self.device.index if self.device.type == "cuda" else None
            self.model2 = nn.parallel.DistributedDataParallel(
                self.model2,
                device_ids=[dev_idx] if dev_idx is not None else None,
                output_device=dev_idx,
                broadcast_buffers=False,
                find_unused_parameters=find_unused,
            )
        elif torch.cuda.is_available() and torch.cuda.device_count() > 1:
            self.model2 = nn.DataParallel(self.model2)

        self.optimizer2 = build_optimizer(self.model2, self.cfg)

        self.dice_loss = MaskDiceLoss(nclass=self.num_classes, batch_dice=self.batch_dice, ddp=self.is_ddp)
        # Pseudo-label Dice retains background anchor to prevent foreground FP dilation
        self.cps_dice_loss = MaskDiceLoss(
            nclass=self.num_classes,
            include_background=True,
            batch_dice=self.batch_dice,
            ddp=self.is_ddp,
        )
        sup_ce_cfg = getattr(self.cfg.method, 'sup_ce_weight', None)
        sup_dice_cfg = getattr(self.cfg.method, 'sup_dice_weight', None)
        self.sup_ce_weight = DEFAULT_SUPERVISED_CE_WEIGHT if sup_ce_cfg is None else float(sup_ce_cfg)
        self.sup_dice_weight = DEFAULT_SUPERVISED_DICE_WEIGHT if sup_dice_cfg is None else float(sup_dice_cfg)

        # Deep supervision configuration: only activate if model architecture actually supports it
        model_caps = set(getattr(get_raw_model(self.model), 'CAPABILITIES', set()))
        model_ds = bool(getattr(self.cfg.model, 'deep_supervision', False))
        supports_ds = ('deep_supervision' in model_caps) or model_ds

        method_ds = getattr(self.cfg.method, 'deep_supervision', False)
        ds_flag = bool(method_ds.get('enabled', True)) if isinstance(method_ds, dict) else bool(method_ds)
        self.ds_enabled = bool(supports_ds and (model_ds or ds_flag))

        ds_cfg = getattr(self.cfg.method, 'deep_supervision', {})
        if isinstance(ds_cfg, dict):
            self.ds_weights = list(ds_cfg.get('weights', DEFAULT_CPS_DS_WEIGHTS))
        elif hasattr(ds_cfg, 'weights'):
            self.ds_weights = list(getattr(ds_cfg, 'weights', DEFAULT_CPS_DS_WEIGHTS))
        else:
            self.ds_weights = list(DEFAULT_CPS_DS_WEIGHTS)

    def _compute_multi_scale_sup_loss(self, main_lab: torch.Tensor, aux_labs: list, targets: torch.Tensor) -> Tuple[torch.Tensor, float]:
        l_ce = F.cross_entropy(main_lab, targets)
        l_dice = self.dice_loss(main_lab, targets)
        l_main = self.sup_ce_weight * l_ce + self.sup_dice_weight * l_dice

        if not self.ds_enabled or len(aux_labs) == 0:
            return l_main, 0.0

        all_labs = [main_lab] + aux_labs
        num_scales = len(all_labs)
        norm_w = resolve_ds_weights(num_scales, self.ds_weights, zero_lowest_scale=self.ds_zero_lowest_scale)

        total_sup = norm_w[0] * l_main
        ds_accum = 0.0
        target_shape = targets.shape[1:]
        for idx in range(1, num_scales):
            if norm_w[idx] <= 0.0:
                continue
            aux = all_labs[idx]
            if self.ds_downsample_target and aux.shape[2:] != target_shape:
                stage_target = downsample_target_for_ds(targets, aux.shape[2:])
            else:
                if aux.shape[2:] != target_shape:
                    aux = F.interpolate(aux, size=target_shape, mode='trilinear', align_corners=False)
                stage_target = targets
            stage_loss = (
                self.sup_ce_weight * F.cross_entropy(aux, stage_target)
                + self.sup_dice_weight * self.dice_loss(aux, stage_target)
            )
            total_sup = total_sup + norm_w[idx] * stage_loss
            ds_accum = ds_accum + norm_w[idx] * float(stage_loss.item())

        return total_sup, ds_accum

    def train_step(self, sampled_batch: Dict, iter_num: int, mim_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, float]]:
        volume_batch = sampled_batch['image'].to(self.device)
        label_batch = sampled_batch['label'].to(self.device)

        # Forward network 1 and network 2
        logits1, aux1 = extract_multiscale_outputs(self.model(volume_batch))
        logits2, aux2 = extract_multiscale_outputs(self.model2(volume_batch))

        # 1. Supervised loss on labeled partition with optional deep supervision
        lab_logits1 = logits1[:self.labeled_bs]
        lab_logits2 = logits2[:self.labeled_bs]
        lab_targets = label_batch[:self.labeled_bs]

        aux1_lab = [a[:self.labeled_bs] for a in aux1]
        aux2_lab = [a[:self.labeled_bs] for a in aux2]

        loss_sup1, ds_accum1 = self._compute_multi_scale_sup_loss(lab_logits1, aux1_lab, lab_targets)
        loss_sup2, ds_accum2 = self._compute_multi_scale_sup_loss(lab_logits2, aux2_lab, lab_targets)

        # 2. Cross pseudo-labels from argmax predictions with optional confidence filtering
        with torch.no_grad():
            if self.confidence_thresh > 0.0:
                prob1 = F.softmax(logits1.detach().float(), dim=1)
                prob2 = F.softmax(logits2.detach().float(), dim=1)
                conf1, pl1 = torch.max(prob1, dim=1)
                conf2, pl2 = torch.max(prob2, dim=1)
                pl1 = pl1.long()
                pl2 = pl2.long()
                mask1 = (conf1 >= self.confidence_thresh).float()
                mask2 = (conf2 >= self.confidence_thresh).float()
            else:
                pl1 = torch.argmax(logits1.detach(), dim=1).long()
                pl2 = torch.argmax(logits2.detach(), dim=1).long()
                mask1 = None
                mask2 = None

        # 3. Cross supervision loss (canonical CE or BHSD-adapted confidence-filtered CE + Dice)
        if mask2 is not None:
            ce_cps1 = compute_masked_ce_loss(logits1, pl2, mask2)
            ce_cps2 = compute_masked_ce_loss(logits2, pl1, mask1)
        else:
            ce_cps1 = F.cross_entropy(logits1, pl2)
            ce_cps2 = F.cross_entropy(logits2, pl1)

        if self.cps_use_dice:
            dice_cps1 = self.cps_dice_loss(logits1, pl2, mask=mask2)
            dice_cps2 = self.cps_dice_loss(logits2, pl1, mask=mask1)
            loss_cps1 = self.cps_ce_weight * ce_cps1 + self.cps_dice_weight * dice_cps1
            loss_cps2 = self.cps_ce_weight * ce_cps2 + self.cps_dice_weight * dice_cps2
        else:
            loss_cps1 = ce_cps1
            loss_cps2 = ce_cps2

        cur_epoch = iter_num / max(len(self.trainloader), 1)
        cur_weight = self.cps_weight * compute_rampup_factor(
            iter_num, cur_epoch, self.consistency_rampup, self.consistency_rampup_unit
        )

        total_loss1 = loss_sup1 + cur_weight * loss_cps1
        total_loss2 = loss_sup2 + cur_weight * loss_cps2
        total_loss = total_loss1 + total_loss2

        loss_dict = {
            "total": float(total_loss.item()),
            "supervised": float((loss_sup1 + loss_sup2).item()),
            "consistency": float((loss_cps1 + loss_cps2).item()),
            "weight": float(cur_weight),
            "sup1": float(loss_sup1.item()),
            "sup2": float(loss_sup2.item()),
            "cps1": float(loss_cps1.item()),
            "cps2": float(loss_cps2.item()),
            "plab_fg_ratio": float(0.5 * ((pl1 > 0).float().mean().item() + (pl2 > 0).float().mean().item())),
            "plab_agreement": float((pl1 == pl2).float().mean().item()),
        }
        if self.ds_enabled and len(aux1) > 0:
            loss_dict["ds1"] = float(ds_accum1)
            loss_dict["ds2"] = float(ds_accum2)
        if mask1 is not None and mask2 is not None:
            loss_dict["plab_conf_ratio"] = float(0.5 * (mask1.mean().item() + mask2.mean().item()))
            loss_dict["plab_conf_fg_ratio"] = float(
                0.5 * (((pl1 > 0).float() * mask1).mean().item() + ((pl2 > 0).float() * mask2).mean().item())
            )

        return total_loss, loss_dict

    def training_optimizers(self):
        return [self.optimizer, self.optimizer2]

    def update_learning_rate(self, iter_num, max_iterations):
        lr = super().update_learning_rate(iter_num, max_iterations)
        for group in self.optimizer2.param_groups:
            group['lr'] = lr
        return lr

    def save_checkpoint(self, *args, extra_state=None, **kwargs):
        state = dict(extra_state or {})
        state.update(net2=get_raw_model(self.model2).state_dict(), opt2=self.optimizer2.state_dict())
        return super().save_checkpoint(*args, extra_state=state, **kwargs)

    def load_checkpoint(self, path, prefer_ema=False):
        from utils.checkpoint import strip_module_prefix
        state = torch.load(path, map_location=self.device, weights_only=True)
        if 'net2' not in state or 'opt2' not in state:
            raise ValueError('CPS resume requires net2 and opt2; legacy checkpoint cannot restore full training state')
        self._last_loaded_checkpoint_state = state
        iter_num, best_dice = super().load_checkpoint(path, prefer_ema)
        net2_weights = strip_module_prefix(state['net2'])
        get_raw_model(self.model2).load_state_dict(net2_weights, strict=True)
        self.optimizer2.load_state_dict(state['opt2'])
        return iter_num, best_dice
