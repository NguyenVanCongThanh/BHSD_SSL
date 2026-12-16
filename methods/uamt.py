"""
Uncertainty-Aware Mean Teacher (UA-MT) Method for Semi-Supervised 3D Medical Segmentation.
Reference: Yu et al., "Uncertainty-aware Self-ensembling Model for Semi-supervised 3D Left Atrium Segmentation", MICCAI 2019.

Core Mechanism:
- Evaluates prediction uncertainty via Monte Carlo perturbation (T forward passes through Teacher).
- Computes voxel-wise entropy H(x) = -sum(p * log(p)).
- Filters out high-uncertainty regions with a progressive ramp-up threshold, allowing consistency
  regularization to apply only to confident, anatomically reliable predictions.
"""

from typing import Dict, Tuple, Optional
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.registry import METHODS
from losses.consistency import compute_soft_dice_consistency
from methods.mean_teacher import MeanTeacherMethod
from methods.ssl_utils import extract_logits
from utils.ramps import compute_rampup_factor


@METHODS.register("uamt")
class UAMTMethod(MeanTeacherMethod):
    """
    Uncertainty-Aware Mean Teacher (UA-MT) Framework.
    Inherits from MeanTeacherMethod to maintain architecture contract and deep supervision support.
    """
    REQUIRED_MODEL_CAPABILITIES = {"segmentation"}

    def __init__(self, model: nn.Module, cfg):
        super(UAMTMethod, self).__init__(model, cfg)

        # Number of Monte Carlo perturbations for Teacher uncertainty estimation (default T=8)
        self.mc_t = int(getattr(self.cfg.method, 'mc_t', 8))
        self.mc_noise_std = float(getattr(self.cfg.method, 'mc_noise_std', 0.1))
        self.mc_noise_clamp = float(getattr(self.cfg.method, 'mc_noise_clamp', 0.2))

        # Dynamic uncertainty threshold parameters (ramps across max_iteration like original UA-MT)
        self.max_iteration = int(getattr(self.cfg.method, 'max_iteration', 12000))
        self.uncertainty_rampup = float(getattr(self.cfg.method, 'uncertainty_rampup', self.max_iteration))
        self.uncertainty_min_ratio = float(getattr(self.cfg.method, 'uncertainty_min_ratio', 0.75))
        self.uncertainty_max_ratio = float(getattr(self.cfg.method, 'uncertainty_max_ratio', 1.0))

        # Consistency mode: defaults to canonical 'mse' if unspecified; supports 'hybrid' and 'weighted_mse'
        uamt_cons_type = getattr(self.cfg.method, 'consistency_type', None)
        self.uamt_consistency_type = str(uamt_cons_type).lower() if uamt_cons_type is not None else 'mse'
        self.soft_uncertainty_weight = bool(getattr(self.cfg.method, 'soft_uncertainty_weight', False))
        self.uncertainty_min_weight = float(getattr(self.cfg.method, 'uncertainty_min_weight', 0.15))

        # Do not silently inherit MeanTeacher's late-stage rampdown unless explicitly configured
        if getattr(self.cfg.method, 'consistency_rampdown_start', None) is None:
            self.consistency_rampdown_start = 0

    _DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)

    def _estimate_teacher_uncertainty(self, unlabeled_volume: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform T stochastic forward passes through EMA Teacher to compute mean prediction and entropy.
        Temporarily enables Dropout layers on EMA Teacher (MC-Dropout) while keeping normalization
        layers in eval mode, then restores the original training flags.
        Returns:
            mean_prob: Tensor [B, C, D, H, W]
            uncertainty_entropy: Tensor [B, 1, D, H, W]
        """
        bs, _, d, h, w = unlabeled_volume.shape
        prob_accum = torch.zeros((bs, self.num_classes, d, h, w), device=self.device)

        dropout_states = [
            (module, module.training)
            for module in self.ema_model.modules()
            if isinstance(module, self._DROPOUT_TYPES)
        ]
        for module, _ in dropout_states:
            module.train(True)

        try:
            with torch.no_grad():
                for _ in range(self.mc_t):
                    noise = torch.randn_like(unlabeled_volume) * self.mc_noise_std
                    noise = torch.clamp(noise, -self.mc_noise_clamp, self.mc_noise_clamp)
                    perturbed_input = unlabeled_volume + noise

                    t_out = self.ema_model(perturbed_input)
                    t_logits = extract_logits(t_out)
                    prob_accum += F.softmax(t_logits, dim=1)
        finally:
            for module, was_training in dropout_states:
                module.train(was_training)

        mean_prob = prob_accum / float(self.mc_t)
        entropy = -torch.sum(mean_prob * torch.log(mean_prob + 1e-6), dim=1, keepdim=True)
        return mean_prob, entropy

    def train_step(
        self,
        sampled_batch: Dict,
        iter_num: int,
        mim_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        volume_batch = sampled_batch['image'].to(self.device)
        label_batch = sampled_batch['label'].to(self.device)

        # 1. Supervised loss on labeled partition (0..labeled_bs)
        labeled_volume = volume_batch[:self.labeled_bs]
        labeled_target = label_batch[:self.labeled_bs]

        student_lab_out = self.model(labeled_volume)
        lab_logits = extract_logits(student_lab_out)

        loss_ce = F.cross_entropy(lab_logits, labeled_target)
        loss_dice = self.dice_loss(lab_logits, labeled_target)
        loss_supervised = self.sup_ce_weight * loss_ce + self.sup_dice_weight * loss_dice

        # 2. Uncertainty-filtered consistency on unlabeled partition
        cur_epoch = iter_num / max(len(self.trainloader), 1)
        unlabeled_volume = volume_batch[self.labeled_bs:]
        if unlabeled_volume.shape[0] > 0:
            # Teacher Monte Carlo passes
            mean_t_prob, uncertainty = self._estimate_teacher_uncertainty(unlabeled_volume)

            # Progressive uncertainty threshold: tau = (0.75 + 0.25 * rampup) * ln(C) over max_iteration
            ramp_factor = compute_rampup_factor(
                iter_num, cur_epoch, self.uncertainty_rampup, "iter"
            )
            max_entropy = math.log(max(self.num_classes, 2))
            threshold_ratio = self.uncertainty_min_ratio + (self.uncertainty_max_ratio - self.uncertainty_min_ratio) * ramp_factor
            threshold = threshold_ratio * max_entropy
            if self.soft_uncertainty_weight:
                reliable_mask = (1.0 - uncertainty / max(max_entropy, 1e-6)).clamp(
                    min=self.uncertainty_min_weight, max=1.0
                )
            else:
                reliable_mask = (uncertainty < threshold).float()

            # Student forward on perturbed unlabeled volume
            if self.perturb_student:
                s_noise = torch.randn_like(unlabeled_volume) * self.student_noise_std
                s_scale = 1.0 + (torch.rand((unlabeled_volume.shape[0], 1, 1, 1, 1), device=self.device) * 2.0 - 1.0) * self.student_intensity_scale
                student_un_in = unlabeled_volume * s_scale + s_noise
            else:
                student_un_in = unlabeled_volume

            student_un_logits = extract_logits(self.model(student_un_in))
            student_un_prob = F.softmax(student_un_logits.float(), dim=1)
            mean_t_prob_f = mean_t_prob.float()

            # Uncertainty-filtered consistency: canonical MSE, class-balanced MSE, or BHSD-adapted Hybrid
            if self.uamt_consistency_type in ('hybrid', 'weighted_mse', 'class_balanced_mse'):
                sq_diff = ((student_un_prob - mean_t_prob_f) ** 2) * reliable_mask
                mask_sum = reliable_mask.sum(dim=(0, 2, 3, 4), dtype=torch.float32).clamp_min(1.0)
                mse_per_class = sq_diff.sum(dim=(0, 2, 3, 4), dtype=torch.float32) / mask_sum
                if self.class_weights is not None:
                    w = self.class_weights.view(-1).to(device=mse_per_class.device, dtype=mse_per_class.dtype)
                    loss_mse_cons = (mse_per_class * w).sum() / w.sum().clamp_min(1e-6)
                else:
                    loss_mse_cons = mse_per_class.mean()

                if self.uamt_consistency_type == 'hybrid':
                    loss_dice_cons = compute_soft_dice_consistency(
                        student_un_prob,
                        mean_t_prob_f,
                        num_classes=self.num_classes,
                        is_binary=self.is_binary,
                        conf_mask=reliable_mask,
                        batch_dice=self.batch_dice,
                        ddp=self.is_ddp,
                    )
                    loss_consistency = (
                        self.consistency_loss.weight_dice * loss_dice_cons
                        + self.consistency_loss.weight_mse * loss_mse_cons
                    )
                else:
                    loss_consistency = loss_mse_cons
            else:
                # Canonical Softmax MSE consistency filtered by reliable uncertainty mask
                diff_sq = (student_un_prob - mean_t_prob_f) ** 2
                mask_expanded = reliable_mask.expand_as(diff_sq)
                numerator = (diff_sq * mask_expanded).sum(dtype=torch.float32)
                denominator = mask_expanded.sum(dtype=torch.float32).clamp_min(1.0)
                loss_consistency = numerator / denominator
            reliable_fraction = float(reliable_mask.mean().item())
        else:
            loss_consistency = torch.tensor(0.0, device=self.device)
            reliable_fraction = 1.0

        # Current consistency weight with rampup and rampdown
        # Note: EMA Teacher is updated post-step via inherited MeanTeacherMethod.after_optimizer_step()
        cur_weight = self.get_current_consistency_weight(iter_num, cur_epoch)
        total_loss = loss_supervised + cur_weight * loss_consistency

        loss_dict = {
            "total": float(total_loss.item()),
            "supervised": float(loss_supervised.item()),
            "consistency": float(loss_consistency.item()),
            "weight": float(cur_weight),
            "ce": float(loss_ce.item()),
            "dice": float(loss_dice.item()),
            "reliable_mask_ratio": reliable_fraction,
        }
        return total_loss, loss_dict
