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
            threshold_ratio = self.uncertainty_min_ratio + (self.uncertainty_max_ratio - self.uncertainty_min_ratio) * ramp_factor
            threshold = threshold_ratio * math.log(max(self.num_classes, 2))
            reliable_mask = (uncertainty < threshold).float()

            # Student forward on perturbed unlabeled volume
            if self.perturb_student:
                s_noise = torch.randn_like(unlabeled_volume) * self.student_noise_std
                s_scale = 1.0 + (torch.rand((unlabeled_volume.shape[0], 1, 1, 1, 1), device=self.device) * 2.0 - 1.0) * self.student_intensity_scale
                student_un_in = unlabeled_volume * s_scale + s_noise
            else:
                student_un_in = unlabeled_volume

            student_un_logits = extract_logits(self.model(student_un_in))
            student_un_prob = F.softmax(student_un_logits, dim=1)

            # Softmax MSE consistency filtered by reliable uncertainty mask (per valid element)
            diff_sq = (student_un_prob - mean_t_prob) ** 2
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
