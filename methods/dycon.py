"""DyCON for binary BHSD. Reuse MT optimization, EMA validation and resume."""
import torch
import torch.nn.functional as F

from core.registry import METHODS
from losses.dycon import FeCLoss, UnCLoss, adaptive_beta
from methods.mean_teacher import MeanTeacherMethod


@METHODS.register("dycon")
class DyCONMethod(MeanTeacherMethod):
    REQUIRED_MODEL_CAPABILITIES = {"segmentation", "contrastive"}
    DEFAULT_MODEL_ALIAS = {"vnet": "dycon_vnet"}

    def __init__(self, model, cfg):
        super().__init__(model, cfg)
        m = cfg.method
        self.uncl = UnCLoss()
        self.fecl = FeCLoss(m.fecl_temperature, m.fecl_gamma, m.fecl_confidence,
                           m.fecl_max_samples, m.fecl_top_k)

    def train_step(self, sampled_batch, iter_num, mim_mask=None):
        m = self.cfg.method
        n = self.labeled_bs
        x = sampled_batch["image"].to(self.device)
        y = sampled_batch["label"][:n].to(self.device)
        with torch.no_grad():
            teacher = self.ema_model(x[n:], return_embeddings=True)
        # Keep the same spatial coordinates and student perturbation as MT.
        if self.perturb_student:
            noise = torch.randn_like(x) * self.student_noise_std
            scale = 1 + (2 * torch.rand((len(x), 1, 1, 1, 1), device=x.device) - 1) * self.student_intensity_scale
            x = x * scale + noise
        student = self.model(x, return_embeddings=True)
        logits = student["seg"]
        sup = (self.sup_ce_weight * F.cross_entropy(logits[:n], y)
               + self.sup_dice_weight * self.dice_loss(logits[:n], y))

        beta = adaptive_beta(iter_num, m.max_iteration, m.beta_max, m.beta_min)
        uncl, fg, hs, ht = self.uncl(logits[n:], teacher["seg"], beta)
        if m.fecl_weight:
            fecl, anchors, coverage = self.fecl(
                student["embeddings"][n:], teacher["embeddings"], fg, hs)
        else:
            fecl = student["embeddings"].float().sum() * 0.
            anchors = coverage = fecl.detach()
        weight = self.get_current_consistency_weight(iter_num, iter_num / max(len(self.trainloader), 1))
        consistency = m.uncl_weight * uncl + m.fecl_weight * fecl
        total = sup + weight * consistency
        return total, {
            "total": total.item(), "supervised": sup.item(), "consistency": consistency.item(),
            "weight": weight, "beta": beta, "uncl": uncl.item(), "fecl": fecl.item(),
            "fecl_valid_anchors": anchors.item(), "fecl_fg_fraction": coverage.item(),
            "fecl_skipped": float(anchors.item() == 0),
            "student_entropy": hs.mean().item(), "teacher_entropy": ht.mean().item(),
        }
