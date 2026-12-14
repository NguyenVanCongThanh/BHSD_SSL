"""DyCON (Assefa et al., CVPR 2025), adapted for binary BHSD without U labels."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def adaptive_beta(step, total, maximum=5.0, minimum=0.5):
    if total <= 0 or not 0 < minimum <= maximum:
        raise ValueError("Expected positive duration and 0 < beta_min <= beta_max")
    return maximum * (minimum / maximum) ** min(1., max(0., step / total))


def _prob_entropy(logits):
    logp = logits.float().log_softmax(dim=1)
    prob = logp.exp()
    return prob, -(prob * logp).sum(dim=1)


class UnCLoss(nn.Module):
    def forward(self, student, teacher, beta):
        with torch.autocast(student.device.type, enabled=False):
            ps, hs = _prob_entropy(student)
            pt, ht = _prob_entropy(teacher.detach())
            inv_weight = (beta * hs).exp() + (beta * ht).exp()
            distance = (ps - pt).square().sum(dim=1)
            loss = (distance / inv_weight + beta * (hs + ht)).mean()
            return loss, pt[:, 1], hs, ht


class FeCLoss(nn.Module):
    """Within-volume pairs on the native bottleneck grid, equations 3–6."""

    def __init__(self, temperature=0.6, gamma=2., confidence=0.8, max_samples=1024, top_k=8):
        super().__init__()
        if not (temperature > 0 and gamma >= 1 and 0.5 < confidence <= 1
                and max_samples >= 4 and top_k >= 1):
            raise ValueError("Invalid DyCON FeCL settings")
        self.temperature = temperature
        self.gamma = gamma
        self.confidence = confidence
        self.max_samples = max_samples
        self.top_k = top_k

    def _sample(self, scores):
        # A strong foreground voxel can represent a small bleed. A background
        # cell must be confident throughout. Ambiguous cells enter neither pool.
        half = self.max_samples // 2
        groups = []
        for mask in (scores >= self.confidence, scores <= 1 - self.confidence):
            idx = mask.nonzero(as_tuple=True)[0]
            if idx.numel() > half:
                idx = idx[torch.randperm(idx.numel(), device=idx.device)[:half]]
            groups.append(idx)
        return torch.cat(groups)

    def _pairs(self, student, teacher, labels, entropy):
        student = F.normalize(student, dim=-1)
        teacher = F.normalize(teacher, dim=-1)
        negative = labels[:, None] != labels[None, :]
        positive = (~negative).fill_diagonal_(False)
        cosine = (student @ student.T).clamp(-1., 1.)
        # Focal bases must be in [0, 1] independently of temperature.
        similarity = (cosine + 1.) * 0.5
        logits = cosine / self.temperature
        cross = (student @ teacher.T).masked_fill(~negative, -torch.inf)
        hard = cross.topk(min(self.top_k, len(labels)), dim=1).values
        hard_mean = hard.exp().sum(1) / hard.isfinite().sum(1).clamp_min(1)
        neg_weights = similarity.pow(self.gamma) * negative
        neg_mass = (neg_weights * (logits.exp() + hard_mean[:, None])).sum(1)
        pair_loss = torch.log1p(neg_mass[:, None] * (-logits).exp())
        focal = (1 - similarity).pow(self.gamma) * positive
        per_anchor = (pair_loss * focal).sum(1) / positive.sum(1).clamp_min(1)
        valid = positive.any(1) & negative.any(1)
        return (per_anchor * entropy.exp() * valid).sum() / valid.sum().clamp_min(1), valid.sum()

    def forward(self, student, teacher, teacher_fg, student_entropy):
        with torch.autocast(student.device.type, enabled=False):
            size = student.shape[2:]
            scores = F.adaptive_max_pool3d(teacher_fg.detach().unsqueeze(1), size).flatten(1)
            # Eq. 5 at T=1 reduces to softmax: the confidence offset cancels.
            entropy = F.adaptive_avg_pool3d(student_entropy.detach().unsqueeze(1), size)
            entropy = entropy.flatten(1) / math.log(2.)
            s = student.float().flatten(2).transpose(1, 2)
            t = teacher.detach().float().flatten(2).transpose(1, 2)
            # Every rank must backpropagate through the head, even with no pairs.
            loss = s.sum() * 0.
            anchors = s.new_zeros(())
            for i, score in enumerate(scores):
                idx = self._sample(score)
                labels = score[idx] >= self.confidence
                if idx.numel() < 3 or not labels.any() or labels.all():
                    continue
                term, count = self._pairs(s[i, idx], t[i, idx], labels, entropy[i, idx])
                loss = loss + term
                anchors = anchors + count
            return loss / len(s), anchors, (scores >= self.confidence).float().mean()
