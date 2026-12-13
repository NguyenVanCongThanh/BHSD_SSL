import math
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from core.config_parser import Config, load_config
from methods.base_method import BaseMethod
from methods.bcp import BCPMethod
from methods.mean_teacher import MeanTeacherMethod
from methods.uamt import UAMTMethod


class _TinySegNet(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv = nn.Conv3d(1, num_classes, kernel_size=1)
        self.drop = nn.Dropout3d(p=0.1)

    def forward(self, x):
        return self.drop(self.conv(x))


def _make_cfg(method_dict, num_classes=2):
    return Config({
        "experiment": {"task": "binary" if num_classes == 2 else "multiclass", "num_classes": num_classes, "seed": 1337},
        "model": {"name": "vnet", "in_channels": 1},
        "method": method_dict,
        "data": {"batch_size": 4, "labeled_bs": 2, "patch_size": [4, 4, 4]},
        "logging": {"val_interval": 500, "use_wandb": False},
    })


class TestRampupContracts(unittest.TestCase):
    def setUp(self):
        self._dl_patch = patch.object(
            BaseMethod, "setup_dataloaders", lambda s: setattr(s, "trainloader", [None] * 64)
        )
        self._log_patch = patch.object(BaseMethod, "setup_logging", lambda s: None)
        self._dl_patch.start()
        self._log_patch.start()

    def tearDown(self):
        self._dl_patch.stop()
        self._log_patch.stop()

    def test_uamt_mse_valid_element_normalization_and_empty_mask(self):
        cfg = _make_cfg({
            "name": "uamt",
            "max_iteration": 15000,
            "consistency": 0.1,
            "consistency_rampup": 2500.0,
            "consistency_rampup_unit": "iter",
            "mc_t": 2,
            "perturb_student": False,
        }, num_classes=2)
        uamt = UAMTMethod(_TinySegNet(2), cfg)

        # 4 voxels: 3 reliable (sum of diff_sq across 6 elements = 0.28), 1 unreliable
        mean_t_prob = torch.tensor([[[[[0.9, 0.8, 0.7, 0.5]]], [[[0.1, 0.2, 0.3, 0.5]]]]], dtype=torch.float32)
        student_logits = torch.zeros_like(mean_t_prob, requires_grad=True)
        # Construct student_prob via softmax, or test exact formula with controlled diff_sq:
        # Here we verify train_step end-to-end with mocked _estimate_teacher_uncertainty
        # and deterministic student output, plus direct empty-mask & full-mask checks.
        with patch.object(uamt, "_estimate_teacher_uncertainty") as mock_unc:
            # 3 reliable voxels (entropy=0.1) and 1 unreliable (entropy=10.0)
            unlab_prob = torch.tensor([[[[[0.8, 0.7, 0.6, 0.5]]], [[[0.2, 0.3, 0.4, 0.5]]]]], dtype=torch.float32)
            ent = torch.tensor([[[[[0.1, 0.1, 0.1, 10.0]]]]], dtype=torch.float32)
            mock_unc.return_value = (unlab_prob, ent)

            # Force student probs on unlabeled to known values so total diff_sq on 3 valid voxels = 0.28
            # voxel0: (0.8-0.5)^2 + (0.2-0.5)^2 = 0.18; voxel1: 0.08; voxel2: 0.02 -> sum = 0.28
            s_unlab_logits = torch.log(torch.tensor([[[[[0.5, 0.5, 0.5, 0.9]]], [[[0.5, 0.5, 0.5, 0.1]]]]], dtype=torch.float32))
            s_lab_logits = torch.zeros((2, 2, 1, 1, 4), dtype=torch.float32)
            with patch.object(uamt, "model", side_effect=[s_lab_logits, s_unlab_logits]):
                batch = {
                    "image": torch.zeros((4, 1, 1, 1, 4), dtype=torch.float32),
                    "label": torch.zeros((4, 1, 1, 4), dtype=torch.long),
                }
                _, loss_dict = uamt.train_step(batch, iter_num=2500)
                self.assertAlmostEqual(loss_dict["consistency"], 0.28 / 6.0, places=5)
                self.assertAlmostEqual(loss_dict["reliable_mask_ratio"], 0.75, places=5)

            # Empty mask: all entropies > threshold -> consistency=0.0, finite gradients
            ent_high = torch.full((1, 1, 1, 1, 4), 10.0, dtype=torch.float32)
            mock_unc.return_value = (unlab_prob, ent_high)
            batch = {
                "image": torch.zeros((4, 1, 1, 1, 4), dtype=torch.float32),
                "label": torch.zeros((4, 1, 1, 4), dtype=torch.long),
            }
            total_loss, loss_dict = uamt.train_step(batch, iter_num=2500)
            total_loss.backward()
            self.assertEqual(loss_dict["consistency"], 0.0)
            self.assertTrue(torch.isfinite(total_loss))

    def test_uamt_independent_schedules_and_no_silent_rampdown(self):
        cfg = load_config(config_path="configs/experiments/bhsd_uamt_vnet5_fsl_aligned_fold0.yaml")
        uamt = UAMTMethod(_TinySegNet(2), cfg)
        self.assertEqual(uamt.consistency_rampdown_start, 0)
        self.assertEqual(uamt.consistency_rampup, 2500.0)
        self.assertEqual(uamt.uncertainty_rampup, 15000.0)
        self.assertAlmostEqual(uamt.get_current_consistency_weight(2500, 2500 / 64), 0.1, places=6)
        self.assertAlmostEqual(uamt.get_current_consistency_weight(14000, 14000 / 64), 0.1, places=6)

    def test_mean_teacher_rampdown_fallback_disabled_by_default(self):
        cfg_omitted = _make_cfg({
            "name": "mean_teacher",
            "max_iteration": 15000,
            "consistency": 0.1,
            "consistency_rampup": 2500.0,
            "consistency_rampup_unit": "iter",
        })
        mt = MeanTeacherMethod(_TinySegNet(2), cfg_omitted)
        self.assertEqual(mt.consistency_rampdown_start, 0)
        self.assertAlmostEqual(mt.get_current_consistency_weight(14000, 14000 / 64), 0.1, places=6)

        cfg_explicit = _make_cfg({
            "name": "mean_teacher",
            "max_iteration": 15000,
            "consistency": 0.1,
            "consistency_rampup": 2500.0,
            "consistency_rampup_unit": "iter",
            "consistency_rampdown_start": 11000,
            "consistency_min_factor": 0.25,
        })
        mt_rd = MeanTeacherMethod(_TinySegNet(2), cfg_explicit)
        self.assertEqual(mt_rd.consistency_rampdown_start, 11000)
        self.assertAlmostEqual(mt_rd.get_current_consistency_weight(15000, 15000 / 64), 0.025, places=6)

    def test_bcp_constant_u_weight_when_rampup_zero(self):
        cfg = load_config(config_path="configs/experiments/bhsd_bcp_vnet5_fsl_aligned_fold0.yaml")
        bcp = BCPMethod(_TinySegNet(2), cfg)
        self.assertEqual(bcp.consistency_rampup, 0.0)
        self.assertEqual(bcp.get_current_u_weight(1), 0.5)
        self.assertEqual(bcp.get_current_u_weight(12000), 0.5)


if __name__ == "__main__":
    unittest.main()
