"""Unit tests for DataLoader/Sampler/Transform/Sliding-Window speed optimizations."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from core.batching import resolve_batch_layout
from core.config_parser import Config
from data.dataloader_factory import build_bhsd_dataloaders, build_bhsd_transforms
from data.samplers import TwoStreamBatchSampler, DistributedTwoStreamBatchSampler
from evaluation.sliding_window import sliding_window_inference_3d


class TestSamplerBatchesPerEpoch(unittest.TestCase):
    def test_two_stream_legacy_and_expanded(self):
        primary = list(range(8))
        secondary = list(range(8, 40))

        # Legacy behavior when batches_per_epoch=None
        s_legacy = TwoStreamBatchSampler(primary, secondary, batch_size=16, secondary_batch_size=13)
        self.assertEqual(len(s_legacy), 2)
        self.assertEqual(len(list(s_legacy)), 2)

        # Expanded epoch for continuous prefetching
        s_exp = TwoStreamBatchSampler(
            primary, secondary, batch_size=16, secondary_batch_size=13, batches_per_epoch=20
        )
        self.assertEqual(len(s_exp), 20)
        batches = list(s_exp)
        self.assertEqual(len(batches), 20)
        for b in batches:
            self.assertEqual(len(b), 16)
            self.assertTrue(all(idx in primary for idx in b[:3]))
            self.assertTrue(all(idx in secondary for idx in b[3:]))

    def test_distributed_two_stream_disjoint_and_expanded(self):
        primary = list(range(8))
        secondary = list(range(8, 154))

        # Legacy: 8 // 2 = 4 per rank, 4 // 3 = 1 batch/epoch
        s0_legacy = DistributedTwoStreamBatchSampler(
            primary, secondary, batch_size=16, secondary_batch_size=13,
            num_replicas=2, rank=0, seed=1337
        )
        self.assertEqual(len(s0_legacy), 1)
        self.assertEqual(len(list(s0_legacy)), 1)

        # Expanded: 32 batches/epoch with disjoint rank partitions on every cycle
        s0 = DistributedTwoStreamBatchSampler(
            primary, secondary, batch_size=16, secondary_batch_size=13,
            num_replicas=2, rank=0, seed=1337, batches_per_epoch=32
        )
        s1 = DistributedTwoStreamBatchSampler(
            primary, secondary, batch_size=16, secondary_batch_size=13,
            num_replicas=2, rank=1, seed=1337, batches_per_epoch=32
        )
        self.assertEqual(len(s0), 32)
        self.assertEqual(len(s1), 32)
        b0_list = list(s0)
        b1_list = list(s1)
        self.assertEqual(len(b0_list), 32)
        self.assertEqual(len(b1_list), 32)
        for b0, b1 in zip(b0_list, b1_list):
            self.assertEqual(len(b0), 16)
            self.assertEqual(len(b1), 16)
            self.assertTrue(set(b0[:3]).isdisjoint(set(b1[:3])))
            self.assertTrue(set(b0[3:]).isdisjoint(set(b1[3:])))

    def test_dataloader_factory_auto_expands_tiny_ssl_epoch(self):
        cfg = Config({
            'data': {
                'batch_size': 32,
                'labeled_bs': 6,
                'labelnum': 8,
                'max_samples': 50,
                'extended_aug': False,
                'num_workers': 2,
                'cache_in_ram': False,
            },
            'method': {'name': 'swdl'},
            'experiment': {'seed': 1337},
        })
        layout = resolve_batch_layout(32, 6, 2, 'swdl')
        mock_train = TensorDataset(torch.arange(50))
        mock_train.image_list = [f'tr_{i}' for i in range(50)]
        mock_val = TensorDataset(torch.arange(5))
        mock_val.image_list = [f'va_{i}' for i in range(5)]

        def fake_build(name, **kwargs):
            return mock_train if kwargs.get('split') == 'train' else mock_val

        with patch('data.dataloader_factory.DATASETS.build', side_effect=fake_build):
            bundle = build_bhsd_dataloaders(
                cfg=cfg, batch_layout=layout, dataset_name='bhsd', fold=0,
                is_ddp=True, rank=0, world_size=2, patch_size=(16, 64, 64),
                num_classes=2, is_binary=True, class_names=['BG', 'Hem'],
            )
        self.assertEqual(len(bundle.trainloader), 64)

        # Explicit batches_per_epoch=0 disables expansion
        cfg_disabled = Config({
            'data': {
                'batch_size': 32,
                'labeled_bs': 6,
                'labelnum': 8,
                'max_samples': 50,
                'extended_aug': False,
                'num_workers': 2,
                'batches_per_epoch': 0,
                'cache_in_ram': False,
            },
            'method': {'name': 'swdl'},
            'experiment': {'seed': 1337},
        })
        with patch('data.dataloader_factory.DATASETS.build', side_effect=fake_build):
            bundle_disabled = build_bhsd_dataloaders(
                cfg=cfg_disabled, batch_layout=layout, dataset_name='bhsd', fold=0,
                is_ddp=True, rank=0, world_size=2, patch_size=(16, 64, 64),
                num_classes=2, is_binary=True, class_names=['BG', 'Hem'],
            )
        self.assertEqual(len(bundle_disabled.trainloader), 1)


class TestUnlabeledTransformFastPath(unittest.TestCase):
    def test_nnunet_pipeline_unlabeled_matches_labeled_image_and_zero_label(self):
        patch_size = (16, 64, 64)
        pipeline = build_bhsd_transforms(
            patch_size=patch_size,
            extended_aug=True,
            foreground_prob=0.5,
            aug_preset='nnunet',
        )
        rng = np.random.RandomState(7)
        vol = rng.randn(24, 96, 96).astype(np.float32)
        zero_lbl = np.zeros((24, 96, 96), dtype=np.uint8)

        np.random.seed(123)
        out_unlab = pipeline({'image': vol.copy(), 'label': zero_lbl.copy(), '_is_unlabeled': True})

        self.assertNotIn('_is_unlabeled', out_unlab)
        self.assertEqual(tuple(out_unlab['image'].shape), (1, 16, 64, 64))
        self.assertEqual(tuple(out_unlab['label'].shape), (16, 64, 64))
        self.assertEqual(int(out_unlab['label'].sum().item()), 0)
        self.assertTrue(torch.isfinite(out_unlab['image']).all())


class TestBatchedSlidingWindow(unittest.TestCase):
    def test_batched_sliding_window_matches_bs1_exactly(self):
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Conv3d(1, 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(4, 2, kernel_size=1),
        ).eval()

        rng = np.random.RandomState(0)
        image = rng.randn(20, 40, 40).astype(np.float32)
        patch_size = (8, 16, 16)

        for use_gaussian in (True, False):
            pred_bs1 = sliding_window_inference_3d(
                model, image, num_classes=2, patch_size=patch_size,
                stride_z=4, stride_xy=8, use_amp=False, device=torch.device('cpu'),
                use_gaussian=use_gaussian, use_tta=False, sw_batch_size=1,
            )
            pred_bs16 = sliding_window_inference_3d(
                model, image, num_classes=2, patch_size=patch_size,
                stride_z=4, stride_xy=8, use_amp=False, device=torch.device('cpu'),
                use_gaussian=use_gaussian, use_tta=False, sw_batch_size=16,
            )
            pred_auto = sliding_window_inference_3d(
                model, image, num_classes=2, patch_size=patch_size,
                stride_z=4, stride_xy=8, use_amp=False, device=torch.device('cpu'),
                use_gaussian=use_gaussian, use_tta=False, sw_batch_size=None,
            )
            np.testing.assert_array_equal(pred_bs1, pred_bs16)
            np.testing.assert_array_equal(pred_bs1, pred_auto)

    def test_batched_sliding_window_tta_matches_bs1(self):
        torch.manual_seed(42)
        model = nn.Conv3d(1, 2, kernel_size=3, padding=1).eval()
        image = np.random.RandomState(1).randn(12, 24, 24).astype(np.float32)
        pred_1 = sliding_window_inference_3d(
            model, image, num_classes=2, patch_size=(8, 16, 16),
            stride_z=4, stride_xy=8, use_amp=False, device=torch.device('cpu'),
            use_gaussian=True, use_tta=True, sw_batch_size=1,
        )
        pred_8 = sliding_window_inference_3d(
            model, image, num_classes=2, patch_size=(8, 16, 16),
            stride_z=4, stride_xy=8, use_amp=False, device=torch.device('cpu'),
            use_gaussian=True, use_tta=True, sw_batch_size=8,
        )
        np.testing.assert_array_equal(pred_1, pred_8)


if __name__ == '__main__':
    unittest.main()
