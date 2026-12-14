"""DyCON-BHSD integration on synthetic volumes, without data or cloud credentials."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from core.config_parser import load_config
from core.model_builder import build_model_from_spec, model_spec_from_config
from losses.dycon import FeCLoss, UnCLoss, adaptive_beta
from methods.dycon import DyCONMethod
from models.backbones.vnet import VNet
from tools.kaggle.notebook_builder import NotebookBuilder
from tools.kaggle.render_notebook import NotebookRenderOptions
from utils.evaluation_checkpoint import build_evaluation_model

PRESET = "configs/experiments/bhsd_dycon_vnet5_fsl_aligned_fold0.yaml"


def _trainer(directory):
    cfg = load_config(config_path=PRESET)
    cfg.experiment.exp_dir = directory
    cfg.model.n_filters = 2
    cfg.model.projection_dim = 8
    cfg.model_spec = model_spec_from_config(cfg.to_dict(), 2)
    with patch("torch.cuda.is_available", return_value=False), \
         patch.object(DyCONMethod, "setup_dataloaders"), patch.object(DyCONMethod, "setup_logging"):
        trainer = DyCONMethod(build_model_from_spec(cfg.model_spec), cfg)
    trainer.trainloader = [None]
    trainer.wandb_manager = SimpleNamespace(enabled=False)
    return trainer


def _batch(n):
    return {"image": torch.randn(n, 1, 8, 32, 32),
            "label": torch.randint(2, (n, 8, 32, 32))}


def _teacher_mask(rank):
    def hook(module, args, output):
        logits = output["seg"]
        logits.zero_()
        logits[:, 0] = 10
        if rank == 0:
            logits[:, 1, :, :, :16] = 20
    return hook


def _ddp_worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(directory, "sync").as_uri(),
                            rank=rank, world_size=2)
    try:
        trainer = _trainer(directory)
        trainer.ema_model.register_forward_hook(_teacher_mask(rank))
        for step in range(2):
            _, logs = trainer.optimize_batch(_batch(4), step)
            assert logs["fecl_skipped"] == rank
        assert trainer.successful_updates == 2
        for net in (trainer.model.module, trainer.ema_model):
            weight = net.projection[0].weight.detach()
            ref = weight.clone()
            dist.broadcast(ref, src=0)
            torch.testing.assert_close(weight, ref)
    finally:
        dist.destroy_process_group()


class TestDyCON(unittest.TestCase):
    def test_presets_and_kaggle(self):
        mt = load_config(config_path=PRESET.replace("_dycon_", "_mt_"))
        with tempfile.TemporaryDirectory() as tmp, patch("tools.kaggle.notebook_builder.RUNS_BASE_DIR", Path(tmp)):
            for n in (8, 31):
                cfg = load_config(config_path=PRESET, method_config="dycon", cli_args=["--labelnum", str(n)])
                self.assertEqual(cfg.data.labelnum, n)
                for key, value in mt.data.items():
                    if key != "labelnum":
                        self.assertEqual(cfg.data[key], value)
                for key in ("optimizer", "base_lr", "max_iteration", "sup_dice_weight", "sup_ce_weight",
                            "lr_scheduler", "lr_max_iteration", "batch_dice", "weight_decay", "momentum"):
                    self.assertEqual(cfg.method[key], mt.method[key])
                self.assertTrue(cfg.experiment.amp)
                self.assertEqual(cfg.experiment.seed, 1337)
                spec = model_spec_from_config(cfg.to_dict(), 2)
                self.assertEqual(spec["name"], "dycon_vnet")
                opts = NotebookRenderOptions(labelnum=n)
                bundle = NotebookBuilder().build_bundle("dycon", "local-test", render_options=opts)
                nb = json.loads(next(bundle.glob("*.ipynb")).read_text())
                code = "".join("".join(c["source"]) for c in nb["cells"])
                for expected in (PRESET, f"LABELNUM = {n}\n", 'METHOD_NAME = "dycon"', "--ddp", "train.py"):
                    self.assertIn(expected, code)
        self.assertEqual(model_spec_from_config(mt.to_dict(), 2)["name"], "vnet")
        with self.assertRaises(ValueError):
            load_config(config_path=PRESET.replace("_dycon_", "_mt_"), cli_args=["--method.fecl_weight", "1"])
        with self.assertRaises(ValueError):
            load_config(config_path=PRESET, cli_args=["--experiment.task", "multiclass"])

    def test_inference_matches_vnet(self):
        cfg = load_config(config_path=PRESET)
        spec = model_spec_from_config(cfg.to_dict(), 2)
        torch.manual_seed(42)
        model = build_model_from_spec(spec).eval()
        params = spec["kwargs"].copy()
        params.pop("projection_dim")
        torch.manual_seed(42)
        baseline = VNet(**params).eval()
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), 10707154)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 10970834)
        x = _batch(1)["image"]
        with torch.no_grad(), patch.object(model.projection, "forward", side_effect=AssertionError):
            torch.testing.assert_close(model(x), baseline(x), rtol=0, atol=0)

    def test_losses(self):
        self.assertEqual(adaptive_beta(0, 15000), 5.)
        self.assertEqual(adaptive_beta(15000, 15000), .5)
        logits = torch.zeros(2, 2, 2, 2, 2, requires_grad=True)
        teacher = logits.detach().clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, _, _, _ = UnCLoss()(logits, teacher, 2.)
        self.assertAlmostEqual(loss.item(), 4 * torch.log(torch.tensor(2.)).item(), places=5)
        loss.backward()
        self.assertIsNone(teacher.grad)
        for value in (0., .5, 1.):
            z = torch.randn(1, 4, 2, 2, 2, requires_grad=True)
            fg = torch.full((1, 2, 2, 2), value)
            loss, anchors, _ = FeCLoss()(z, z, fg, fg)
            self.assertEqual((loss.item(), anchors.item()), (0., 0.))
            loss.backward()
            torch.testing.assert_close(z.grad, torch.zeros_like(z))

    def test_step_no_leakage_amp_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = _trainer(tmp)
            trainer.ema_model.register_forward_hook(_teacher_mask(0))
            batch = _batch(8)
            torch.manual_seed(33)
            loss, logs = trainer.train_step(batch, 50)
            self.assertGreater(logs["fecl"], 0.)
            batch["label"][4:] = 999
            torch.manual_seed(33)
            torch.testing.assert_close(trainer.train_step(batch, 50)[0], loss)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                mixed, _ = trainer.train_step(batch, 50)
            self.assertTrue(trainer.apply_gradients(mixed, 50))
            student = trainer.model.projection[0].weight
            ema = trainer.ema_model.projection[0].weight
            self.assertGreater(student.grad.norm().item(), 0.)
            self.assertIsNone(ema.grad)
            saved = student.detach().clone(), ema.clone()
            path = str(Path(tmp, "latest.pth"))
            trainer.save_checkpoint(path, 51, .7)
            evaluated, _, _ = build_evaluation_model(path, None, "vnet", 2, task="binary", fold=0)
            torch.testing.assert_close(evaluated.projection[0].weight, saved[1])
            with torch.no_grad():
                student.zero_()
                ema.zero_()
            self.assertEqual(trainer.load_checkpoint(path), (51, .7))
            torch.testing.assert_close(student, saved[0])
            torch.testing.assert_close(ema, saved[1])

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_ddp_asymmetric_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(_ddp_worker, args=(tmp,), nprocs=2)
