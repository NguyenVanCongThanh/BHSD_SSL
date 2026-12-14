"""Validate the v2 training presets together with the Kaggle overrides."""
import json
import unittest
from pathlib import Path

import models  # Register model builders.
from core.config_parser import load_config
from core.model_builder import build_model_from_spec, model_spec_from_config
from tools.kaggle.render_notebook import NotebookRenderOptions, render_training_notebook


class BinaryBenchmarkTest(unittest.TestCase):
    def test_binary_matrix(self):
        manifest = json.loads(Path("docs/agent/official_runs_manifest.json").read_text())
        runs = [r for r in manifest["official_runs"] if r["task"] == "binary"]
        methods = {"supervised", "mean_teacher", "uamt", "cps", "bcp", "swdl", "lefed"}
        self.assertCountEqual([(r["method"], r["labelnum"]) for r in runs],
                              [(m, n) for m in methods for n in (8, 31)])
        for run in runs:
            method, n = run["method"], run["labelnum"]
            with self.subTest(run=run["run_id"]):
                opts = NotebookRenderOptions(setting=run["setting"], task="binary",
                                             labelnum=n, max_iteration=15000)
                nb = render_training_notebook(method, opts)
                source = "".join("".join(cell["source"]) for cell in nb["cells"])
                batch = 4 if method == "supervised" else 8
                for key, value in dict(CONFIG_FILE=run["config_file"], LABELNUM=n,
                                       MAX_SAMPLES=154, BATCH_SIZE=batch, LABELED_BS=4,
                                       LABELED_SAMPLING="stratified", VAL_INTERVAL=500,
                                       MAX_ITER=15000).items():
                    self.assertIn(f"{key} = {json.dumps(value)}\n", source)

                cfg = load_config(config_path=run["config_file"], method_config=method,
                                  cli_args=["--labelnum", str(n), "--max_iteration", "15000"])
                self.assertEqual(cfg.data.labelnum, n)
                self.assertEqual(cfg.data.batch_size, batch)
                self.assertEqual(list(cfg.data.patch_size), [32, 256, 256])
                self.assertEqual(cfg.experiment.seed, 1337)
                self.assertTrue(cfg.experiment.amp)
                if method != "lefed":
                    self.assertTrue(cfg.experiment.deterministic)
                self.assertFalse(cfg.data.aug_mirror_z)
                self.assertEqual(cfg.data.foreground_prob, 0.5)
                self.assertEqual(cfg.data.aug_preset, "nnunet")
                if method in ("lefed", "swdl"):
                    continue
                self.assertFalse(cfg.method.batch_dice)
                self.assertEqual((cfg.method.sup_ce_weight, cfg.method.sup_dice_weight), (0.5, 0.5))
                self.assertEqual(cfg.model.has_dropout, method == "uamt")
                if method == "bcp":
                    self.assertEqual((cfg.method.pre_max_iteration, cfg.method.self_max_iteration),
                                     (3000, 12000))
                if n == 8:
                    model = build_model_from_spec(model_spec_from_config(cfg.to_dict(), 2))
                    self.assertEqual(sum(p.numel() for p in model.parameters()), 10707154)
