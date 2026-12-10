import ast
import copy
import json
import sys
import types
from pathlib import Path

import unittest
import tempfile
from unittest.mock import patch

from tools.generate_mean_teacher_notebook import build_mean_teacher_notebook
from tools.kaggle.resume import inject_resume, prepare_resume


def check_inject_resume_only_changes_training_cell():
    notebook = build_mean_teacher_notebook('binary')
    original = copy.deepcopy(notebook)
    inject_resume(notebook, 'klbm4ebr', 'best')
    changed = [i for i, (a, b) in enumerate(zip(original['cells'], notebook['cells'])) if a != b]
    assert len(changed) == 1
    source = ''.join(notebook['cells'][changed[0]]['source'])
    ast.parse(source)
    assert "prepare_resume('klbm4ebr', 'best', DATA_ROOT" in source
    assert source.index('base_args, resume_cfg') < source.index('train_cmd =')
    assert 'prepare_resume' not in json.dumps(original)


def check_prepare_resume_restores_source_config_and_owned_checkpoint(tmp_path):
    config = {'experiment': {'name': 'original', 'fold': 0, 'task': 'binary', 'num_classes': 2},
              'method': {'name': 'mean_teacher', 'max_iteration': 12000},
              'data': {'name': 'bhsd', 'task': 'binary', 'num_classes': 2,
                       'class_names': ['Background', 'Hemorrhage'], 'root_path': 'old', 'batch_size': 8}, 'logging': {},
              'model': {'name': 'vnet'},
              'model_spec': {'name': 'vnet', 'kwargs': {}},
              'resolved': {'batch_layout': {'world_size': 2}}}
    class Artifact:
        name = 'original_fold0_best:v27'
        metadata = {'iter_num': 7000}
        def download(self, root):
            Path(root).mkdir(parents=True)
            (Path(root) / 'best_model.pth').write_bytes(b'checkpoint')
            return root
    run = types.SimpleNamespace(config=config, state='crashed', logged_artifacts=lambda: [Artifact()])
    sys.modules['wandb'] = types.SimpleNamespace(Api=lambda: types.SimpleNamespace(run=lambda p: run))
    args, cfg = prepare_resume('klbm4ebr', 'best', '/input/data', tmp_path, 2)
    assert '--resume' in args and '--ddp' in args
    assert cfg['method']['max_iteration'] == 12000
    assert cfg['logging']['wandb_id'] == 'klbm4ebr'
    assert cfg['data']['root_path'] == '/input/data'
    assert config['data']['root_path'] == 'old'
    from core.config_parser import load_config
    loaded = load_config(config_path=args[1])
    assert loaded.logging.wandb_resume_new_run is False
    assert loaded.logging.resume_source.run.endswith('/klbm4ebr')
    assert (tmp_path / 'original/fold_0/checkpoint_latest.pth').read_bytes() == b'checkpoint'
    _, branch = prepare_resume('klbm4ebr', 'best', '/input/data', tmp_path, 2, 'new-run')
    assert branch['experiment']['name'].startswith('original_resume_')
    assert branch['experiment']['resume'] is True
    loaded_branch = load_config(config_path=str(tmp_path / branch['experiment']['name'] / 'fold_0/resume_config.yaml'))
    assert loaded_branch.logging.wandb_resume_new_run is True
    assert branch['logging']['wandb_id'] is None
    assert branch['logging']['wandb_resume_new_run'] is True
    assert branch['logging']['resume_source']['metadata']['iter_num'] == 7000
    assert (tmp_path / branch['experiment']['name'] / 'fold_0/checkpoint_latest.pth').read_bytes() == b'checkpoint'
    with unittest.TestCase().assertRaises(FileExistsError):
        prepare_resume('klbm4ebr', 'best', '/input/data', tmp_path, 2)
    with unittest.TestCase().assertRaisesRegex(ValueError, 'world size'):
        prepare_resume('klbm4ebr', 'best', '/input/data', tmp_path, 1)
    with unittest.TestCase().assertRaises(FileNotFoundError):
        prepare_resume('klbm4ebr', 'latest', '/input/data', tmp_path, 2)


class ResumeTests(unittest.TestCase):
    def test_inject(self):
        check_inject_resume_only_changes_training_cell()

    def test_prepare(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules):
            check_prepare_resume_restores_source_config_and_owned_checkpoint(Path(directory))

    def test_builder_fresh_resume_then_fresh(self):
        from tools.kaggle import notebook_builder
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(notebook_builder, 'RUNS_BASE_DIR', Path(directory)), \
                patch.object(notebook_builder.subprocess, 'run'):
            builder = notebook_builder.NotebookBuilder()
            folder = builder.build_bundle('mean_teacher', 'test_user')
            meta = json.loads((folder / 'kernel-metadata.json').read_text())
            code = folder / meta['code_file']
            fresh = code.read_bytes()
            self.assertNotIn(b'from tools.kaggle.resume import prepare_resume', fresh)
            self.assertNotIn(b'def prepare_resume', fresh)
            builder.build_bundle('mean_teacher', 'test_user', resume_run='klbm4ebr', resume_checkpoint='best')
            clean_resume = code.read_bytes()
            self.assertIn(b'from tools.kaggle.resume import prepare_resume', clean_resume)
            self.assertNotIn(b"Path('utils/wandb_manager.py').write_text", clean_resume)
            builder.build_bundle('mean_teacher', 'test_user', resume_run='klbm4ebr',
                                 resume_checkpoint='best', resume_mode='new-run', embed_local_patches=True)
            branch_nb = json.loads(code.read_text())
            branch_cell = next(''.join(c['source']) for c in branch_nb['cells']
                               if 'def prepare_resume' in ''.join(c.get('source', [])))
            ast.parse(branch_cell)
            self.assertIn('resume_mode=\'new-run\'', branch_cell)
            self.assertIn('local_patches_embedded=True', branch_cell)
            self.assertIn("Path('utils/wandb_manager.py').write_text", branch_cell)
            builder.build_bundle('mean_teacher', 'test_user')
            self.assertEqual(code.read_bytes(), fresh)
            with self.assertRaises(ValueError):
                builder.build_bundle('mean_teacher', 'test_user', resume_checkpoint='best')
            with self.assertRaises(ValueError):
                builder.build_bundle('mean_teacher', 'test_user', embed_local_patches=True)
            with self.assertRaises(ValueError):
                builder.build_bundle('pick', 'test_user', resume_run='klbm4ebr')


    def test_new_segment_initializes_fresh_tracking_identity(self):
        from utils.wandb_manager import WandbManager
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules):
            run = types.SimpleNamespace(id='new-id', entity='team', define_metric=Mock())
            sdk = types.SimpleNamespace(init=Mock(return_value=run))
            sys.modules['wandb'] = sdk
            manager = WandbManager.__new__(WandbManager)
            manager.cfg = types.SimpleNamespace(
                experiment=types.SimpleNamespace(resume=True, name='branch'),
                method=types.SimpleNamespace(name='mean_teacher'),
                logging=types.SimpleNamespace(wandb_resume_new_run=True, wandb_id=None))
            manager.cfg.to_dict = lambda: {}
            manager.run_name = None
            manager.fold = 0
            manager.project = 'project'
            manager.entity = 'team'
            manager.mode = 'online'
            manager.run = None
            manager.identity_path = Path(directory) / 'wandb_run.json'
            manager._resume_identity = Mock(side_effect=AssertionError('Must not inherit source ID'))
            manager._init_wandb()
            self.assertEqual(sdk.init.call_args.kwargs['resume'], 'never')
            self.assertNotIn('id', sdk.init.call_args.kwargs)
            self.assertEqual(json.loads(manager.identity_path.read_text())['id'], 'new-id')

    def test_bundle_replaces_stale_schema_before_resume_preparation(self):
        import os
        from core.config_parser import validate_config
        for mode in ('same-run', 'new-run'):
            notebook = build_mean_teacher_notebook('binary')
            inject_resume(notebook, 'klbm4ebr', 'best', mode, embed_local_patches=True)
            cell = next(''.join(c['source']) for c in notebook['cells']
                        if 'def prepare_resume' in ''.join(c.get('source', [])))
            preamble = cell.split('def prepare_resume', 1)[0]
            # Only execute staging lines, not training-cell setup or network calls.
            preamble = preamble[preamble.index('from pathlib import Path\n'):]
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'core').mkdir()
                (root / 'utils').mkdir()
                (root / 'core/config_parser.py').write_text('# stale GitHub schema')
                previous = Path.cwd()
                try:
                    os.chdir(root)
                    exec(compile(preamble, '<bundle-preamble>', 'exec'), {})
                finally:
                    os.chdir(previous)
                import importlib.util
                spec = importlib.util.spec_from_file_location('staged_schema', root / 'core/config_parser.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.validate_config({'experiment': {'resume': True}, 'logging': {
                    'wandb_resume_new_run': mode == 'new-run', 'resume_source': {'run': 'source'}}})
                self.assertIn('wandb_resume_new_run', (root / 'utils/wandb_manager.py').read_text())
        with self.assertRaisesRegex(ValueError, 'Unknown parameter'):
            validate_config({'logging': {'misspelled_parameter': True}})
        with self.assertRaisesRegex(ValueError, 'must be boolean'):
            validate_config({'logging': {'wandb_resume_new_run': 'true'}})
        with self.assertRaisesRegex(ValueError, 'requires experiment.resume'):
            validate_config({'logging': {'wandb_resume_new_run': True}})


    def test_custom_slug_uses_matching_title_without_changing_default(self):
        from tools.kaggle import notebook_builder
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(notebook_builder, 'RUNS_BASE_DIR', Path(directory)), \
                patch.object(notebook_builder.subprocess, 'run'):
            builder = notebook_builder.NotebookBuilder()
            folder = builder.build_bundle('mean_teacher', 'test_user',
                                          custom_slug='bhsd-resume-same-run')
            metadata = json.loads((folder / 'kernel-metadata.json').read_text())
            self.assertEqual(metadata['id'], 'test_user/bhsd-resume-same-run')
            self.assertEqual(metadata['title'], 'bhsd-resume-same-run')
            builder.build_bundle('mean_teacher', 'test_user',
                                 custom_slug='custom', custom_title='Explicit title')
            self.assertEqual(json.loads((folder / 'kernel-metadata.json').read_text())['title'], 'Explicit title')
            builder.build_bundle('mean_teacher', 'test_user')
            self.assertEqual(json.loads((folder / 'kernel-metadata.json').read_text())['title'],
                             builder.get_notebook_spec('mean_teacher')['title'])

    def test_prepare_resume_lr_and_iteration_guards(self):
        def make_run(max_iter=15000, lr_max_iter=15000, iter_num=15000):
            config = {
                'experiment': {'name': 'src', 'fold': 0, 'task': 'binary', 'num_classes': 2},
                'method': {'name': 'supervised', 'max_iteration': max_iter, 'lr_scheduler': 'poly'},
                'data': {'name': 'bhsd', 'task': 'binary', 'num_classes': 2,
                         'class_names': ['Background', 'Hemorrhage'], 'root_path': 'old', 'batch_size': 4},
                'logging': {},
                'model': {'name': 'vnet'},
                'model_spec': {'name': 'vnet', 'kwargs': {}},
                'resolved': {'batch_layout': {'world_size': 2}},
            }
            if lr_max_iter is not None:
                config['method']['lr_max_iteration'] = lr_max_iter

            class Artifact:
                name = 'src_fold0_latest:v1'
                metadata = {'iter_num': iter_num}

                def download(self, root):
                    Path(root).mkdir(parents=True)
                    (Path(root) / 'checkpoint_latest.pth').write_bytes(b'ckpt')
                    return root

            return types.SimpleNamespace(config=config, state='finished', logged_artifacts=lambda: [Artifact()])

        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules):
            tmp_path = Path(directory)
            # 1) same-run rejects changing lr_max_iteration
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: make_run(9500, 25000, 9500))
            )
            with self.assertRaisesRegex(ValueError, "same-run"):
                prepare_resume('run1', 'latest', '/input/data', tmp_path / 't1', 2, 'same-run',
                               max_iteration=25000, lr_max_iteration=15000)

            # 2) same-run locks lr_max_iteration to source_max_iteration when source lr_max_iteration is None
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: make_run(9500, None, 5000))
            )
            _, locked_cfg = prepare_resume('run2', 'latest', '/input/data', tmp_path / 't2', 2, 'same-run',
                                           max_iteration=25000)
            self.assertEqual(locked_cfg['method']['max_iteration'], 25000)
            self.assertEqual(locked_cfg['method']['lr_max_iteration'], 9500)

            # 3) Reject max_iteration <= source_iter_num
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: make_run(15000, 25000, 15000))
            )
            with self.assertRaisesRegex(ValueError, "max_iteration"):
                prepare_resume('run3', 'latest', '/input/data', tmp_path / 't3', 2, 'same-run',
                               max_iteration=15000)

            # 4) Reject lr_max_iteration <= source_iter_num for poly/cosine
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: make_run(15000, 15000, 15000))
            )
            with self.assertRaisesRegex(ValueError, "lr_max_iteration"):
                prepare_resume('run4', 'latest', '/input/data', tmp_path / 't4', 2, 'same-run',
                               max_iteration=25000)

            # 5) new-run allows overriding lr_max_iteration > source_iter_num
            _, new_cfg = prepare_resume('run5', 'latest', '/input/data', tmp_path / 't5', 2, 'new-run',
                                        max_iteration=25000, lr_max_iteration=25000)
            self.assertEqual(new_cfg['method']['max_iteration'], 25000)
            self.assertEqual(new_cfg['method']['lr_max_iteration'], 25000)

    def test_bcp_resume_stages_pretrain_and_selftrain(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules):
            tmp_path = Path(directory)
            base_cfg = {
                'experiment': {'name': 'bcp_exp', 'fold': 0, 'task': 'binary', 'num_classes': 2, 'phase': 'all'},
                'method': {'name': 'bcp', 'pre_max_iteration': 3000, 'self_max_iteration': 12000, 'max_iteration': 15000},
                'data': {'name': 'bhsd', 'task': 'binary', 'num_classes': 2,
                         'class_names': ['Background', 'Hemorrhage'], 'root_path': 'old', 'batch_size': 8},
                'logging': {},
                'model': {'name': 'vnet'},
                'model_spec': {'name': 'vnet', 'kwargs': {}},
                'resolved': {'batch_layout': {'world_size': 2}},
            }

            class FakeArtifact:
                def __init__(self, name, filename, content):
                    self.name = name
                    self.metadata = {'iter_num': 3000}
                    self._filename = filename
                    self._content = content

                def download(self, root):
                    p = Path(root) / self.name.replace(':', '_')
                    p.mkdir(parents=True, exist_ok=True)
                    (p / self._filename).write_bytes(self._content)
                    return str(p)

            pre_arts = [
                FakeArtifact('bcp_exp_pretrain_fold0_latest:v1', 'checkpoint_latest.pth', b'pre_latest'),
                FakeArtifact('bcp_exp_pretrain_fold0_best:v1', 'best_model.pth', b'pre_best'),
            ]
            run_pre = types.SimpleNamespace(
                config=base_cfg, state='crashed', name='bcp_exp', logged_artifacts=lambda: pre_arts
            )
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: run_pre)
            )
            args, cfg = prepare_resume('entity/BHSD_BCP/haeomtpd', 'latest', '/input/data', tmp_path / 's1', 2)
            self.assertIn('--resume', args)
            self.assertEqual((tmp_path / 's1/bcp_exp/fold_0/pre_train/checkpoint_latest.pth').read_bytes(), b'pre_latest')
            self.assertEqual((tmp_path / 's1/bcp_exp/fold_0/pre_train/best_model.pth').read_bytes(), b'pre_best')
            self.assertFalse((tmp_path / 's1/bcp_exp/fold_0/self_train/checkpoint_latest.pth').exists())

            self_arts = pre_arts + [
                FakeArtifact('bcp_exp_self_fold0_latest:v2', 'checkpoint_latest.pth', b'self_latest'),
            ]
            run_self = types.SimpleNamespace(
                config=base_cfg, state='crashed', name='bcp_exp', logged_artifacts=lambda: self_arts
            )
            sys.modules['wandb'] = types.SimpleNamespace(
                Api=lambda: types.SimpleNamespace(run=lambda p: run_self)
            )
            prepare_resume('entity/BHSD_BCP/haeomtpd2', 'latest', '/input/data', tmp_path / 's2', 2)
            self.assertEqual((tmp_path / 's2/bcp_exp/fold_0/self_train/checkpoint_latest.pth').read_bytes(), b'self_latest')
