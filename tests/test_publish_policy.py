"""Keep reusable source/config assets publishable and local research artifacts out."""
import unittest

from tools.check_publish import allowed


class PublicationPolicyTests(unittest.TestCase):
    def test_maintained_code_and_workbench_assets_are_allowed(self):
        for path in ('README.md', 'AGENTS.md', 'prototype/material_case.py',
                     'workbench/config.py', 'workbench/static/index.html',
                     'workbench/static/app.js', 'workbench/static/app.css',
                     'configs/materials.json', 'configs/blades.json',
                     'docs/workbench.md', 'references/README.md',
                     'reproductions/dammass2023/acceptance.json', 'diff_proto/README.md',
                     'diff_proto/__init__.py', 'diff_proto/forward.py', 'diff_proto/adjoint.py',
                     'diff_proto/demo_inverse.py', 'diff_proto/test_grad_check.py',
                     'tools/sync_force_video.py', 'tests/test_diff_proto_unit.py',
                     'tests/test_sync_force_video.py'):
            with self.subTest(path=path):
                self.assertTrue(allowed(path))

    def test_local_data_and_unknown_configs_are_rejected(self):
        for path in ('outputs/run/config.json', 'outputs/run/report.html',
                     'outputs/run/reproduce.py', '.env', '.runtime/library.dll',
                     'docs/force.csv', 'docs/frame.png', 'references/paper.pdf',
                     'configs/experiment.json', 'workbench/static/video.mp4',
                     'workbench/static/result.json', 'diff_proto/out/run.py', 'diff_proto/out/README.md',
                     'diff_proto/out/demo_targets.npz', 'diff_proto/out/plot.png',
                     'diff_proto/.venv/Lib/site-packages/pkg.py', 'outputs/sync/audit.json',
                     'tools/.venv/pkg.py', 'tests/out/trial.md', 'docs/outputs/report.md',
                     '../README.md', '/README.md', ''):
            with self.subTest(path=path):
                self.assertFalse(allowed(path))
