import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ci
import fixtures
import rattle_ml as ml
import verify


class ReleaseChecks(unittest.TestCase):
    def test_five_model_coverage(self):
        counts = {}
        with tempfile.TemporaryDirectory() as tmp:
            for name in verify.MODELS:
                dest = Path(tmp) / name
                fixtures.cases(name, dest)
                project = ml.prepare(fixtures.example(name)[0], dest / 'project')
                self.assertEqual((project / 'tree.json').read_bytes(), (dest / 'tree.json').read_bytes())
                rows = json.loads((dest / 'cases.json').read_text())
                self.assertEqual(len(rows), len({bytes.fromhex(r['input']) for r in rows}))
                counts[name] = {'cases': len(rows), 'rejected': sum(r['index'] is None for r in rows)}
        ci.check_counts(counts)
        for changed in ({k: v for k, v in counts.items() if k != 'constant'},
                        dict(counts, iris=dict(counts['iris'], cases=1378)),
                        dict(counts, seeded=dict(counts['seeded'], rejected=22))):
            with self.assertRaises(ValueError):
                ci.check_counts(changed)

    def test_incomplete_controls_never_count(self):
        self.assertEqual(set(ci.CONTROLS), {'raw', 'strict', 'overflow', 'threshold', 'winner', 'paired'})
        tie = {'cases': 32, 'rejected': 13, 'sha256': 'original'}
        for key in ci.CONTROLS:
            partial = {k: v for k, v in ci.CONTROLS.items() if k != key}
            with self.subTest(missing=key), self.assertRaises(ValueError):
                ci.check_controls(tie, {'tie': tie}, partial)
        with self.assertRaises(ValueError):
            ci.check_controls(tie, {'tie': dict(tie, sha256='different')}, ci.CONTROLS)
        with self.assertRaises(ValueError):
            ci.check_controls(tie, {'tie': tie}, dict(ci.CONTROLS, paired='proof rejected'))

    def test_reuse_rejected_before_starting_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            child = subprocess.run([sys.executable, '-B', 'ci.py', tmp], timeout=15,
                                   capture_output=True, text=True, check=False)
            self.assertEqual(child.returncode, 2)
            self.assertIn('already exists', child.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))
