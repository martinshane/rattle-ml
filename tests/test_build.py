import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import fixtures
import rattle_ml as ml


class Build(unittest.TestCase):
    def test_no_stale_outputs(self):
        self.assertTrue(Path('build_tree.py').is_file(), 'no reproducible build command')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'tree.json'
            ml.save(ml.export(fixtures.example('tie')[0]), path)
            old = Path(d) / 'predict'
            old.write_bytes(b'do not replace')
            run = subprocess.run([sys.executable, 'build_tree.py', path, d], capture_output=True, timeout=10, check=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn(b'already exists', run.stderr)
            self.assertEqual(old.read_bytes(), b'do not replace')

    def test_no_verdict_no_artifact(self):
        self.assertIsNotNone(importlib.util.find_spec('build_tree'), 'no build gate')
        from build_tree import check_verdict
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / 'predict'
            verdict = exe.with_suffix('.verdict')
            exe.write_bytes(b'\x7fELF' + bytes(40))
            with self.assertRaises(ValueError):
                check_verdict(exe)
            for a, b in [(b'\x7fELFx', b'\x7fELFy'), (b'', b''), (b'file', b'other'), (b'not elf', b'not elf')]:
                exe.write_bytes(a)
                verdict.write_bytes(b)
                with self.assertRaises(ValueError):
                    check_verdict(exe)
            exe.write_bytes(b'\x7fELF' + bytes(40))
            verdict.write_bytes(exe.read_bytes())
            exe.with_suffix('.verdict.axioms').touch()
            with self.assertRaises(ValueError):
                check_verdict(exe)
