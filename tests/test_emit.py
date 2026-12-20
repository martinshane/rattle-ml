import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import fixtures
import rattle_ml as ml


class EmitTest(unittest.TestCase):
    def test_audit_compiled_model_source(self):
        self.assertTrue(hasattr(ml, 'prepare'), 'no Rattle project generator')
        for name in ('tie', 'iris', 'negative', 'constant'):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as d:
                m = fixtures.example(name)[0]
                project = Path(d) / 'project'
                ml.prepare(m, project)
                self.assertTrue((project / 'predict/src/nodes.rt').is_file())
                self.assertTrue((project / 'predict/proofs/Guarantee.antt').is_file())
                tree = ml.load(project / 'tree.json')
                source = project / 'predict/specs/Model.antt'
                ml.audit(m, tree)
                ml.audit_source(tree, source)
                if name == 'tie':
                    value = int(tree['nodes'][0]['threshold'], 16)
                    raw = source.read_text()
                    self.assertIn(str(value), raw)
                    source.write_text(raw.replace(str(value), str(value - 1)))
                    with self.assertRaises(ValueError):
                        ml.audit_source(tree, source)
                    drift = deepcopy(tree)
                    drift['nodes'][0]['threshold'] = f'{value-1:016x}'
                    ml.audit_source(drift, source)
                    with self.assertRaises(ValueError):
                        ml.audit(m, drift)
                    self.assertNotEqual(ml.reference(tree, [50.000001]), ml.reference(drift, [50.000001]))
                source.write_text(source.read_text() + '\nabbrev pub replaced : ℕ = 0\n')
                with self.assertRaises(ValueError):
                    ml.audit_source(tree, source)
                with self.assertRaises(FileExistsError):
                    ml.prepare(m, project)
