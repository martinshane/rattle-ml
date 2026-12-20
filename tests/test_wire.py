import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import fixtures
import rattle_ml as ml


class WireTest(unittest.TestCase):
    def test_cli_roundtrip(self):
        tree = ml.export(fixtures.example('tie')[0])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'tree.json'
            ml.save(tree, path)
            def command(op, *args, data=b''):
                return subprocess.run([sys.executable, '-B', '-m', 'rattle_ml', op, str(path), *args],
                                      input=data, capture_output=True, timeout=10, check=False)
            row = command('pack', '50.000001')
            self.assertEqual((row.returncode, row.stdout, row.stderr), (0, struct.pack('<d', 50.000001), b''))
            self.assertEqual(command('pack', '-1e-8').stdout, struct.pack('<d', -1e-8))
            self.assertEqual(command('label', data=b'\x00').stdout, b'"accept"\n')
            for invalid in [b'', b'\x02', b'\x00\x00']:
                proc = command('label', data=invalid)
                self.assertEqual((proc.returncode, proc.stdout), (2, b''))
            for args in [('nan',), ('1e99',), ('1', '2'), ()]:
                proc = command('pack', *args)
                self.assertEqual((proc.returncode, proc.stdout), (2, b''))

    def test_deployment_pair(self):
        import hashlib
        import json

        self.assertTrue(hasattr(ml, 'deployment'), 'no paired snapshot check')
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            tree = ml.export(fixtures.example('tie')[0])
            ml.save(tree, root/'tree.json')
            (root/'predict').write_bytes(b'digest test only')
            digests = {key: hashlib.sha256((root/name).read_bytes()).hexdigest()
                       for key, name in [('model', 'tree.json'), ('executable', 'predict')]}
            (root/'build.json').write_text(json.dumps(digests))
            self.assertEqual(ml.deployment(root), tree)
            tree['classes'].reverse()
            ml.save(tree, root/'tree.json')
            with self.assertRaises(ValueError):
                ml.deployment(root)
            tree['classes'].reverse()
            ml.save(tree, root/'tree.json')
            (root/'predict').write_bytes(b'other')
            with self.assertRaises(ValueError):
                ml.deployment(root)

    def test_halfway(self):
        tree = ml.export(fixtures.example('tie')[0])
        mid = 50.0 + 2.0**-19
        self.assertEqual([ml.reference(tree, [x]) for x in (math.nextafter(mid, 0), mid, math.nextafter(mid, 51))], [0, 0, 1])

    def test_model_limits(self):
        import numpy as np
        from sklearn.tree import DecisionTreeClassifier
        X = np.arange(17).reshape(-1, 1)
        for fit in [DecisionTreeClassifier(max_depth=1).fit(X, X[:, 0]),
                    DecisionTreeClassifier(random_state=1).fit(X, X[:, 0] % 2)]:
            with self.subTest(k=fit.n_classes_), self.assertRaises(ValueError):
                ml.export(fit)
        tree = ml.export(fixtures.example('tie')[0])
        tree['nodes'][2]['scores'][0] = 'bff0000000000000'
        with self.assertRaises(ValueError):
            ml.validate(tree)

    def test_audit_even_nonwinning_score(self):
        model = fixtures.example('tie')[0]
        tree = ml.export(model)
        tree['nodes'][2]['scores'][0] = '3fd0000000000000'
        ml.validate(tree)
        with self.assertRaisesRegex(ValueError, 'node 2'):
            ml.audit(model, tree)
