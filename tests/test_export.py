import unittest

import numpy as np
from sklearn.tree import DecisionTreeClassifier


class ExportTest(unittest.TestCase):
    def test_tie_and_rounding(self):
        import importlib.util
        self.assertIsNotNone(importlib.util.find_spec('rattle_ml'), 'no tree exporter')
        import rattle_ml as ml
        m = DecisionTreeClassifier(max_depth=1, random_state=42).fit(
            [[40.], [40.], [60.], [60.]], ['accept', 'review', 'review', 'review'])
        rows = [[49.], [50.], [50.000001], [51.]]
        self.assertEqual(m.predict(rows).tolist(), ['accept'] * 3 + ['review'])
        tree = ml.export(m)
        self.assertEqual(tree['classes'], ['accept', 'review'])
        self.assertEqual(tree['nodes'][0]['threshold'], '4049000000000000')
        self.assertEqual([ml.reference(tree, row) for row in rows], [0, 0, 0, 1])
        ml.audit(m, tree)

    def test_safe_roundtrip(self):
        import json
        import tempfile
        from pathlib import Path

        import rattle_ml as ml
        self.assertTrue(hasattr(ml, 'save') and hasattr(ml, 'load'), 'no durable snapshot')
        m = DecisionTreeClassifier().fit([[1], [2]], [0, 1])
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / 'sample.json'
            tree = ml.export(m)
            ml.save(tree, path)
            self.assertEqual(ml.load(path), tree)
            path.write_text('{"features":1,' + json.dumps(tree)[1:])
            with self.assertRaises(ValueError):
                ml.load(path)
            path.write_text('{"format":"rattle-ml/1"}')
            with self.assertRaises(ValueError):
                ml.load(path)

    def test_label_unicode_scalars(self):
        import tempfile
        from pathlib import Path

        import rattle_ml as ml
        tree = ml.export(DecisionTreeClassifier().fit([[1], [2]], [0, 1]))
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / 'unicode.json'
            smile = chr(0x1F600)
            tree['classes'] = [smile, 'x' * 4095 + smile]
            ml.save(tree, path)
            self.assertEqual(ml.load(path), tree)
            original = path.read_bytes()
            for invalid in (chr(0xD83D) + chr(0xDE00), chr(0xD800), chr(0xDFFF), 'x' * 4097):
                tree['classes'] = [invalid, smile]
                with self.subTest(label=ascii(invalid[:3])):
                    path.write_bytes(original)
                    with self.assertRaises(ValueError):
                        ml.save(tree, path)
                    self.assertEqual(path.read_bytes(), original)

    def test_bad_input_including_unused_feature(self):
        import rattle_ml as ml
        m = DecisionTreeClassifier().fit([[0, 1], [2, 1]], [0, 1])
        t = ml.export(m)
        for row in [[1], [1, 0, 0], [0, np.inf], [0, np.nan], [0, 1e100], ['1', 0], [True, 0]]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                ml.reference(t, row)

    def test_unsupported_estimator(self):
        from sklearn.tree import DecisionTreeRegressor

        import rattle_ml as ml
        for m in [DecisionTreeRegressor().fit([[0], [1]], [0, 1]),
                  DecisionTreeClassifier().fit([[0], [1]], [[0, 0], [1, 1]]),
                  DecisionTreeClassifier()]:
            with self.subTest(model=m), self.assertRaises(ValueError):
                ml.export(m)

    def test_audit_label_types_and_extreme_integers(self):
        import rattle_ml as ml
        x = [[0], [1]]
        src = ml.export(DecisionTreeClassifier().fit(x, [0, 1]))
        for y in [[False, True], [0., 1.]]:
            with self.subTest(y=y), self.assertRaises(ValueError):
                ml.audit(DecisionTreeClassifier().fit(x, y), src)
        high = 2**62
        model = DecisionTreeClassifier().fit(x, [high, high+1])
        exact = ml.export(model)
        self.assertEqual(exact['classes'], [high, high+1])
        exact['classes'][1] += 1
        with self.assertRaises(ValueError):
            ml.audit(model, exact)

    def test_corrupt_tree_refused(self):
        from copy import deepcopy

        import rattle_ml as ml
        m = DecisionTreeClassifier().fit([[0], [2]], [0, 1])
        for node, key, value in [(0, 'right', 0), (0, 'feature', 1), (1, 'winner', 1),
                                 (0, 'threshold', '7ff0000000000000'), (0, 'left', True),
                                 (0, 'threshold', '1234'), (0, 'extra', 0)]:
            t = deepcopy(ml.export(m))
            t['nodes'][node][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                ml.validate(t)
        t = ml.export(m)
        t['nodes'][0]['threshold'] = '4000000000000000'
        with self.assertRaises(ValueError):
            ml.audit(m, t)
