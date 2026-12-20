import json
import struct
import tempfile
import unittest
from pathlib import Path

import fixtures


class Fixtures(unittest.TestCase):
    def test_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            fixtures.cases('iris', p)
            rows = json.loads((p / 'cases.json').read_text())
            self.assertEqual(sum(r['group'] == 'held' for r in rows), 38)
            self.assertEqual(sum(r['group'] == 'boundary' for r in rows), 1305)
            self.assertEqual(len(rows), len({r['input'] for r in rows}))
            wire = struct.pack('<4d', 5.6, 2.8, 4.9, 1.75000001).hex()
            self.assertEqual([r['index'] for r in rows if r['input'] == wire], [1])
            fixtures.cases('tie', p)
            rows = json.loads((p / 'cases.json').read_text())
            self.assertEqual([r['index'] for r in rows if r['group'] == 'halfway'], [0, 0, 1])
            self.assertEqual([r['index'] for r in rows if r['group'] == 'overflow edge'], [1, None, None])

    def test_seeded(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            try:
                fixtures.cases('seeded', p)
            except ValueError as exc:
                self.fail(str(exc))
            rows = json.loads((p / 'cases.json').read_text())
            self.assertEqual(sum(r['group'] == 'held' for r in rows), 64)
            self.assertGreater(len({r['index'] for r in rows if r['group'] == 'held'}), 1)
            self.assertEqual(len(rows), len({r['input'] for r in rows}))
