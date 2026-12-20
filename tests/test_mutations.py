import importlib.util
import tempfile
import unittest
from pathlib import Path

import fixtures
import rattle_ml as ml


class Mutations(unittest.TestCase):
    def test_first_diagnostic(self):
        import mutations as mut
        # Excerpts of the actual raw-input rejection, with long terms elided.
        msg = ('error: computed as far as they go, the two types differ only where one has `it.args.x` (expected)\n'
               '  --> predict/proofs/Features.antt:64:5\n'
               '      expected type `features-go_left-ensures-as-written {𝓁} record {} it.this-call it.args.x it.args.bits (le it.args.x it.from_bits-threshold.result)`\n')
        goal = 'features-go_left-returns'
        self.assertTrue(mut.detected(msg, goal))
        self.assertFalse(mut.detected('error: unrelated first error\n' + msg, goal))
        self.assertFalse(mut.detected(msg.replace('Features.antt:64', 'Features.antt:54'), goal))
        self.assertFalse(mut.detected(msg, 'features-admitted-returns'))
        self.assertFalse(mut.detected('error: unrelated type mismatch\nerror: ' + goal, goal))

    def test_mutation_sites(self):
        self.assertIsNotNone(importlib.util.find_spec('mutations'), 'no mutation controls')
        import mutations as mut
        with tempfile.TemporaryDirectory() as d:
            model = fixtures.example('tie')[0]
            p = ml.prepare(model, Path(d) / 'tie')
            before = {f: f.read_bytes() for f in p.rglob('*') if f.is_file()}
            self.assertGreaterEqual(len(mut.EDITS), 4)
            for change in mut.EDITS:
                with (self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'interrupted'),
                      mut.edited(p, change)):
                    self.assertTrue(any(f.read_bytes() != raw for f, raw in before.items()))
                    raise RuntimeError('interrupted')
                self.assertTrue(all(f.read_bytes() == raw for f, raw in before.items()))
            for diag in ['ERROR: build failed', 'error: out of memory', 'error: no such file', '']:
                self.assertFalse(mut.detected(diag, 'features-go_left-returns'))
            with mut.edited(p, 'paired'), self.assertRaisesRegex(ValueError, 'proof input differs'):
                ml.audit_source(ml.export(model), p / 'predict/specs/Model.antt')
            self.assertTrue(all(f.read_bytes() == raw for f, raw in before.items()))
