import importlib.util
import unittest


class Demo(unittest.TestCase):
    def test_distinct_host_and_execution(self):
        self.assertIsNotNone(importlib.util.find_spec('demo'), 'no packaged demo runner')
        import demo
        self.assertEqual(demo.expected('iris', b'\x01'), 'versicolor')
        self.assertEqual(demo.expected('iris', b'\x02'), 'virginica')
        self.assertEqual(demo.expected('tie', b'\0'), 'accept')
        for invalid in (b'', b'\x00\x00', b'\x03'):
            with self.assertRaises(ValueError):
                demo.expected('iris', invalid)
