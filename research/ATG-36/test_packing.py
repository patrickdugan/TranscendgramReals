import json
import unittest
from pathlib import Path
import packing


class TestPacking(unittest.TestCase):
    def test_original(self):
        a = packing.run()
        self.assertEqual(a,json.loads(Path(__file__).with_name('packing.json').read_text()))
        self.assertEqual(sum(r['skew_at_least_one'] for r in a),72)
        self.assertTrue(all(r['obtuse']==r['pairs'] for r in a))

    def test_symmetric(self):
        r = packing.audit(dict(L=2,weights=[[1,-1],[-1,1]],seed=0))
        self.assertFalse(r['all_scales_impossible'])
        self.assertEqual(r['obtuse'],1)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            packing.audit(dict(L=2,weights=[[1,1],[-1,1]],seed=0))
