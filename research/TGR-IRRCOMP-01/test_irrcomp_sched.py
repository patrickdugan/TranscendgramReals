import sys, unittest
sys.path.insert(0, ".")
import irrcomp_sched as sc

class T(unittest.TestCase):
    def test_toy_port(self):
        rows = [sc.Row("A", "r%d" % k, replay=False, cost=0.5) for k in range(6)]
        rows += [sc.Row("B", "s%d" % k, replay=False, cost=0.5) for k in range(6, 10)]
        rows.append(sc.Row("A", "dup", replay=False, cost=0.5))
        s = sc.FoldIndepScheduler(rows, advance=2)
        waves, info = s.plan()
        self.assertEqual(sum(len(w) for w in waves), len(rows))
        self.assertIn("credited_roots", info)
        self.assertGreaterEqual(info["credited_roots"], 0)

if __name__ == "__main__":
    unittest.main()
