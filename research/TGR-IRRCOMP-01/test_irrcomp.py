import math, sys, unittest
sys.path.insert(0, ".")
from fractions import Fraction as F
import irrcomp as ic

class T(unittest.TestCase):
    def test_pi(self):
        lo, hi = ic.PI.bound(40)
        self.assertTrue(float(lo) <= math.pi <= float(hi))
        self.assertLess(float(hi - lo), 1e-10)
    def test_e(self):
        lo, hi = ic.ECONST.bound(40)
        self.assertTrue(float(lo) <= math.e <= float(hi))
    def test_sqrt2(self):
        lo, hi = ic.Sqrt(2).bound(40)
        self.assertTrue(float(lo) <= math.sqrt(2) <= float(hi))
    def test_exp1(self):
        lo, hi = ic.Exp(ic.Const(1)).bound(16)
        self.assertTrue(float(lo) <= math.e <= float(hi))
    def test_golden(self):
        g = ic.RootOf([-1, -1, 1], 1, 2)
        lo, hi = g.bound(40)
        self.assertTrue(float(lo) <= 1.618033988749895 <= float(hi))
    def test_dsl(self):
        c = ic.Compiler()
        v = c.parse_expr("pi / 2")
        lo, hi = v.bound(30)
        self.assertTrue(float(lo) <= math.pi / 2 <= float(hi))
        w = c.parse_expr("sqrt(2) ^ 2")
        lo, hi = w.bound(20)
        self.assertTrue(float(lo) <= 2.0000001 and float(hi) >= 1.9999999)
    def test_compile_program(self):
        prog = ic.compile_program("let halfpi = pi / 2\nlet root3 = sqrt(3)\n")
        self.assertIn("halfpi", prog)
        q = ic.emit_qasm(prog, bits=12)
        self.assertIn("parameter real", q)
    def test_sa(self):
        ising = ic.Ising(h=[-1.0, 1.0], J={(0, 1): -1.0}, seed=1)
        sa = ic.ClassicalSA(ising, lambda u: 0.5, steps=50, seed=1)
        s, e, hist = sa.run()
        self.assertEqual(e, -1.0)
    def test_tunnel(self):
        ising = ic.Ising(h=[-1.0, 1.0], J={(0, 1): -1.0}, seed=1)
        tw = ic.QuantumTunnelingWalk(ising, lambda u: 0.5, steps=50, seed=1)
        s, e, hist = tw.run()
        self.assertEqual(e, -1.0)

    def test_ramanujan_arm(self):
        rho = ic.ramanujan_rho(8)
        lo, hi = rho.bound(40)
        self.assertTrue(float(lo) <= 5.291502622129181 <= float(hi))
        pe = ic.paley_eig(13)
        lo, hi = pe.bound(40)
        self.assertTrue(float(lo) <= (math.sqrt(13) + 1) / 2 <= float(hi))
        lo, hi, lo2, hi2 = ic.ramanujan_gap_cert(8)
        self.assertEqual(float(lo), 36.0)

    def test_ramanujan_tunnel(self):
        c2 = ic.Compiler()
        tau = c2.parse_expr("sqrt(3)")
        sched, pts = ic.ramanujan_tunnel_schedule(8, tau, 32)
        self.assertTrue(pts[0] <= 2 * math.sqrt(7) * 1.01)
        ising = ic.Ising(h=[-1.0, -0.5, 0.3], J={(0, 1): -1.0, (1, 2): -0.5}, seed=3)
        tw = ic.QuantumTunnelingWalk(ising, sched, steps=64, seed=3)
        s, e, h = tw.run()
        self.assertTrue(e <= -0.2)

    def test_zeta_arm(self):
        lo, hi = ic.ZETA3.bound(40)
        self.assertTrue(float(lo) <= 1.2020569031595943 <= float(hi))
        lo2, hi2 = ic.zeta2_cert(40)
        self.assertTrue(float(lo2) <= 1.6449340668482264 <= float(hi2))
        c3 = ic.Compiler()
        tau = c3.parse_expr("sqrt(5)")
        sched, pts = ic.zeta_ceiling_schedule(2, tau, 16)
        expect = 1.6449340668482264 * math.exp(-(1 / 16) / math.sqrt(5))
        self.assertTrue(abs(pts[0] - expect) < 0.01)

if __name__ == "__main__":
    unittest.main()
