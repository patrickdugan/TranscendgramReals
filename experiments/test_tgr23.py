"""Small exhaustive checks and end-to-end certificates for the private game."""
import unittest
from fractions import Fraction as F
from itertools import product
from random import Random

from tgr23 import DIR, check_schedule, draw, encode, instance, load, study, tickets, validate
from tgr23_bound import price_one, price_two, rounding, upper


class Inequalities(unittest.TestCase):
    def test_rounding(self):
        for c, d, rhs in [(-5, -3, -7), (7, -4, 3), (3, 5, 9)]:
            for flips in (set(), {0}, {1}, {0, 1}):
                for k in range(1, 12):
                    row = ({0:c, 1:d}, rhs)
                    try:
                        a, b = rounding(row, [(0, 4)]*2, 13, k, flips)
                    except ValueError as exc:
                        self.assertEqual(str(exc), "empty cut")
                        continue
                    for x, y in product(range(5), repeat=2):
                        if c*x+d*y <= rhs:
                            self.assertLessEqual(a.get(0, 0)*x + a.get(1, 0)*y, b)

    def test_pricing(self):
        rng = Random(23)
        entries = [((1, 2, 3), 3, 3), ((4, 5, 6), 5, 2)]
        for _ in range(25):
            prices = {i:F(rng.randint(-9, 5), 7) for i in (1, 2, 4, 5)}
            floor = rng.randint(1, 9)
            one = max(prices[1]*i+prices[4]*j for i,j in product(range(4), range(3))
                      if 3*i+5*j >= floor)
            self.assertEqual(price_one(entries, prices, floor), one)
            two = max(prices[1]*i+prices[2]*(i+j)+prices[4]*u+prices[5]*(u+v)
                      for i,j,u,v in product(range(4), range(4), range(3), range(3))
                      if i+j <= 3 and u+v <= 2 and min(3*i+5*u, 3*j+5*v) >= floor)
            rates = [F(1, 2), F(2, 3)]
            price_two(entries, prices, floor, two, rates)
            self.assertRaises(ValueError, price_two, entries, prices, floor, two-1, rates)

    def test_ticket_weights(self):
        self.assertEqual(tickets([("1/3", ""), ("2/3", "")]), (3, [1, 2]))
        for p in ("0", "-1", "1/2"):
            self.assertRaises(ValueError, tickets, [(p, ""), ("1", "")])


class Ledger(unittest.TestCase):
    def test_receipt(self):
        result = study()
        self.assertEqual(result["upper"], F(34504174721380723531, 9382850926826778))
        self.assertEqual({v["value"] for v in result["cases"].values()}, {result["upper"]})
        self.assertEqual(encode(result), (DIR / "receipt.json").read_text(encoding="utf-8"))

    def test_sampling_and_corruption(self):
        data = instance()
        rows, replay = data[:2]
        lottery = load("lottery")
        plan = draw(rows, lottery, Random(23))
        self.assertEqual(plan, draw(rows, lottery, Random(23)))
        check_schedule(plan, rows, replay, 10533267)
        lottery["cycles"].append(lottery["cycles"][0])
        self.assertRaises(ValueError, validate, rows, replay, 10533267, lottery)
        proof = load("proof")
        proof["multipliers"][0][1] = "-1"
        self.assertRaises(ValueError, upper, data, proof)
