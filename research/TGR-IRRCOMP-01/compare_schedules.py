
import sys, random
sys.path.insert(0, ".")
from fractions import Fraction as F
import irrcomp as ic

c = ic.Compiler()
tau_irr = c.parse_expr("sqrt(2)")
tau_rat = c.parse_expr("1414/1000")
T0 = c.parse_expr("pi / 4")

def sched(base, tau, u):
    v = base * ic.Exp((ic.Const(F(0)) - ic.Const(F(u).limit_denominator(4096))) / tau)
    return float(v.lo(16))

def trial(tau, seed):
    ising = ic.Ising(h=[-1.0,-0.5,0.3,-0.7,0.2], J={(0,1):-1.0,(1,2):-0.5,(2,3):-0.8,(3,4):-0.3}, seed=seed)
    arr = [sched(T0, tau, F(t,100)) + F(1,20) for t in range(1,101)]
    sa = ic.ClassicalSA(ising, (lambda a: (lambda u: a[min(int(u*100),99)]))(arr), steps=100, seed=seed)
    s,e,h = sa.run()
    return e

irr = [trial(tau_irr, s) for s in range(10)]
rat = [trial(tau_rat, s) for s in range(10)]
print("irrational tau=sqrt2 mean final E:", sum(irr)/len(irr), irr)
print("rational  tau=1.414 mean final E:", sum(rat)/len(rat), rat)
