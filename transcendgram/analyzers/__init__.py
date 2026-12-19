"""Regime analyzer modules — one clean module per orthogonal Transcendgram axis."""

from transcendgram.analyzers.automaticity import analyze_automaticity
from transcendgram.analyzers.bifurcation import analyze_bifurcation
from transcendgram.analyzers.decoy import analyze_decoy
from transcendgram.analyzers.diophantine import analyze_diophantine
from transcendgram.analyzers.discretization import analyze_discretization
from transcendgram.analyzers.incompressibility import analyze_incompressibility
from transcendgram.analyzers.landauer import analyze_landauer
from transcendgram.analyzers.unitary import analyze_unitary

__all__ = [
    "analyze_unitary",
    "analyze_landauer",
    "analyze_automaticity",
    "analyze_diophantine",
    "analyze_decoy",
    "analyze_discretization",
    "analyze_bifurcation",
    "analyze_incompressibility",
]
