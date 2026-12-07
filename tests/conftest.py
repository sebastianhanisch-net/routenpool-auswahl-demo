"""Gemeinsame Fixtures: das Handbeispiel aus PLAN-02, an dem jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b).

Depot (0, 0) und sechs Kunden mit Manhattan-Entfernungen, Bedarf je 1, Kapazität 3. Alle Werte im Handbeispiel sind von Hand nachgerechnet
(`matheuristiken-planung/handbeispiele_02.py`, 166 Aufteilungen, Optimum 40)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rpa_pool import Pool, route_mask  # noqa: E402

PTS = {0: (0, 0), 1: (2, 4), 2: (4, -3), 3: (-2, 2), 4: (-1, 0), 5: (-4, -1), 6: (-3, -4)}
N, Q = 6, 3
LOESUNGEN = {
    "L0": [(1,), (2,), (3, 5, 6), (4,)],        # Startlösung
    "L1": [(1, 2, 3), (4,), (5, 6)],            # beste gefundene
    "L2": [(1,), (2, 3, 4), (5, 6)],            # angenommen, schlechter
    "L3": [(1,), (2, 3), (4, 5, 6)],            # verworfen
}


def manhattan_matrix():
    D = np.zeros((N + 1, N + 1))
    for a in range(N + 1):
        for b in range(N + 1):
            D[a, b] = abs(PTS[a][0] - PTS[b][0]) + abs(PTS[a][1] - PTS[b][1])
    return D


def best_order(customers, D):
    """Beste Reihenfolge einer Kundenmenge durch Aufzählung aller Reihenfolgen (unabhängig von Held-Karp)."""
    def cost(o):
        path = (0,) + tuple(o) + (0,)
        return sum(D[path[i], path[i + 1]] for i in range(len(path) - 1))
    return min(itertools.permutations(customers), key=cost)


def pool_aus(namen, D):
    """Pool aus den genannten Lösungen des Handbeispiels, jede Route in bester Reihenfolge, in Reihenfolge des ersten Auftretens."""
    pool = Pool()
    for name in namen:
        for route in LOESUNGEN[name]:
            pool.add(list(best_order(route, D)), D)
    return pool


@pytest.fixture
def hand():
    """Das Handbeispiel: Entfernungsmatrix, Bedarfe, Kapazität, n und die Hilfsfunktionen."""
    D = manhattan_matrix()
    return dict(D=D, demands=np.array([0] + [1] * N), capacity=Q, n=N, pool_aus=lambda namen: pool_aus(namen, D), mask=route_mask)
