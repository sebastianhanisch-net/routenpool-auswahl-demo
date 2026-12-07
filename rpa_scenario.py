"""Lieferinstanz: ein Depot in der Mitte und n Kundenstopps in einem 100 x 100-km-Gebiet (euklidische Entfernungen); erfundene Daten.

Der Aufbau folgt `alns_scenario.py` der `alns-demo` (gleiche Geometrie, Gruppen, Bedarfe 1 bis 9). Einziger Unterschied: Der Zufall kommt aus
`rpa_stream.Stream` (SplitMix64) statt aus `numpy.random.default_rng`; die Instanz zu einem Zufalls-Seed ist deshalb eine andere als in der
`alns-demo` und auf jeder Plattform dieselbe. Kapazität >= Summe aller Bedarfe ergibt genau eine Route."""

from dataclasses import dataclass

import numpy as np

import rpa_constants as C
import rpa_tour as T
from rpa_stream import Stream


@dataclass(frozen=True)
class Instance:
    xy: np.ndarray            # (n + 1, 2); Zeile 0 = Depot
    demands: np.ndarray       # (n + 1,); demands[0] = 0 (Depot)
    capacity: float
    n: int
    cluster_share: int
    seed: int

    @property
    def n_nodes(self):
        return self.n + 1

    @property
    def total_demand(self):
        return float(self.demands.sum())


def generate(n, cluster_share=0, seed=0, capacity=C.CAPACITY_MIN):
    """n Kunden; `cluster_share` Prozent davon in fünf Gruppen, der Rest gleichverteilt."""
    rng = Stream(seed)
    n_grouped = int(round(n * cluster_share / 100))
    uniform = rng.random((n - n_grouped, 2)) * C.AREA
    centres = C.CLUSTER_MARGIN + rng.random((C.N_CLUSTERS, 2)) * (C.AREA - 2 * C.CLUSTER_MARGIN)
    which = rng.integers(0, C.N_CLUSTERS, size=n_grouped)
    grouped = np.clip(centres[which] + rng.normal(0.0, C.CLUSTER_SIGMA, size=(n_grouped, 2)), 0.0, C.AREA)
    depot = np.array([[C.AREA / 2, C.AREA / 2]])
    xy = np.vstack([depot, uniform, grouped])
    demands = np.concatenate([[0], rng.integers(C.DEMAND_MIN, C.DEMAND_MAX + 1, size=n)]).astype(np.int64)
    return Instance(xy, demands, float(capacity), n, int(cluster_share), int(seed))


def make_instance(n, seed, capacity, cluster_share=0):
    """Instanz und Entfernungsmatrix (n + 1 x n + 1, Index 0 = Depot)."""
    inst = generate(n, cluster_share, seed, capacity)
    return inst, T.dist_matrix(inst.xy)
