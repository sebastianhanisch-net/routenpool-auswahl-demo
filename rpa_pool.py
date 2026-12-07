"""Routenpool: eine Route ist eine Kundenmenge S (Bitmaske) mit der kürzesten bekannten Reihenfolge; der Pool ist die Menge dieser Routen.

Einheiten: `route_mask` (Menge als Bitmaske, Kunde i hat das Bit i - 1), `Pool.add` (kürzeste Reihenfolge je Menge bleibt),
`build_columns` (Spalten des Auswahl-Modells: Maske und Kosten je Pool-Eintrag)."""

import numpy as np

import rpa_tour as T

EPS = 1e-9


def route_mask(route):
    """Kundenmenge einer Route als Bitmaske: Kunde i (1 .. n) setzt das Bit i - 1."""
    m = 0
    for c in route:
        m |= 1 << (int(c) - 1)
    return m


def mask_customers(mask):
    """Kunden (aufsteigend) einer Bitmaske."""
    return [i + 1 for i in range(int(mask).bit_length()) if (int(mask) >> i) & 1]


class Pool:
    """Beste (kürzeste) bekannte Reihenfolge je Kundenmenge. `order` hält die Mengen in der Reihenfolge ihres ersten Auftretens."""

    def __init__(self):
        self.best = {}      # mask -> (cost, tuple(route))
        self.order = []

    def add(self, route, D):
        """Eine Route aufnehmen: neue Menge wird eingetragen, bekannte Menge nur bei kürzerer Reihenfolge ersetzt."""
        m = route_mask(route)
        c = T.route_cost(np.asarray(route, dtype=np.int64), D)
        old = self.best.get(m)
        if old is None:
            self.best[m] = (c, tuple(int(x) for x in route))
            self.order.append(m)
        elif c < old[0] - EPS:
            self.best[m] = (c, tuple(int(x) for x in route))

    def __len__(self):
        return len(self.best)

    def __contains__(self, mask):
        return mask in self.best


def build_columns(pool):
    """Spalten des Auswahl-Modells: (Masken, Kosten) in der Einfügereihenfolge des Pools."""
    masks = np.array(pool.order, dtype=np.int64)
    costs = np.array([pool.best[m][0] for m in pool.order], dtype=float)
    return masks, costs
