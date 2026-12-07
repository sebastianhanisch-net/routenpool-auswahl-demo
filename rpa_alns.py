"""ALNS mit Routenpool: Kopie der Bausteine `accept` und `AdaptiveWeights` aus `alns-demo/alns_algorithm.py` (nur der Import-Name der
Konstanten ist `rpa_constants`) plus `alns_pool`, die Hauptschleife der `alns-demo`, erweitert um die Aufzeichnung der Routen.

**Was neu ist (nicht kopiert):** Ein Lauf zeichnet drei Pools zugleich auf, die ineinander enthalten sind (Bestlösungsfolge, angenommene,
alle gebauten Lösungen); die Aufzeichnung verbraucht keinen Zufall, der Lauf ist also derselbe, welchen Pool man danach wählt.
Abbruch nach einer festen Zahl von Iterationen (Zerstören + Reparieren); die Abkühlung ist auf diese Zahl kalibriert (Temperatur fällt auf
`C.COOLING_END` der Starttemperatur). Zufall nur über den übergebenen Strom (`rpa_stream.Stream`)."""

import numpy as np

import rpa_constants as C
import rpa_destroy as DE
import rpa_repair as RE
import rpa_tour as T
from rpa_pool import Pool
from rpa_stream import Stream

EPS = 1e-9


def accept(delta, temperature, rng):
    """Metropolis: Verbesserung (delta<=0) immer an; sonst an mit Wahrscheinlichkeit exp(-delta/T). T<=0: nur
    verbessernd wird angenommen (Grenzfall "eingefroren")."""
    if delta <= EPS:
        return True
    if temperature <= 0:
        return False
    return bool(rng.random() < np.exp(-delta / temperature))


class AdaptiveWeights:
    """Ropke & Pisinger 2006: jeder Operator startet mit Gewicht 1, Segment-Belohnungen (REWARD_*) werden
    gesammelt und alle `segment_length` Iterationen per `w <- w*(1-r) + r*(Segment-Mittel)` eingearbeitet
    (`reaction_factor` r). `select` wählt roulette-wheel proportional zum aktuellen Gewicht - oder (adaptive=False)
    gleichverteilt, ohne die Gewichte je zu benutzen."""

    def __init__(self, names, reaction_factor=C.REACTION_FACTOR):
        self.names = list(names)
        self.reaction_factor = reaction_factor
        self.weights = {n: 1.0 for n in self.names}
        self._scores = {n: 0.0 for n in self.names}
        self._counts = {n: 0 for n in self.names}

    def select(self, rng, adaptive=True):
        if not adaptive:
            return self.names[int(rng.integers(0, len(self.names)))]
        w = np.array([self.weights[n] for n in self.names])
        p = w / w.sum()
        return self.names[int(rng.choice(len(self.names), p=p))]

    def reward(self, name, points):
        self._scores[name] += points
        self._counts[name] += 1

    def update_segment(self):
        for n in self.names:
            if self._counts[n] > 0:
                segment_mean = self._scores[n] / self._counts[n]
                self.weights[n] = self.weights[n] * (1 - self.reaction_factor) + self.reaction_factor * segment_mean
            self._scores[n] = 0.0
            self._counts[n] = 0


def alns_pool(D, start_routes, demands, capacity, iterations, seed, k_percent, t0_factor):
    """ALNS-Lauf mit `iterations` Iterationen (je Iteration einmal zerstören und reparieren), Metropolis-Annahme, adaptive Gewichte.

    Rückgabe: dict mit `best_cost`, `best_routes`, `best_history` (Bestwert nach jeder Iteration, Länge iterations + 1), `n_accepted`
    und `pools` = {"best": ..., "accepted": ..., "all": ...} (best ⊆ accepted ⊆ all). Die Startlösung (Savings) steht in allen drei."""
    rng = Stream(seed)
    n = int(sum(len(r) for r in start_routes))
    k = max(1, round(k_percent / 100 * n))
    cooling = C.COOLING_END ** (1.0 / max(iterations, 1))
    current = [r.copy() for r in start_routes]
    current_cost = T.solution_cost(current, D)
    best, best_cost = [r.copy() for r in current], current_cost
    temperature = t0_factor * current_cost
    dw, rw = AdaptiveWeights(C.DESTROY_OPS), AdaptiveWeights(C.REPAIR_OPS)
    pools = {"all": Pool(), "accepted": Pool(), "best": Pool()}
    for pool in pools.values():
        for r in current:
            pool.add(r, D)
    best_history = [best_cost]
    n_accepted = 0
    it = 0
    while it < iterations:
        d_name = dw.select(rng, True)
        r_name = rw.select(rng, True)
        remaining, removed = DE.OPERATORS[d_name](current, D, demands, k, rng)
        new_routes = RE.OPERATORS[r_name](remaining, removed, D, demands, capacity, rng)
        new_cost = T.solution_cost(new_routes, D)
        delta = new_cost - current_cost
        it += 1
        improved_best = new_cost < best_cost - EPS
        if improved_best:
            reward = C.REWARD_BEST
            best, best_cost = [r.copy() for r in new_routes], new_cost
        elif new_cost < current_cost - EPS:
            reward = C.REWARD_BETTER
        else:
            reward = None
        acc = accept(delta, temperature, rng)
        if acc:
            if reward is None:
                reward = C.REWARD_ACCEPTED
            current, current_cost = new_routes, new_cost
            n_accepted += 1
        else:
            reward = C.REWARD_REJECTED
        for r in new_routes:
            pools["all"].add(r, D)
            if acc:
                pools["accepted"].add(r, D)
            if improved_best:
                pools["best"].add(r, D)
        dw.reward(d_name, reward)
        rw.reward(r_name, reward)
        if it % C.SEGMENT_LENGTH == 0:
            dw.update_segment()
            rw.update_segment()
        temperature *= cooling
        best_history.append(best_cost)
    return dict(best_cost=best_cost, best_routes=best, best_history=best_history, n_accepted=n_accepted, pools=pools)
