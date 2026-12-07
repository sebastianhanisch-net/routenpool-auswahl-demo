"""Handbeispiel aus PLAN-02, jede Zahl von Hand nachgerechnet: 41 Spalten, 166 Aufteilungen, Optimum 40, Pools mit 9, 7 und 6 Routen, Auswahlen 42, 44, 44."""

import itertools
import math

import numpy as np

import rpa_exact as X
import rpa_solver as S
from conftest import LOESUNGEN, N, Q, best_order
from rpa_pool import build_columns, route_mask


def _tour(order, D):
    path = (0,) + tuple(order) + (0,)
    return sum(D[path[i], path[i + 1]] for i in range(len(path) - 1))


def _spalten(D):
    return {S_: _tour(best_order(S_, D), D) for k in range(1, Q + 1) for S_ in itertools.combinations(range(1, N + 1), k)}


def _aufteilungen(items, maxsize):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for k in range(0, maxsize):
        for comb in itertools.combinations(rest, k):
            blk = (first,) + comb
            for p in _aufteilungen([x for x in rest if x not in comb], maxsize):
                yield [blk] + p


def test_41_spalten_und_einzelrouten(hand):
    spalten = _spalten(hand["D"])
    assert len(spalten) == sum(math.comb(N, k) for k in range(1, Q + 1)) == 41
    assert [spalten[(i,)] for i in range(1, N + 1)] == [12, 14, 8, 2, 10, 14]       # 2 mal Entfernung zum Depot
    assert spalten[(1, 2, 3)] == 26                                                  # Reihenfolge 3, 1, 2: 4 + 6 + 9 + 7
    assert (spalten[(1, 3)], spalten[(2, 3)], spalten[(5, 6)], spalten[(4, 5, 6)]) == (16, 22, 16, 16)


def test_held_karp_stimmt_mit_der_aufzaehlung_aller_reihenfolgen_auf_allen_41_mengen(hand):
    for S_, c in _spalten(hand["D"]).items():
        assert X.held_karp(S_, hand["D"]) == c


def test_route_costs_all_liefert_die_41_spalten(hand):
    masks, costs = X.route_costs_all(hand["D"], hand["demands"], hand["capacity"])
    assert len(masks) == 41
    erwartet = {route_mask(S_): c for S_, c in _spalten(hand["D"]).items()}
    assert {int(m): float(c) for m, c in zip(masks, costs)} == erwartet


def test_166_aufteilungen_und_ihre_klassen():
    alle = list(_aufteilungen(range(1, N + 1), Q))
    assert len(alle) == 166
    klassen = {}
    for p in alle:
        key = tuple(sorted((len(b) for b in p), reverse=True))
        klassen[key] = klassen.get(key, 0) + 1
    assert klassen == {(3, 3): 10, (3, 2, 1): 60, (2, 2, 2): 15, (3, 1, 1, 1): 20, (2, 2, 1, 1): 45, (2, 1, 1, 1, 1): 15, (1, 1, 1, 1, 1, 1): 1}


def test_optimum_40_ueber_alle_spalten_aufzaehlung_teilmengen_dp_und_highspy(hand):
    spalten = _spalten(hand["D"])
    alle = list(_aufteilungen(range(1, N + 1), Q))
    kosten = [sum(spalten[tuple(sorted(b))] for b in p) for p in alle]
    assert min(kosten) == 40 and kosten.count(40) == 1
    by_mask = {route_mask(S_): c for S_, c in spalten.items()}
    assert X.brute_force_partitions(by_mask, N) == 40
    masks, costs = X.route_costs_all(hand["D"], hand["demands"], hand["capacity"])
    out = S.select_columns(masks, costs, N)
    assert out["optimal"] and out["obj"] == 40
    assert abs(X.optimum_by_enumeration(hand["D"], hand["demands"], hand["capacity"], 44)["optimum"] - 40) < 1e-9


def test_kosten_der_vier_loesungen(hand):
    D = hand["D"]
    kosten = {name: sum(_tour(best_order(r, D), D) for r in routen) for name, routen in LOESUNGEN.items()}
    assert kosten == {"L0": 48, "L1": 44, "L2": 50, "L3": 50}


def test_poolgroessen_9_7_6(hand):
    assert [len(hand["pool_aus"](namen)) for namen in (("L0", "L1", "L2", "L3"), ("L0", "L1", "L2"), ("L0", "L1"))] == [9, 7, 6]


def test_auswahl_ueber_die_pools_42_44_44_und_die_neue_route_stammt_aus_der_verworfenen_loesung(hand):
    werte = {}
    for name, namen in (("all", ("L0", "L1", "L2", "L3")), ("accepted", ("L0", "L1", "L2")), ("best", ("L0", "L1"))):
        out = S.select_pool(hand["pool_aus"](namen), N)
        assert out["optimal"]
        werte[name] = out["obj"]
        if name == "all":
            gewaehlt = {tuple(sorted(c for c in range(1, N + 1) if (m >> (c - 1)) & 1)) for m in out["chosen_masks"]}
    assert werte == {"all": 42, "accepted": 44, "best": 44}
    bestloesung = {tuple(sorted(r)) for r in LOESUNGEN["L1"]}
    assert gewaehlt - bestloesung == {(4, 5, 6)}                 # genau eine gewählte Route steht nicht in der Bestlösung
    assert all((4, 5, 6) not in {tuple(sorted(r)) for r in LOESUNGEN[k]} for k in ("L0", "L1", "L2"))   # sie kommt nur aus der verworfenen Lösung L3
    assert 40 < werte["all"] < 44                                # der Pool beweist nichts: 42 liegt zwischen Optimum und Bestlösung


def test_saettigung_auswahl_ueber_die_ersten_k_routen(hand):
    pool = hand["pool_aus"](("L0", "L1", "L2", "L3"))
    werte = []
    for k in range(1, len(pool) + 1):
        werte.append(X.brute_force_partitions({m: pool.best[m][0] for m in pool.order[:k]}, N))
    assert werte == [None, None, None, 48, 48, 44, 44, 44, 42]


def test_warmstart_und_knotengrenze(hand):
    pool = hand["pool_aus"](("L0", "L1", "L2", "L3"))
    warm = [best_order(r, hand["D"]) for r in LOESUNGEN["L1"]]
    out = S.select_pool(pool, N, warm_routes=[list(w) for w in warm], max_nodes=0)
    assert out["obj"] is not None and out["obj"] <= 44
    kalt = S.select_pool(pool, N, max_nodes=1000)
    assert kalt["obj"] == 42 and kalt["optimal"]
    mit = S.select_pool(pool, N, warm_routes=[list(w) for w in warm], max_nodes=1000, time_limit=0.5)
    assert mit["obj"] == 42                                       # besser als der Start (44)


def test_einzelaufruf_mit_knotengrenze_ist_wiederholbar(hand):
    pool = hand["pool_aus"](("L0", "L1", "L2", "L3"))
    a = S.select_pool(pool, N, seed=3, max_nodes=1000)
    b = S.select_pool(pool, N, seed=3, max_nodes=1000)
    assert [a[k] for k in ("obj", "nodes", "iters", "status")] == [b[k] for k in ("obj", "nodes", "iters", "status")]
    assert list(a["chosen"]) == list(b["chosen"]) and a["status"] == "Optimal"


def test_umordnen_kontrollzahl(hand):
    gegeben = [[1, 2, 3], [4], [6, 5]]
    assert sum(_tour(r, hand["D"]) for r in gegeben) == 48
    assert X.reorder_exact(gegeben, hand["D"]) == 44            # Umordnungsgewinn 4; der Pool bringt darüber hinaus 2 (44 -> 42)


def test_lp_schranke_liegt_unter_dem_optimum_und_nahe_daran(hand):
    masks, costs = X.route_costs_all(hand["D"], hand["demands"], hand["capacity"])
    h = S.make_highs(0)
    h.passModel(S.partition_lp(masks, costs, N, integer=False))
    h.run()
    z = float(h.getInfo().objective_function_value)
    assert z <= 40 + 1e-9 and z > 0.9 * 40


def test_pool_nimmt_je_menge_die_kuerzeste_reihenfolge(hand):
    pool = hand["pool_aus"](("L1",))
    pool.add([3, 2, 1], hand["D"])                                # dieselbe Menge, andere Reihenfolge, nicht kürzer
    assert len(pool) == 3
    masks, costs = build_columns(pool)
    assert sorted(costs.tolist()) == [2, 16, 26]
    assert np.array_equal(masks, np.array(pool.order))
