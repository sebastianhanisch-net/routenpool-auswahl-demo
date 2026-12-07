"""Eigenschaften der Bausteine: Pool, ALNS-Lauf (Pools verschachtelt, Bestwert fällt, Wiederholbarkeit), Auswahl nie über der ALNS-Lösung, Zufallsquelle."""

import numpy as np
import pytest

import rpa_alns as A
import rpa_constants as C
import rpa_construction as CN
import rpa_exact as X
import rpa_scenario as SC
import rpa_solver as S
import rpa_tour as T
from rpa_pool import Pool, build_columns, mask_customers, route_mask
from rpa_stream import Stream


def _lauf(n=16, cap=25, cl=0, seed=7, its=150, run=11, setting="abgestimmt 2"):
    inst, D = SC.make_instance(n, seed, cap, cl)
    start = CN.savings_construction(n, D, inst.demands, inst.capacity)
    return inst, D, start, A.alns_pool(D, start, inst.demands, inst.capacity, its, run, **C.SETTINGS[setting])


# ------------------------------------------------------------------------------------------------------------------ Pool
def test_route_mask_und_mask_customers_sind_umkehrbar():
    assert route_mask([1, 3, 4]) == 0b1101
    assert mask_customers(0b1101) == [1, 3, 4]
    assert route_mask([]) == 0 and mask_customers(0) == []
    assert route_mask([4, 3, 1]) == route_mask([1, 3, 4])           # die Menge, nicht die Reihenfolge


def test_pool_behaelt_die_kuerzeste_reihenfolge_je_menge():
    D = np.array([[0, 1, 5, 5], [1, 0, 1, 9], [5, 1, 0, 1], [5, 9, 1, 0]], dtype=float)
    pool = Pool()
    pool.add([1, 3, 2], D)                      # 1 + 9 + 1 + 5 = 16
    pool.add([1, 2, 3], D)                      # 1 + 1 + 1 + 5 = 8, kürzer: ersetzt
    pool.add([3, 2, 1], D)                      # 5 + 1 + 1 + 1 = 8, nicht kürzer: bleibt
    m = route_mask([1, 2, 3])
    assert len(pool) == 1 and m in pool
    assert pool.best[m] == (8.0, (1, 2, 3))
    assert pool.order == [m]


def test_pool_kosten_sind_hoechstens_die_der_eingefuegten_route_und_mindestens_held_karp():
    inst, D, _, r = _lauf()
    for m, (c, route) in r["pools"]["all"].best.items():
        assert abs(c - T.route_cost(np.asarray(route), D)) < 1e-9
        assert c >= X.held_karp(mask_customers(m), D) - 1e-9
        assert sorted(route) == mask_customers(m)


# ------------------------------------------------------------------------------------------------------------------ ALNS
def test_savings_start_ist_zulaessig_und_deckt_jeden_kunden_einmal():
    inst, D = SC.make_instance(30, 5, 25, 50)
    start = CN.savings_construction(30, D, inst.demands, inst.capacity)
    assert T.validate_partition(start, 30) and T.solution_demand_ok(start, inst.demands, inst.capacity)


def test_alns_bestlauf_ist_zulaessig_faellt_nie_und_endet_beim_bestwert():
    inst, D, start, r = _lauf()
    assert T.validate_partition(r["best_routes"], inst.n) and T.solution_demand_ok(r["best_routes"], inst.demands, inst.capacity)
    h = r["best_history"]
    assert len(h) == 151 and h[0] == pytest.approx(T.solution_cost(start, D))
    assert all(b <= a + 1e-12 for a, b in zip(h, h[1:]))
    assert h[-1] == pytest.approx(r["best_cost"]) == pytest.approx(T.solution_cost(r["best_routes"], D))


@pytest.mark.parametrize("setting", list(C.SETTINGS))
def test_pools_sind_verschachtelt_und_enthalten_start_und_bestloesung(setting):
    inst, D, start, r = _lauf(setting=setting)
    best, acc, alle = (set(r["pools"][k].best) for k in ("best", "accepted", "all"))
    assert best <= acc <= alle
    assert {route_mask(x) for x in start} <= best                 # die Startlösung steht in allen drei Pools
    assert {route_mask(x) for x in r["best_routes"]} <= best      # die Bestlösung steht schon im kleinsten
    for m in alle:
        assert sum(int(inst.demands[c]) for c in mask_customers(m)) <= inst.capacity


def test_gleicher_zufalls_seed_gleicher_lauf_anderer_seed_anderer_lauf():
    _, _, _, a = _lauf(run=5)
    _, _, _, b = _lauf(run=5)
    _, _, _, c = _lauf(run=6)
    assert a["best_history"] == b["best_history"] and a["pools"]["all"].order == b["pools"]["all"].order
    assert a["pools"]["all"].order != c["pools"]["all"].order


def test_aufzeichnung_verbraucht_keinen_zufall(monkeypatch):
    """Ohne jede Aufzeichnung (`Pool.add` tut nichts) bleibt der Verlauf des Laufs bitgleich: das Mitschreiben des Pools zieht keine Zufallszahl."""
    _, _, _, mit = _lauf(run=9)
    monkeypatch.setattr(Pool, "add", lambda self, route, D: None)
    _, _, _, ohne = _lauf(run=9)
    assert mit["best_history"] == ohne["best_history"] and mit["n_accepted"] == ohne["n_accepted"]
    assert len(ohne["pools"]["all"]) == 0 < len(mit["pools"]["all"])


def test_abkuehlung_ist_auf_die_iterationszahl_kalibriert():
    for its in (50, 300):
        assert (C.COOLING_END ** (1.0 / its)) ** its == pytest.approx(C.COOLING_END)


# ------------------------------------------------------------------------------------------------------------------ Auswahl
@pytest.mark.parametrize("cap", [20, 25, 40])
def test_auswahl_ist_nie_schlechter_als_die_alns_loesung_und_waechst_nie_mit_dem_pool(cap):
    inst, D, _, r = _lauf(n=14, cap=cap, its=120)
    werte = {}
    for mode in C.RECORDINGS:
        out = S.select_pool(r["pools"][mode], inst.n)
        assert out["optimal"]
        werte[mode] = out["obj"]
        assert out["obj"] <= r["best_cost"] + 1e-7
        assert sorted(c for m in out["chosen_masks"] for c in mask_customers(m)) == list(range(1, inst.n + 1))
    assert werte["all"] <= werte["accepted"] + 1e-7 <= werte["best"] + 2e-7


def test_auswahl_ueber_dem_pool_ist_nie_unter_dem_optimum():
    inst, D, _, r = _lauf(n=14, cap=25, its=100)
    opt = X.optimum_by_enumeration(D, inst.demands, inst.capacity, r["best_cost"])
    assert opt["proven"]
    sp = S.select_pool(r["pools"]["all"], inst.n)["obj"]
    assert opt["optimum"] - 1e-7 <= sp <= r["best_cost"] + 1e-7


def test_spalten_des_pools_stimmen_mit_dem_pool_ueberein():
    _, _, _, r = _lauf()
    masks, costs = build_columns(r["pools"]["all"])
    assert len(masks) == len(costs) == len(r["pools"]["all"])
    assert [int(m) for m in masks] == r["pools"]["all"].order


# ------------------------------------------------------------------------------------------------------------------ Zufallsquelle
def test_stream_gleiche_seeds_gleiche_werte_und_gueltige_bereiche():
    a, b = Stream(3), Stream(3)
    assert np.array_equal(a.random(5), b.random(5))
    x = Stream(1).random((4, 2))
    assert x.shape == (4, 2) and ((0 <= x) & (x < 1)).all()
    i = Stream(2).integers(3, 9, size=200)
    assert i.min() >= 3 and i.max() <= 8 and set(i) == set(range(3, 9))
    p = Stream(4).permutation(np.arange(10))
    assert sorted(p.tolist()) == list(range(10))
    rng = Stream(5)
    c = {int(rng.choice(4, p=[0.0, 0.5, 0.5, 0.0])) for _ in range(200)}
    assert c == {1, 2}
    with pytest.raises(NotImplementedError):
        Stream(5).choice(4, size=3, p=[0.25] * 4)
    n = Stream(6).normal(0.0, 1.0, size=2000)
    assert abs(float(n.mean())) < 0.1 and 0.9 < float(n.std()) < 1.1
