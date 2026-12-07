"""Randfälle: n = 1, Kapazität über dem Gesamtbedarf, Bedarf gleich Kapazität, Pool nur aus der Startlösung, Knotengrenze 0 und 1, unzulässiger Pool, zwei Reihenfolgen derselben Menge."""

import numpy as np
import pytest

import rpa_alns as A
import rpa_constants as C
import rpa_construction as CN
import rpa_evaluation as ev
import rpa_exact as X
import rpa_scenario as SC
import rpa_solver as S
import rpa_tour as T
from rpa_pool import Pool, route_mask


def _lauf(n, cap, seed=3, its=60, run=1, cl=0):
    inst, D = SC.make_instance(n, seed, cap, cl)
    start = CN.savings_construction(n, D, inst.demands, inst.capacity)
    return inst, D, start, A.alns_pool(D, start, inst.demands, inst.capacity, its, run, **C.SETTINGS["Standard"])


def test_ein_kunde():
    inst, D, start, r = _lauf(1, 25)
    assert start == [[1]] or [list(x) for x in start] == [[1]]
    assert r["best_cost"] == pytest.approx(2 * D[0, 1])
    out = S.select_pool(r["pools"]["all"], 1)
    assert out["optimal"] and out["obj"] == pytest.approx(2 * D[0, 1]) and len(r["pools"]["all"]) == 1
    assert X.held_karp([1], D) == pytest.approx(2 * D[0, 1])


def test_held_karp_ohne_kunden_kostet_nichts():
    assert X.held_karp([], np.zeros((3, 3))) == 0.0


def test_kapazitaet_ueber_dem_gesamtbedarf_ergibt_eine_route():
    inst, D, start, r = _lauf(8, 1000)
    assert len(start) == 1 and len(r["best_routes"]) == 1
    out = S.select_pool(r["pools"]["all"], 8)
    assert out["optimal"] and len(out["chosen"]) == 1
    assert out["obj"] >= X.held_karp(range(1, 9), D) - 1e-9                       # eine Route kann nicht unter ihrer besten Reihenfolge liegen
    assert out["obj"] <= r["best_cost"] + 1e-7


def test_bedarf_gleich_kapazitaet_nur_einzelrouten():
    n = 6
    inst, D = SC.make_instance(n, 4, 15, 0)
    demands = np.array([0] + [15] * n)
    masks, costs = X.route_costs_all(D, demands, 15)
    assert len(masks) == n                                                       # nur die Einzelrouten sind kapazitätsmöglich
    out = S.select_columns(masks, costs, n)
    assert out["optimal"] and out["obj"] == pytest.approx(sum(2 * D[0, i] for i in range(1, n + 1)))
    assert X.count_routes(demands, 15) == n


def test_pool_nur_aus_der_startloesung_gibt_die_startloesung():
    inst, D = SC.make_instance(10, 9, 25, 0)
    start = CN.savings_construction(10, D, inst.demands, inst.capacity)
    pool = Pool()
    for r in start:
        pool.add(r, D)
    out = S.select_pool(pool, 10)
    assert out["optimal"] and out["obj"] == pytest.approx(T.solution_cost(start, D))
    assert sorted(out["chosen_masks"]) == sorted(route_mask(r) for r in start)


def test_pool_der_nicht_alle_kunden_deckt_ist_unzulaessig_ohne_loesung():
    inst, D = SC.make_instance(6, 9, 25, 0)
    pool = Pool()
    pool.add([1, 2], D)
    out = S.select_pool(pool, 6)
    assert out["obj"] is None and out["chosen"] is None and not out["optimal"] and not out["has_solution"]


@pytest.mark.parametrize("limit", [0, 1])
def test_knotengrenze_null_und_eins_kalt_und_warm(limit):
    inst, D, start, r = _lauf(20, 25, its=200)
    pool = r["pools"]["all"]
    kalt = S.select_pool(pool, 20, None, 0, limit)
    warm = S.select_pool(pool, 20, r["best_routes"], 0, limit)
    assert warm["obj"] is not None and warm["obj"] <= r["best_cost"] + 1e-7
    if kalt["obj"] is not None:
        assert kalt["obj"] >= S.select_pool(pool, 20)["obj"] - 1e-7
    assert kalt["nodes"] <= limit + 1 and warm["nodes"] <= limit + 1


def test_zwei_reihenfolgen_derselben_menge_ergeben_eine_spalte_mit_den_kuerzeren_kosten():
    D = np.array([[0, 1, 5, 5], [1, 0, 1, 9], [5, 1, 0, 1], [5, 9, 1, 0]], dtype=float)
    pool = Pool()
    pool.add([1, 3, 2], D)
    pool.add([1, 2, 3], D)
    out = S.select_pool(pool, 3)
    assert out["obj"] == pytest.approx(8.0) and len(pool) == 1


def test_flussmodell_bei_einem_kunden():
    D = np.array([[0, 3.0], [3.0, 0]])
    from rpa_flow import solve_enumeration, solve_flow
    assert solve_flow(D, np.array([0, 4]), 5, 10.0)["obj"] == pytest.approx(6.0)
    assert solve_enumeration(D, np.array([0, 4]), 5, 10.0)["obj"] == pytest.approx(6.0)


def test_live_auswertung_bei_kleinster_und_groesster_live_groesse_laeuft():
    for n in (C.N_MIN, C.LIVE_N_MAX):
        spec = ev.InstanceSpec(n, C.CAPACITY_MIN, 0, 1)
        run = ev.run_once(spec, "Standard", 50, 5)
        assert run["alns"] > 0 and all(m["sp"] <= run["alns"] + 1e-7 for m in run["modes"].values())


def test_live_bezug_ist_bei_kleinem_n_das_bewiesene_optimum():
    spec = ev.InstanceSpec(14, 25, 0, 11)
    runs = [ev.run_once(spec, "Standard", 60, 5 + i) for i in range(2)]
    value, proven = ev.reference_for(spec, runs)
    assert proven and all(r["alns"] >= value - 1e-7 for r in runs)
    spec_gross = ev.InstanceSpec(C.LIVE_N_MAX, 25, 0, 11)
    r = ev.run_once(spec_gross, "Standard", 40, 5)
    value2, proven2 = ev.reference_for(spec_gross, [r])
    assert not proven2 and value2 == min([r["alns"]] + [m["sp"] for m in r["modes"].values()])


def test_reorder_gain_ist_none_bei_zu_langen_routen():
    spec = ev.InstanceSpec(14, 120, 0, 3)
    run = ev.run_once(spec, "Standard", 30, 1)
    if max(len(x) for x in run["best_routes"]) > C.HK_LIVE_MAX:
        assert ev.reorder_gain(spec, run) is None
    else:
        assert ev.reorder_gain(spec, run) <= run["alns"] + 1e-7
