"""Orakel (ORACLE-PLAYBOOK): unabhängige Rechenwege gegen Aufzählung, Teilmengen-DP, Held-Karp, `scipy.optimize.milp` und das Fluss-Modell.

Das Orakel kennt weder `highspy` noch `rpa_exact`: Reihenfolgen durch Aufzählung aller Permutationen, Aufteilungen durch Aufzählung aller Mengenaufteilungen.
Die Zahl der Zufallsinstanzen steht in `RPA_ORACLE_N` (Standard 40; ein Lauf mit 250 geschah im Bauprotokoll, siehe README)."""

import itertools
import os

import numpy as np
import pytest

import rpa_constants as C
import rpa_exact as X
import rpa_flow as F
import rpa_scenario as SC
import rpa_solver as S
from rpa_pool import route_mask

N_ORACLE = int(os.environ.get("RPA_ORACLE_N", "40"))


def _inst(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 8))
    xy = rng.random((n + 1, 2)) * 100
    demands = np.concatenate([[0], rng.integers(1, 10, size=n)]).astype(np.int64)
    cap = int(rng.integers(9, 26))
    D = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
    return n, D, demands, cap


def _tour_perm(S_, D):
    best = float("inf")
    for o in itertools.permutations(S_):
        path = (0,) + o + (0,)
        best = min(best, sum(D[path[i], path[i + 1]] for i in range(len(path) - 1)))
    return best


def _routes(n, D, demands, cap):
    out = {}
    for k in range(1, n + 1):
        for S_ in itertools.combinations(range(1, n + 1), k):
            if sum(int(demands[i]) for i in S_) <= cap:
                out[S_] = _tour_perm(S_, D)
    return out


def _set_partitions(items):
    items = list(items)
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for k in range(len(rest) + 1):
        for comb in itertools.combinations(rest, k):
            for p in _set_partitions([x for x in rest if x not in comb]):
                yield [(first,) + comb] + p


def _brute_optimum(n, routes):
    best = float("inf")
    for p in _set_partitions(range(1, n + 1)):
        if all(tuple(sorted(b)) in routes for b in p):
            best = min(best, sum(routes[tuple(sorted(b))] for b in p))
    return best


@pytest.mark.parametrize("seed", range(N_ORACLE))
def test_optimum_durch_aufzaehlung_gleich_brute_force_gleich_teilmengen_dp(seed):
    n, D, demands, cap = _inst(seed)
    routes = _routes(n, D, demands, cap)
    brute = _brute_optimum(n, routes)
    dp = X.brute_force_partitions({route_mask(S_): c for S_, c in routes.items()}, n)
    masks, costs = X.route_costs_all(D, demands, cap)
    assert len(masks) == len(routes)
    assert dict(zip((int(m) for m in masks), (float(c) for c in costs))).keys() == {route_mask(S_) for S_ in routes}
    sel = S.select_columns(masks, costs, n)
    opt = X.optimum_by_enumeration(D, demands, cap, brute + 1.0)
    assert sel["optimal"] and opt["proven"]
    assert abs(sel["obj"] - brute) < 1e-7 and abs(dp - brute) < 1e-7 and abs(opt["optimum"] - brute) < 1e-7


@pytest.mark.parametrize("seed", range(N_ORACLE))
def test_held_karp_gleich_aufzaehlung_aller_reihenfolgen(seed):
    n, D, demands, cap = _inst(seed)
    for S_ in _routes(n, D, demands, cap):
        assert abs(X.held_karp(S_, D) - _tour_perm(S_, D)) < 1e-9


@pytest.mark.parametrize("seed", range(N_ORACLE))
def test_auswahl_ueber_zufaelligem_pool_gleich_dp_und_scipy(seed):
    sp = pytest.importorskip("scipy.optimize")
    n, D, demands, cap = _inst(1000 + seed)
    routes = _routes(n, D, demands, cap)
    rng = np.random.default_rng(seed)
    pool = {S_: c for S_, c in routes.items() if len(S_) == 1 or rng.random() < 0.5}      # alle Einzelrouten: der Pool ist immer zulässig
    cols = sorted(pool)
    masks = np.array([route_mask(S_) for S_ in cols])
    costs = np.array([pool[S_] for S_ in cols])
    out = S.select_columns(masks, costs, n)
    dp = X.brute_force_partitions({int(m): float(c) for m, c in zip(masks, costs)}, n)
    A = np.zeros((n, len(cols)))
    for j, S_ in enumerate(cols):
        for i in S_:
            A[i - 1, j] = 1
    ref = sp.milp(costs, constraints=sp.LinearConstraint(A, np.ones(n), np.ones(n)), integrality=np.ones(len(cols)), bounds=sp.Bounds(0, 1), options=dict(mip_rel_gap=0.0))
    assert out["optimal"] and ref.status == 0
    assert abs(out["obj"] - dp) < 1e-7 and abs(out["obj"] - ref.fun) < 1e-6
    assert abs(_brute_optimum(n, pool) - out["obj"]) < 1e-7                                # Aufzählung der Aufteilungen über den Pool


@pytest.mark.parametrize("seed", range(min(N_ORACLE, 25)))
def test_fluss_modell_trifft_das_optimum_auf_winzigen_instanzen(seed):
    n, D, demands, cap = _inst(2000 + seed)
    brute = _brute_optimum(n, _routes(n, D, demands, cap))
    out = F.solve_flow(D, demands, cap, 60.0, 0)
    assert out["optimal"] and abs(out["obj"] - brute) < 1e-6
    mit = F.solve_flow(D, demands, cap, 60.0, 0, [[i] for i in range(1, n + 1)])           # Start: jeder Kunde allein
    assert mit["optimal"] and abs(mit["obj"] - brute) < 1e-6 and mit["obj"] <= mit["start_cost"] + 1e-9


@pytest.mark.parametrize("seed", range(min(N_ORACLE, 12)))
def test_enumerationsmodell_mit_und_ohne_start_gleich(seed):
    n, D, demands, cap = _inst(3000 + seed)
    brute = _brute_optimum(n, _routes(n, D, demands, cap))
    a = F.solve_enumeration(D, demands, cap, 60.0, 0)
    b = F.solve_enumeration(D, demands, cap, 60.0, 0, [[i] for i in range(1, n + 1)])
    assert a["optimal"] and b["optimal"] and abs(a["obj"] - brute) < 1e-6 and abs(b["obj"] - brute) < 1e-6


@pytest.mark.parametrize("seed", range(min(N_ORACLE, 10)))
def test_alns_und_auswahl_liegen_nie_unter_dem_bewiesenen_optimum(seed):
    import rpa_alns as A
    import rpa_construction as CN
    inst, D = SC.make_instance(10, 300 + seed, 20, 0)
    brute = _brute_optimum_dp(inst, D)
    start = CN.savings_construction(10, D, inst.demands, inst.capacity)
    r = A.alns_pool(D, start, inst.demands, inst.capacity, 80, 1, **C.SETTINGS["Standard"])
    sel = S.select_pool(r["pools"]["all"], 10)
    assert brute - 1e-7 <= sel["obj"] <= r["best_cost"] + 1e-7


def _brute_optimum_dp(inst, D):
    masks, costs = X.route_costs_all(D, inst.demands, inst.capacity)
    return X.brute_force_partitions({int(m): float(c) for m, c in zip(masks, costs)}, inst.n)
