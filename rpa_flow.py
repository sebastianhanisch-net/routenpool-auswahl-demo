"""Kompaktes Fluss-Modell des CVRP (zwei Indizes, Ladungsvariablen nach Miller-Tucker-Zemlin) und das Aufzählungsmodell als „Löser allein“.

Fluss-Modell (Knoten 0 = Depot, 1 .. n Kunden, Bogen (i, j) für alle i ≠ j):
    min Σ d_ij x_ij   unter   Σ_i x_ij = 1 und Σ_j x_ji = 1 (jeder Kunde j, ein Ein- und ein Ausgang),
    u_j >= u_i + q_j - Q (1 - x_ij)  (jedes Kundenpaar i ≠ j),   q_j <= u_j <= Q,   x_ij in {0, 1}.
Die Ladung u_j (kumulierter Bedarf bis einschließlich Kunde j) verbietet Teiltouren ohne Depot und über der Kapazität. Das Depot hat keine
Gradgleichung, die Zahl der Touren ist frei. Dieses Modell ist **schwächer** als die Aufzählung aller Routen (kleinere LP-Schranke), deshalb
wird es getrennt vom Aufzählungsmodell gezeigt. Beide laufen über `rpa_solver.make_highs` (Optionen, `threads = 1`)."""

import time

import highspy
import numpy as np

import rpa_constants as C
import rpa_exact as X
import rpa_solver as S
from rpa_pool import route_mask


def flow_model(D, demands, capacity):
    """(HighsLp, arcs, n_arc): das Fluss-Modell; Variablen 0 .. n_arc - 1 sind die Bögen, danach folgen die n Ladungen."""
    n = len(demands) - 1
    N = n + 1
    dem = np.asarray(demands, dtype=float)
    Q = float(capacity)
    arcs = [(i, j) for i in range(N) for j in range(N) if i != j]
    arc_index = {a: k for k, a in enumerate(arcs)}
    n_arc = len(arcs)
    n_var = n_arc + n
    cost = np.zeros(n_var)
    for (i, j), k in arc_index.items():
        cost[k] = D[i, j]
    rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for j in range(1, N):
        for i in range(N):
            if i != j:
                rows.append(r)
                cols.append(arc_index[(i, j)])
                vals.append(1.0)
        lo.append(1.0)
        hi.append(1.0)
        r += 1
        for i in range(N):
            if i != j:
                rows.append(r)
                cols.append(arc_index[(j, i)])
                vals.append(1.0)
        lo.append(1.0)
        hi.append(1.0)
        r += 1
    for i in range(1, N):
        for j in range(1, N):
            if i != j:
                rows += [r, r, r]
                cols += [n_arc + j - 1, n_arc + i - 1, arc_index[(i, j)]]
                vals += [1.0, -1.0, -Q]
                lo.append(dem[j] - Q)
                hi.append(S.INF)
                r += 1
    start, index, value = S.csc_from_triplets(rows, cols, vals, r, n_var)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n_var, r
    lp.col_cost_ = cost
    lp.col_lower_ = np.concatenate([np.zeros(n_arc), dem[1:]])
    lp.col_upper_ = np.concatenate([np.ones(n_arc), np.full(n, Q)])
    lp.row_lower_, lp.row_upper_ = np.array(lo), np.array(hi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, value
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n_arc + [highspy.HighsVarType.kContinuous] * n
    return lp, arcs, n_arc


def flow_start(routes, D, demands, arcs, n_arc):
    """Startvektor des Fluss-Modells aus Routen (Bögen und Ladungen); zweiter Rückgabewert: Kosten der Routen."""
    arc_index = {a: k for k, a in enumerate(arcs)}
    n = len(demands) - 1
    x0 = np.zeros(n_arc + n)
    total = 0.0
    for route in routes:
        path = [0] + [int(v) for v in route] + [0]
        load = 0.0
        for a, b in zip(path[:-1], path[1:]):
            x0[arc_index[(a, b)]] = 1.0
            total += float(D[a, b])
            if b != 0:
                load += float(demands[b])
                x0[n_arc + b - 1] = load
    return x0, total


def solve_flow(D, demands, capacity, time_limit, seed=0, start_routes=None):
    """Fluss-Modell mit Zeitgrenze, optional mit einer ALNS-Lösung als Start (`setSolution`). Rückgabe: dict(obj, optimal, status, nodes, seconds,
    start_cost, bound); `obj` None, wenn keine Lösung vorliegt. Mit Start ist `obj` nie größer als `start_cost` (Konstruktion)."""
    lp, arcs, n_arc = flow_model(D, demands, capacity)
    h = S.make_highs(seed, time_limit)
    h.passModel(lp)
    start_cost = None
    warm = None
    if start_routes is not None:
        x0, start_cost = flow_start(start_routes, D, demands, arcs, n_arc)
        sol = highspy.HighsSolution()
        sol.col_value = list(x0)
        warm = str(h.setSolution(sol))
    t0 = time.perf_counter()
    h.run()
    out = S.finish(h, t0)
    out["start_cost"], out["warm_accepted"] = start_cost, warm
    return out


def solve_enumeration(D, demands, capacity, time_limit, seed=0, start_routes=None):
    """Aufzählungsmodell: Auswahl über alle kapazitätsmöglichen Routen, optional mit einer Lösung als Start (ihre Mengen sind Spalten).
    Rückgabe: dict wie `rpa_solver.select_columns` plus `columns` (Zahl der Spalten) und `build_seconds` (Zeit für Aufzählung und Held-Karp)."""
    t0 = time.perf_counter()
    masks, costs = X.route_costs_all(D, demands, capacity)
    build = time.perf_counter() - t0
    warm_cols = None
    start_cost = None
    if start_routes is not None:
        pos = {int(m): i for i, m in enumerate(masks)}
        warm_cols = [pos[route_mask(r)] for r in start_routes]
        start_cost = float(sum(costs[j] for j in warm_cols))
    out = S.select_columns(masks, costs, len(demands) - 1, warm_cols, seed, C.NODE_LIMIT, time_limit)
    out.update(columns=int(len(masks)), build_seconds=build, start_cost=start_cost)
    return out
