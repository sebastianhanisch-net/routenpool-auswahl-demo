"""Exakte Bausteine: kürzeste Reihenfolge einer Kundenmenge (Held-Karp), Aufzählung aller kapazitätsmöglichen Routen und das bewiesene Optimum.

* `held_karp(customers, D)`: Kosten der kürzesten Tour Depot -> alle Kunden der Menge -> Depot (Teilmengen-DP, eine Menge).
* `reorder_exact(routes, D)`: dieselben Routen, je Route in bester Reihenfolge (Kontrollzahl „Umordnen“).
* `route_costs_all(D, demands, capacity)`: alle nichtleeren Kundenmengen mit Bedarf <= Kapazität samt Held-Karp-Kosten (alle Mengen auf einmal, numpy).
* `optimum_by_enumeration(D, demands, capacity, upper_bound)`: bewiesenes Optimum des CVRP als Auswahl über alle Routen. Mit Fixieren nach reduzierten
  Kosten: Aus der LP-Lösung folgt für jede Aufteilung x: Kosten(x) = z_LP + Σ rc_j x_j; jede Aufteilung mit Kosten <= UB (UB = Wert einer bekannten
  zulässigen Lösung) benutzt nur Spalten mit rc_j <= UB - z_LP. Alle anderen Spalten fallen weg, ohne das Optimum zu verlieren.
  Gilt nur mit `mip_rel_gap = 0` und Modellstatus Optimal (`rpa_solver`)."""

import itertools

import numpy as np

import rpa_solver as S


def held_karp(customers, D):
    """Kosten der kürzesten Tour Depot -> alle `customers` -> Depot (Held-Karp über Teilmengen der Route)."""
    c = [int(x) for x in customers]
    k = len(c)
    if k == 0:
        return 0.0
    if k == 1:
        return float(D[0, c[0]] + D[c[0], 0])
    dp = {}
    for i in range(k):
        dp[(1 << i, i)] = float(D[0, c[i]])
    for size in range(2, k + 1):
        for sub in itertools.combinations(range(k), size):
            m = 0
            for i in sub:
                m |= 1 << i
            for j in sub:
                pm = m ^ (1 << j)
                dp[(m, j)] = min(dp[(pm, i)] + float(D[c[i], c[j]]) for i in sub if i != j)
    full = (1 << k) - 1
    return min(dp[(full, j)] + float(D[c[j], 0]) for j in range(k))


def reorder_exact(routes, D):
    """Summe der Held-Karp-Kosten der Routen: die Lösung, wenn jede Route in bester Reihenfolge gefahren wird (Kundenmengen bleiben)."""
    return float(sum(held_karp(r, D) for r in routes))


def feasible_masks(demands, capacity):
    """Alle nichtleeren Kundenmengen (Bitmasken) mit Bedarf <= Kapazität, je Größe eine sortierte Liste."""
    n = len(demands) - 1
    dem = np.asarray(demands[1:], dtype=np.int64)
    levels = [np.array([1 << j for j in range(n) if dem[j] <= capacity], dtype=np.int64)]
    loads = [np.array([dem[j] for j in range(n) if dem[j] <= capacity], dtype=np.int64)]
    while len(levels[-1]) > 0:
        cur, cl = levels[-1], loads[-1]
        highest = np.floor(np.log2(cur)).astype(np.int64)          # nur höhere Bits anfügen: jede Menge genau einmal
        out_m, out_l = [], []
        for j in range(n):
            sel = (highest < j) & (cl + dem[j] <= capacity)
            if sel.any():
                out_m.append(cur[sel] | (1 << j))
                out_l.append(cl[sel] + dem[j])
        if not out_m:
            break
        m, lo = np.concatenate(out_m), np.concatenate(out_l)
        o = np.argsort(m)
        levels.append(m[o])
        loads.append(lo[o])
    return levels


def count_routes(demands, capacity):
    """Zahl der kapazitätsmöglichen Kundenmengen (Spalten der Aufzählung)."""
    return int(sum(len(level) for level in feasible_masks(demands, capacity)))


def route_costs_all(D, demands, capacity):
    """(masks, costs): alle kapazitätsmöglichen Kundenmengen (aufsteigend nach Maske) und die Kosten ihrer kürzesten Tour (Held-Karp, numpy)."""
    n = len(demands) - 1
    levels = feasible_masks(demands, capacity)
    masks = np.sort(np.concatenate(levels))
    total = len(masks)
    dp = np.full((total, n), np.inf)
    Dc = np.asarray(D)[1:, 1:]
    bits = (1 << np.arange(n)).astype(np.int64)
    for j in range(n):
        pos = np.searchsorted(masks, bits[j])
        if pos < total and masks[pos] == bits[j]:
            dp[pos, j] = D[0, j + 1]
    for level in levels[1:]:
        for j in range(n):
            sel = level[(level & bits[j]) != 0]
            if len(sel) == 0:
                continue
            prev = sel ^ bits[j]
            ip = np.searchsorted(masks, prev)
            iq = np.searchsorted(masks, sel)
            dp[iq, j] = (dp[ip] + Dc[:, j][None, :]).min(axis=1)
    costs = (dp + np.asarray(D)[1:, 0][None, :]).min(axis=1)
    return masks, costs


def reduced_costs(masks, costs, duals, n):
    """rc_j = c_j - Σ_{i in S_j} y_i für alle Spalten."""
    masks = np.asarray(masks, dtype=np.int64)
    rc = np.asarray(costs, dtype=float).copy()
    for i in range(n):
        rc -= duals[i] * ((masks >> i) & 1)
    return rc


def optimum_by_enumeration(D, demands, capacity, upper_bound, time_limit=120.0):
    """Bewiesenes Optimum des CVRP durch Auswahl über alle kapazitätsmöglichen Routen (mit Fixieren nach reduzierten Kosten).

    `upper_bound`: Wert einer zulässigen Lösung (zum Beispiel einer ALNS-Lösung). Rückgabe: dict(optimum, proven (bool), columns, kept, lp, nodes, seconds, status)."""
    n = len(demands) - 1
    masks, costs = route_costs_all(D, demands, capacity)
    h = S.make_highs(0, time_limit)
    lp = S.partition_lp(masks, costs, n, integer=False)
    lp.col_upper_ = np.full(len(masks), S.INF)
    h.passModel(lp)
    h.run()
    z_lp = float(h.getInfo().objective_function_value)
    duals = np.asarray(h.getSolution().row_dual, dtype=float)
    rc = reduced_costs(masks, costs, duals, n)
    keep = rc <= upper_bound - z_lp + 1e-6
    out = S.select_columns(masks[keep], costs[keep], n, time_limit=time_limit)
    return dict(optimum=out["obj"], proven=bool(out["optimal"]), columns=int(len(masks)), kept=int(keep.sum()), lp=z_lp, nodes=out["nodes"],
                seconds=out["seconds"], status=out["status"])


def brute_force_partitions(costs_by_mask, n):
    """Kleinstes Gesamtgewicht einer Aufteilung aller Kunden 1 .. n in Mengen aus `costs_by_mask` (dict Maske -> Kosten) per Teilmengen-DP (zweites Verfahren).

    Gibt None zurück, wenn es keine Aufteilung gibt."""
    full = (1 << n) - 1
    best = {0: 0.0}
    for s in range(1, full + 1):
        low = s & -s
        value = None
        sub = s
        while sub:
            if sub & low and sub in costs_by_mask and (s ^ sub) in best:
                c = costs_by_mask[sub] + best[s ^ sub]
                if value is None or c < value:
                    value = c
            sub = (sub - 1) & s
        if value is not None:
            best[s] = value
    return best.get(full)
