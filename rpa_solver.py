"""Alle Aufrufe von `highspy` laufen über diese Datei.

**Falle `threads`:** In jeder `Highs`-Instanz muss `threads` gesetzt sein, **bevor im Prozess das erste Mal `run()` lief**; eine zweite Instanz,
nachdem im Prozess ein Lauf mit Standard-`threads` lief, liefert `kError`/`kNotset`, auch wenn sie `threads = 1` setzt (gemessen an
`highspy` 1.16.1; trifft die Streamlit-Sitzung und `pytest`). Darum erzeugt **nur** `make_highs` ein `Highs`-Objekt (`tests/test_solver.py`
prüft, dass keine andere Datei der Demo `highspy.Highs(` aufruft).

Einstellungen: `mip_rel_gap = 0`, `mip_abs_gap = 1e-9` (Voreinstellung 1e-4 beziehungsweise 1e-6 würde „optimal“ melden, obwohl noch eine Lücke offen ist),
`threads = 1`, fester `random_seed`; Arbeitsgrenze als Knotengrenze `mip_max_nodes` (nicht `node_limit`), die Zeitgrenze nur als Notbremse: mit
Knotengrenze, festem `random_seed` und `threads = 1` ist ein Einzelaufruf bitgleich wiederholbar, mit Zeitgrenze nicht."""

import time

import highspy
import numpy as np

import rpa_constants as C
from rpa_pool import build_columns, route_mask

INF = highspy.kHighsInf


def make_highs(seed=0, time_limit=C.EMERGENCY_SECONDS, max_nodes=None):
    """Die einzige Stelle, die ein `Highs`-Objekt anlegt: `threads = 1` und die übrigen Optionen stehen vor dem ersten `run()`."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("random_seed", int(seed))
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", 0.0)
    h.setOptionValue("mip_abs_gap", 1e-9)
    if max_nodes is not None:
        h.setOptionValue("mip_max_nodes", int(max_nodes))
    return h


def csc_from_triplets(rows, cols, vals, n_rows, n_cols):
    """Spaltenweise dünne Matrix (start, index, value) aus Dreiergruppen, ohne scipy."""
    rows = np.asarray(rows, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64)
    vals = np.asarray(vals, dtype=float)
    order = np.lexsort((rows, cols))
    start = np.zeros(n_cols + 1, dtype=np.int64)
    np.add.at(start, cols[order] + 1, 1)
    return np.cumsum(start).astype(np.int32), rows[order].astype(np.int32), vals[order]


def partition_lp(masks, costs, n, integer=True):
    """Set-Partitioning: min c x, jede Kunde (Zeile) von genau einer gewählten Spalte überdeckt, x in {0, 1} (integer) oder [0, 1]."""
    masks = np.asarray(masks, dtype=np.int64)
    ncol = len(masks)
    rows, cols = [], []
    for j in range(n):
        idx = np.nonzero((masks >> j) & 1)[0]
        rows.append(np.full(len(idx), j, dtype=np.int64))
        cols.append(idx)
    start, index, value = csc_from_triplets(np.concatenate(rows) if rows else [], np.concatenate(cols) if cols else [], np.ones(sum(len(c) for c in cols)), n, ncol)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = ncol, n
    lp.col_cost_ = np.asarray(costs, dtype=float)
    lp.col_lower_ = np.zeros(ncol)
    lp.col_upper_ = np.ones(ncol)
    lp.row_lower_ = np.ones(n)
    lp.row_upper_ = np.ones(n)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = start, index, value
    if integer:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * ncol
    return lp


def finish(h, t0):
    """Kennzahlen eines beendeten Laufs: Modellstatus, ob bewiesen optimal, ob eine zulässige Lösung vorliegt, Knoten, Simplexiterationen."""
    info = h.getInfo()
    ms = h.getModelStatus()
    has = info.primal_solution_status == 2
    return dict(
        status=h.modelStatusToString(ms), optimal=(ms == highspy.HighsModelStatus.kOptimal), has_solution=bool(has), seconds=time.perf_counter() - t0,
        nodes=int(info.mip_node_count), iters=int(info.simplex_iteration_count),
        obj=float(info.objective_function_value) if has else None,
        bound=float(info.mip_dual_bound) if np.isfinite(info.mip_dual_bound) else None,
    )


def select_columns(masks, costs, n, warm_cols=None, seed=0, max_nodes=C.NODE_LIMIT, time_limit=C.EMERGENCY_SECONDS):
    """Auswahl: die kostenminimale Aufteilung aller n Kunden in Spalten (Routen) der Liste. `warm_cols` = Indizes einer bekannten zulässigen Aufteilung
    (Warmstart über `setSolution`). Rückgabe: dict(obj, chosen (Spaltenindizes, sortiert), status, optimal, nodes, iters, seconds, warm_accepted, ...).

    `obj` und `chosen` fehlen (None), wenn keine zulässige Lösung vorliegt (kalt bei kleiner Knotengrenze möglich); `optimal` heißt: Modellstatus Optimal
    (bewiesen **über diesen Spalten**)."""
    masks = np.asarray(masks, dtype=np.int64)
    costs = np.asarray(costs, dtype=float)
    ncol = len(masks)
    h = make_highs(seed, time_limit, max_nodes)
    h.passModel(partition_lp(masks, costs, n))
    warm_ok = None
    if warm_cols is not None:
        x0 = np.zeros(ncol)
        x0[np.asarray(warm_cols, dtype=np.int64)] = 1.0
        sol = highspy.HighsSolution()
        sol.col_value = list(x0)
        warm_ok = str(h.setSolution(sol))
    t0 = time.perf_counter()
    h.run()
    out = finish(h, t0)
    out["warm_accepted"] = warm_ok
    if out["has_solution"]:
        x = np.asarray(h.getSolution().col_value)
        chosen = np.nonzero(x > 0.5)[0]
        out["chosen"] = chosen
        out["obj"] = float(costs[chosen].sum())
    else:
        out["chosen"] = None
        out["obj"] = None
    return out


def select_pool(pool, n, warm_routes=None, seed=0, max_nodes=C.NODE_LIMIT, time_limit=C.EMERGENCY_SECONDS):
    """Auswahl über einen `rpa_pool.Pool`. `warm_routes` = Routen einer bekannten Lösung (jede muss im Pool stehen), sonst kalt.

    Zusätzlich zu `select_columns`: `masks`, `costs` (die Spalten) und `chosen_masks` (Masken der gewählten Routen)."""
    masks, costs = build_columns(pool)
    warm_cols = None
    if warm_routes is not None:
        pos = {int(m): i for i, m in enumerate(masks)}
        warm_cols = [pos[route_mask(r)] for r in warm_routes]
    out = select_columns(masks, costs, n, warm_cols, seed, max_nodes, time_limit)
    out["masks"], out["costs"] = masks, costs
    out["chosen_masks"] = [int(masks[j]) for j in out["chosen"]] if out["chosen"] is not None else None
    return out
