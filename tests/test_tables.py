"""Eingefrorene Tabellen: Auswertungsfunktionen an handgesetzten Mini-Datensätzen; Aufbau und innere Widerspruchsfreiheit von `rpa_tables.json`; Neu-Rechnen einer Stichprobe."""

import math

import numpy as np
import pytest

import rpa_constants as C
import rpa_tables as TB


def _arm(alns, best, acc, alle, pool=(5, 6, 8), routes=3, new=1, hk=None):
    arm = dict(alns=alns, best=dict(sp=best, pool=pool[0], optimal=True), accepted=dict(sp=acc, pool=pool[1], optimal=True),
               all=dict(sp=alle, pool=pool[2], optimal=True, routes=routes, new=new))
    if hk is not None:
        arm["hk"] = hk
    return arm


def _rec(opt, alns, alle, setting="s", budget=300, runs=(0, 1), cap=25, n=20, **kw):
    arms = {f"{setting}|{budget}|{r}": _arm(a, a, a, v, **kw) for r, (a, v) in zip(runs, zip(alns, alle))}
    return dict(opt=opt, n=n, cap=cap, arms=arms)


# ------------------------------------------------------------------------------------------------------------------ Kennzahlen
def test_gap_und_standardfehler_von_hand():
    assert TB.gap(102.0, 100.0) == pytest.approx(2.0)
    assert TB.se([1.0, 3.0]) == pytest.approx(1.0)                      # Standardabweichung sqrt(2), geteilt durch sqrt(2)
    assert math.isnan(TB.se([1.0]))


def test_paired_gewinn_standardfehler_und_zaehlungen():
    # Bezug 100; Instanz 1: Läufe ALNS 102, 104 -> Auswahl 101, 104 (Lücke ALNS 3, Auswahl 2,5, Gewinn 0,5); Instanz 2: ALNS 101 -> 101 (Gewinn 0)
    a = _rec(100.0, (102.0, 104.0), (101.0, 104.0))
    b = _rec(100.0, (101.0, 101.0), (101.0, 101.0))
    p = TB.paired([a, b], "s", 300)
    assert p["alns"] == pytest.approx((3.0 + 1.0) / 2) and p["sp"] == pytest.approx((2.5 + 1.0) / 2)
    assert p["diff"] == pytest.approx(0.25) and p["se"] == pytest.approx(np.std([0.5, 0.0], ddof=1) / math.sqrt(2))
    assert (p["better_inst"], p["better_runs"], p["n_inst"], p["n_runs"], p["worse_inst"]) == (1, 1, 2, 4, 0)
    assert p["pool"] == 8.0


def test_gleiche_iterationen_gepaart_negativ_heisst_pool_vorn():
    kurz = _rec(100.0, (105.0, 105.0), (101.0, 101.0), budget=300)
    lang = _rec(100.0, (103.0, 103.0), (102.0, 102.0), budget=1000)
    kurz["arms"].update(lang["arms"])
    g = TB.same_iterations([kurz], "s")
    assert g["pool"] == pytest.approx(1.0) and g["alns"] == pytest.approx(3.0) and g["diff"] == pytest.approx(-2.0)
    assert (g["pool_front"], g["alns_front"], g["n"]) == (1, 0, 1)


def test_best_known_ist_das_minimum_aller_werte_und_reference_bevorzugt_das_optimum():
    arms = {"s|300|0": _arm(110.0, 109.0, 108.0, 107.0)}
    rec = dict(arms=arms, ref3000=_arm(106.0, 106.0, 105.0, 104.0))
    assert TB.best_known(rec) == 104.0 and TB.reference(rec) == 104.0
    assert TB.reference(dict(opt=99.0, arms=arms)) == 99.0


def test_herkunft_und_lauf_seeds():
    r = _rec(100.0, (101.0, 101.0), (100.5, 100.5), routes=4, new=2)
    assert TB.runs_of(r, "s", 300) == [0, 1] and TB.runs_of(r, "x", 300) == []
    assert TB.origin([r], "s", 300) == (4.0, 2.0)


def test_gemischte_instanzen_und_gewinnanteil():
    a = _rec(100.0, (102.0, 102.0), (101.0, 102.0))                      # Lauf 0 besser, Lauf 1 nicht: gemischt
    b = _rec(100.0, (102.0, 102.0), (101.0, 101.0), cap=60, n=40)
    assert TB.mixed_instances([a, b], "s", 300) == 1
    assert TB.gain_share([a, b], "s", 300, (40, 60)) == pytest.approx(1.0 / (0.5 + 1.0))


def test_solver_bezug_und_luecken_mit_fehlenden_loesungen():
    rec = dict(opt=None, start300=105.0, alns1000=[dict(alns=103.0, sp=102.0)],
               flow_ohne={"5.0|0": dict(obj=None), "5.0|1": dict(obj=110.0), "10.0|0": dict(obj=104.0)},
               flow_mit={"5.0|0": dict(obj=102.0), "5.0|1": dict(obj=101.0)})
    assert TB.solver_reference(rec) == 101.0
    g, inst, none, total = TB.solver_gaps([rec], "flow_ohne", 5.0)
    assert (inst, none, total) == (1, 1, 2) and g == pytest.approx(TB.gap(110.0, 101.0))
    assert TB.solver_reference(dict(rec, opt=100.0)) == 100.0


# ------------------------------------------------------------------------------------------------------------------ Datei
@pytest.fixture(scope="module")
def tab():
    data = TB.load()
    assert data is not None, "rpa_tables.json fehlt: tools/rpa_make_tables.py build"
    return data


def test_aufbau_und_umfang(tab):
    assert tab["meta"]["highspy"] == "1.16.1" and tab["meta"]["node_limit"] == C.NODE_LIMIT and tab["meta"]["tuned_name"] == C.DEFAULT_SETTING
    assert tab["meta"]["settings"] == C.SETTINGS
    assert [len(tab[k]) for k in ("small", "large", "solver", "nodes")] == [48, 18, 12, 8]
    assert {r["set"] for r in tab["small"]} == {"A", "B"}
    assert sorted(r["seed"] for r in tab["small"]) == list(range(2000, 2024)) + list(range(5000, 5024))
    assert sorted(r["seed"] for r in tab["large"]) == list(range(7000, 7018))
    assert sorted(r["seed"] for r in tab["solver"]) == list(range(6000, 6012))
    assert len(tab["tune"]["instances"]) == 16 and sorted(r["seed"] for r in tab["tune"]["instances"]) == list(range(1100, 1116))
    assert not {r["seed"] for r in tab["tune"]["instances"]} & ({r["seed"] for r in tab["small"]} | {r["seed"] for r in tab["large"]} | {r["seed"] for r in tab["solver"]})


def test_abstimmung_der_einstellung_passt_zum_raster(tab):
    best = tab["tune"]["best"]
    assert C.SETTINGS[C.DEFAULT_SETTING] == {"k_percent": best[0], "t0_factor": best[1]}
    grid = tab["tune"]["grid"]
    assert len(grid) == 16 and grid[f"{best[0]}|{best[1]}"] == min(grid.values())


def test_kleine_instanzen_innere_widerspruchsfreiheit(tab):
    for rec in tab["small"]:
        names = {k.split("|")[0] for k in rec["arms"]}
        assert names == set(C.SETTINGS)
        for key, a in rec["arms"].items():
            for mode in C.RECORDINGS:
                m = a[mode]
                assert m["optimal"] and rec["opt"] - 1e-6 <= m["sp"] <= a["alns"] + 1e-7, (rec["seed"], key, mode)
            assert a["alns"] >= rec["opt"] - 1e-6
            assert a["best"]["pool"] <= a["accepted"]["pool"] <= a["all"]["pool"]
            assert a["all"]["sp"] <= a["accepted"]["sp"] + 1e-7 <= a["best"]["sp"] + 2e-7
        assert len(TB.runs_of(rec, C.DEFAULT_SETTING, 300)) == 5 and len(TB.runs_of(rec, C.DEFAULT_SETTING, 3000)) == 3
        assert len(TB.runs_of(rec, "Standard", 3000)) == 0


def test_grosse_instanzen_innere_widerspruchsfreiheit(tab):
    cells = {}
    for rec in tab["large"]:
        cells[(rec["n"], rec["cap"])] = cells.get((rec["n"], rec["cap"]), 0) + 1
        ref = TB.best_known(rec)
        for a in rec["arms"].values():
            assert all(a[m]["optimal"] and a[m]["sp"] <= a["alns"] + 1e-7 for m in C.RECORDINGS)
            assert a["alns"] >= ref - 1e-9
    assert cells == {(40, 60): 4, (40, 120): 2, (60, 60): 8, (60, 120): 4}


def test_knotentabelle_aufbau(tab):
    for rec in tab["nodes"]:
        assert set(rec["arms"]) == {f"{limit}|{tag}" for limit in (0, 1, 10, 100, 1000, C.NODE_LIMIT) for tag in ("kalt", "warm")}
        for key, arm in rec["arms"].items():
            assert len(arm["runs"]) == 3
            if key.endswith("|warm"):
                assert all(r["obj"] is not None and r["obj"] <= rec["alns"] + 1e-6 for r in arm["runs"]), (rec["seed"], key)
            if key.startswith(f"{C.NODE_LIMIT}|"):
                assert all(r["optimal"] for r in arm["runs"])


def test_neu_rechnen_einer_stichprobe_stimmt_mit_der_tabelle_ueberein(tab):
    """Bitgleichheit der Zufallsquelle und des Lösers auf dieser Plattform (die CI läuft unter Linux): Band 1e-6 relativ."""
    import rpa_alns as A
    import rpa_construction as CN
    import rpa_scenario as SC
    import rpa_solver as S
    for rec in (tab["small"][0], tab["small"][7]):
        inst, D = SC.make_instance(rec["n"], rec["seed"], rec["cap"], rec["cl"])
        start = CN.savings_construction(rec["n"], D, inst.demands, inst.capacity)
        r = A.alns_pool(D, start, inst.demands, inst.capacity, 300, 9100, **C.SETTINGS[C.DEFAULT_SETTING])
        arm = rec["arms"][f"{C.DEFAULT_SETTING}|300|9100"]
        assert abs(r["best_cost"] - arm["alns"]) / arm["alns"] < 1e-6
        for mode in C.RECORDINGS:
            sp = S.select_pool(r["pools"][mode], rec["n"])["obj"]
            assert abs(sp - arm[mode]["sp"]) / arm[mode]["sp"] < 1e-6 and len(r["pools"][mode]) == arm[mode]["pool"]
