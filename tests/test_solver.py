"""Löser-Schicht: `Highs` entsteht nur in `rpa_solver.make_highs`; Optionen; Statusanzeige; Wiederholbarkeit mit Knotengrenze; die Falle `threads`."""

import ast
from pathlib import Path

import highspy

import rpa_constants as C
import rpa_exact as X
import rpa_scenario as SC
import rpa_solver as S

ROOT = Path(__file__).resolve().parent.parent


def test_nur_make_highs_legt_ein_highs_objekt_an():
    treffer = []
    for path in sorted(ROOT.glob("*.py")) + sorted((ROOT / "tools").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "Highs":
                treffer.append((path.name, node.lineno))
    assert [t[0] for t in treffer] == ["rpa_solver.py"], treffer


def test_optionen_stehen_vor_dem_ersten_lauf():
    h = S.make_highs(seed=5, time_limit=7.0, max_nodes=11)
    assert h.getOptionValue("threads")[1] == 1
    assert h.getOptionValue("mip_rel_gap")[1] == 0.0 and h.getOptionValue("mip_abs_gap")[1] == 1e-9
    assert h.getOptionValue("random_seed")[1] == 5 and h.getOptionValue("time_limit")[1] == 7.0 and h.getOptionValue("mip_max_nodes")[1] == 11
    assert h.getOptionValue("output_flag")[1] is False


def test_spaltenmatrix_aus_dreiergruppen():
    start, index, value = S.csc_from_triplets([1, 0, 2, 0], [1, 0, 1, 1], [1, 1, 1, 1], 3, 2)
    assert list(start) == [0, 1, 4] and list(index) == [0, 0, 1, 2] and list(value) == [1, 1, 1, 1]


def test_zweite_instanz_nach_einem_lauf_im_prozess_liefert_weiter_eine_loesung():
    """Die Falle `threads`: eine zweite Instanz nach einem ersten Lauf darf nicht auf kError laufen, weil `make_highs` `threads` vor dem Lauf setzt."""
    inst, D = SC.make_instance(10, 3, 25, 0)
    masks, costs = X.route_costs_all(D, inst.demands, inst.capacity)
    a = S.select_columns(masks, costs, 10)
    b = S.select_columns(masks, costs, 10)
    assert a["optimal"] and b["optimal"] and a["status"] == "Optimal" and abs(a["obj"] - b["obj"]) < 1e-9


def test_status_wird_nur_bei_optimal_als_bewiesen_gemeldet():
    inst, D = SC.make_instance(12, 3, 25, 0)
    masks, costs = X.route_costs_all(D, inst.demands, inst.capacity)
    knapp = S.select_columns(masks, costs, 12, max_nodes=0, time_limit=C.EMERGENCY_SECONDS)
    assert knapp["optimal"] == (knapp["status"] == "Optimal")


def test_wiederholbarkeit_mit_knotengrenze_ueber_mehrere_zufalls_seeds():
    inst, D = SC.make_instance(14, 5, 25, 0)
    masks, costs = X.route_costs_all(D, inst.demands, inst.capacity)
    for seed in (0, 1, 2):
        a = S.select_columns(masks, costs, 14, seed=seed, max_nodes=1000)
        b = S.select_columns(masks, costs, 14, seed=seed, max_nodes=1000)
        assert [a[k] for k in ("obj", "nodes", "iters", "status")] == [b[k] for k in ("obj", "nodes", "iters", "status")]


def test_highspy_version_ist_die_gemessene():
    version = getattr(highspy, "__version__", None)
    if version is not None:
        assert version == "1.16.1"
