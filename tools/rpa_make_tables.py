"""Erzeuger der eingefrorenen Tabellen `rpa_tables.json` (Messprotokoll der Demo „Routenpool und Auswahl“).

Aufruf (Python des Test-venv, immer `< /dev/null`, `OMP_NUM_THREADS=1`, höchstens ein Rechenprozess zur Zeit):
    rpa_make_tables.py tune            Abstimmung der ALNS-Einstellung (Raster 4 x 4) auf getrennten Instanzen          -> tools/_raw/tune.jsonl
    rpa_make_tables.py tune2           Randprobe: T0 unterhalb des Rasters (nur wenn der beste Punkt am Rand lag)      -> tools/_raw/tune2.jsonl
    rpa_make_tables.py small           Pool-Gewinn n = 20/24/28, 48 Instanzen, bewiesene Optima                          -> tools/_raw/small.jsonl
    rpa_make_tables.py large           Pool-Gewinn n = 40/60, 18 Instanzen, Bezug beste bekannte Lösung                  -> tools/_raw/large.jsonl
    rpa_make_tables.py large2          Nachtrag zu large: Einstellung „V2-Wahl“ auf denselben 18 Instanzen (nach den Befunden von small ergänzt) -> tools/_raw/large2.jsonl
    rpa_make_tables.py solver          „Löser allein“, Fluss-Modell und Aufzählung, ohne und mit Start                    -> tools/_raw/solver.jsonl
    rpa_make_tables.py nodes           Auswahl bei kleiner Knotengrenze, kalt und mit Warmstart, Wiederholbarkeit        -> tools/_raw/nodes.jsonl
    rpa_make_tables.py build           alle Rohdateien -> rpa_tables.json (eingefroren, im Repo)
    rpa_make_tables.py --check         prüft rpa_tables.json: innere Widerspruchsfreiheit und Neu-Rechnen einer Stichprobe (Band 1e-6)
Alle Teile sind fortsetzbar (schon gerechnete Instanzen werden übersprungen). Die Rohdateien liegen in `tools/_raw/` (nicht im Repo).

KRITERIEN, VOR DEM LAUF FESTGELEGT
* Instanz-Zufalls-Seeds getrennt: Abstimmen 1100 bis 1115 (Läufe 9200 bis 9202), Messen klein A 2000 bis 2023 und B 5000 bis 5023, groß 7000 bis 7017,
  Löser allein 6000 bis 6011 (Läufe 9100 bis 9104). Zellen n = 20/24/28 x Kapazität 20/25 x Ballung 0/50 (je 2 Instanzen je Menge), n = 40/60 mit Kapazität 60/120.
* Abstimmen: Raster k in {20, 35, 50, 65} % x T0 in {0,03; 0,1; 0,3; 1,0}, 16 Instanzen mit bewiesenem Optimum, 3 Läufe, Maß = Mittel der Lücken bei 300 und 1000
  Iterationen; der beste Punkt wird „abgestimmt 2“. Liegt er am Rand des Rasters, steht das in der README.
* „Pool hilft“ und „Bestlösungs-Routen helfen“: gepaarte Differenz (Lücke ALNS minus Lücke Auswahl, je Instanz über die Läufe gemittelt) größer als zwei Standardfehler;
  „gleichauf“ (Auswahl nach 300 gegen ALNS allein nach 1000): Betrag der gepaarten Differenz kleiner als zwei Standardfehler, sonst die Seite mit der kleineren Lücke vorn.
* Auswahl: `highspy`, `threads` 1, `mip_rel_gap` 0, Knotengrenze 200 000 (Zeitgrenze 300 s nur Notbremse), kalt. Eine Auswahl gilt nur bei Modellstatus Optimal als bewiesen.
* Gegner „Löser allein“: dieselbe Hilfe wie die ALNS (Start aus der ALNS-Lösung) als eigene Zeile; die Zeit der ALNS wird nicht aus der Zeitgrenze abgezogen."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

import rpa_alns as A  # noqa: E402
import rpa_constants as C  # noqa: E402
import rpa_construction as CN  # noqa: E402
import rpa_exact as X  # noqa: E402
import rpa_flow as F  # noqa: E402
import rpa_scenario as SC  # noqa: E402
import rpa_solver as S  # noqa: E402
import rpa_tour as T  # noqa: E402
from rpa_pool import route_mask  # noqa: E402

RAW = Path(os.environ.get("RPA_RAW", ROOT / "tools" / "_raw"))
TABLES = ROOT / C.TABLES_FILE
TUNE_SEEDS = tuple(range(1100, 1116))
TUNE_RUNS = (9200, 9201, 9202)
GRID_K = (20, 35, 50, 65)
GRID_T0 = (0.03, 0.1, 0.3, 1.0)
RUNS5 = (9100, 9101, 9102, 9103, 9104)
RUNS3 = (9100, 9101, 9102)
BUDGETS = (300, 1000, 3000)
TUNED = "abgestimmt 2"


def small_cells(first_seed):
    out, seed = [], first_seed
    for n in (20, 24, 28):
        for cap in (20, 25):
            for cl in (0, 50):
                for _ in range(2):
                    out.append((n, cap, cl, seed))
                    seed += 1
    return out


def large_cells():
    out, seed = [], 7000
    for n, cap, count in ((40, 60, 4), (40, 120, 2), (60, 60, 8), (60, 120, 4)):
        for i in range(count):
            out.append((n, cap, 50 if i % 2 else 0, seed))
            seed += 1
    return out


def solver_cells():
    out, seed = [], 6000
    for n, cap in ((20, 25), (30, 25), (40, 60)):
        for cl in (0, 50):
            for _ in range(2):
                out.append((n, cap, cl, seed))
                seed += 1
    return out


def tune_cells():
    return [((20, 24, 28)[i % 3], (20, 25)[(i // 3) % 2], (0, 50)[(i // 6) % 2], seed) for i, seed in enumerate(TUNE_SEEDS)]


def prepare(n, cap, cl, seed):
    inst, D = SC.make_instance(n, seed, cap, cl)
    start = CN.savings_construction(n, D, inst.demands, inst.capacity)
    return inst, D, start


def r6(x):
    return None if x is None else round(float(x), 9)


def one_run(inst, D, start, kw, iterations, seed, with_hk=False):
    """Ein ALNS-Lauf, danach die Auswahl über alle drei Pools (kalt, Knotengrenze)."""
    t = time.perf_counter()
    r = A.alns_pool(D, start, inst.demands, inst.capacity, iterations, seed, **kw)
    out = dict(alns=r["best_cost"], alns_sec=round(time.perf_counter() - t, 3), accepted_moves=r["n_accepted"])
    best_masks = {route_mask(x) for x in r["best_routes"]}
    for mode in C.RECORDINGS:
        s = S.select_pool(r["pools"][mode], inst.n)
        out[mode] = dict(sp=r6(s["obj"]), pool=len(r["pools"][mode]), optimal=bool(s["optimal"]), nodes=s["nodes"], sec=round(s["seconds"], 3))
        if mode == "all" and s["chosen_masks"] is not None:
            out[mode]["routes"] = len(s["chosen_masks"])
            out[mode]["new"] = int(sum(1 for m in s["chosen_masks"] if m not in best_masks))
    if with_hk:
        out["hk"] = r6(X.reorder_exact(r["best_routes"], D))
        out["maxlen"] = int(max(len(rt) for rt in r["best_routes"]))
    out["alns"] = r6(out["alns"])
    return out, r


def settings_kw():
    return {name: dict(kw) for name, kw in C.SETTINGS.items()}


def append_done(path):
    return {json.loads(line)["seed"] for line in open(path, encoding="utf-8")} if path.exists() else set()


def jsonl_append(path, rec):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec) + "\n")


def load_jsonl(name):
    path = RAW / f"{name}.jsonl"
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


# ------------------------------------------------------------------------------------------------------------------ tune
def cmd_tune():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "tune.jsonl"
    done = append_done(path)
    for n, cap, cl, seed in tune_cells():
        if seed in done:
            continue
        t0 = time.time()
        inst, D, start = prepare(n, cap, cl, seed)
        runs = {}
        for k in GRID_K:
            for t in GRID_T0:
                for b in (300, 1000):
                    for run in TUNE_RUNS:
                        r = A.alns_pool(D, start, inst.demands, inst.capacity, b, run, k, t)
                        runs[f"{k}|{t}|{b}|{run}"] = r6(r["best_cost"])
        ub = min(runs.values())
        ex = X.optimum_by_enumeration(D, inst.demands, inst.capacity, ub)
        assert ex["proven"], (n, cap, cl, seed)
        jsonl_append(path, dict(seed=seed, n=n, cap=cap, cl=cl, opt=r6(ex["optimum"]), columns=ex["columns"], runs=runs))
        print("tune", n, cap, cl, seed, "opt", round(ex["optimum"], 3), round(time.time() - t0, 1), "s", flush=True)


def tune_result(records):
    """Raster der Maße (Mittel der Lücken bei 300 und 1000 Iterationen, über Läufe und Instanzen) und der beste Punkt."""
    table = {}
    for k in GRID_K:
        for t in GRID_T0:
            gaps = []
            for rec in records:
                for b in (300, 1000):
                    for run in TUNE_RUNS:
                        gaps.append(gap(rec["runs"][f"{k}|{t}|{b}|{run}"], rec["opt"]))
            table[f"{k}|{t}"] = float(np.mean(gaps))
    best = min(table, key=table.get)
    k, t = best.split("|")
    return table, (int(k), float(t))


def gap(v, ref):
    return (v - ref) / ref * 100.0


EXT_K = (35, 50)
EXT_T0 = (0.003, 0.01)


def cmd_tune2():
    """Randprobe, nach dem Abstimmen festgelegt (der beste Punkt des 4 x 4-Rasters lag am Rand T0 = 0,03): dieselben 16 Instanzen und Läufe, k in {35, 50}, T0 in {0,003; 0,01}."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "tune2.jsonl"
    done = append_done(path)
    base = {r["seed"]: r for r in load_jsonl("tune")}
    for n, cap, cl, seed in tune_cells():
        if seed in done:
            continue
        inst, D, start = prepare(n, cap, cl, seed)
        runs = {}
        for k in EXT_K:
            for t in EXT_T0:
                for b in (300, 1000):
                    for run in TUNE_RUNS:
                        runs[f"{k}|{t}|{b}|{run}"] = r6(A.alns_pool(D, start, inst.demands, inst.capacity, b, run, k, t)["best_cost"])
        jsonl_append(path, dict(seed=seed, opt=base[seed]["opt"], runs=runs))
        print("tune2", n, cap, cl, seed, flush=True)


def tune2_result(records):
    """Mittel der Lücken bei 300 und 1000 Iterationen je Punkt der Randprobe."""
    table = {}
    for k in EXT_K:
        for t in EXT_T0:
            table[f"{k}|{t}"] = float(np.mean([gap(rec["runs"][f"{k}|{t}|{b}|{run}"], rec["opt"]) for rec in records for b in (300, 1000) for run in TUNE_RUNS]))
    return table


# ------------------------------------------------------------------------------------------------------------------ small
def cmd_small():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "small.jsonl"
    done = append_done(path)
    sets = settings_kw()
    for which, first in (("A", 2000), ("B", 5000)):
        for n, cap, cl, seed in small_cells(first):
            if seed in done:
                continue
            t0 = time.time()
            inst, D, start = prepare(n, cap, cl, seed)
            arms = {}
            for sname, kw in sets.items():
                for b in BUDGETS:
                    if b == 3000 and sname != TUNED:
                        continue
                    for ci, run in enumerate(RUNS5):
                        if b == 3000 and ci >= 3:
                            continue
                        arms[f"{sname}|{b}|{run}"], _ = one_run(inst, D, start, kw, b, run, with_hk=(sname == TUNED and b in (300, 1000)))
            values = [a["alns"] for a in arms.values()] + [a[m]["sp"] for a in arms.values() for m in C.RECORDINGS]
            ub = min(values)
            ex = X.optimum_by_enumeration(D, inst.demands, inst.capacity, ub)
            assert ex["proven"], (n, cap, cl, seed)
            rec = dict(seed=seed, n=n, cap=cap, cl=cl, set=which, start=r6(T.solution_cost(start, D)), opt=r6(ex["optimum"]), columns=ex["columns"], arms=arms)
            jsonl_append(path, rec)
            print("small", which, n, cap, cl, seed, "opt", round(ex["optimum"], 3), round(time.time() - t0, 1), "s", flush=True)


# ------------------------------------------------------------------------------------------------------------------ large
def cmd_large():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "large.jsonl"
    done = append_done(path)
    sets = settings_kw()
    for n, cap, cl, seed in large_cells():
        if seed in done:
            continue
        t0 = time.time()
        inst, D, start = prepare(n, cap, cl, seed)
        arms = {}
        for sname in ("Standard", TUNED):
            for b in (300, 1000):
                for run in RUNS3:
                    arms[f"{sname}|{b}|{run}"], _ = one_run(inst, D, start, sets[sname], b, run)
        ref, _ = one_run(inst, D, start, sets[TUNED], 3000, RUNS3[0])
        rec = dict(seed=seed, n=n, cap=cap, cl=cl, start=r6(T.solution_cost(start, D)), arms=arms, ref3000=ref)
        jsonl_append(path, rec)
        print("large", n, cap, cl, seed, round(time.time() - t0, 1), "s", flush=True)


def cmd_large2():
    """Nachtrag: dieselben 18 Instanzen und Läufe mit der Einstellung „V2-Wahl“ (bei n = 20 bis 28 war sie die stärkste ALNS; ohne diesen Nachtrag fehlte sie bei n = 40/60).
    Wurde erst nach dem Lauf `small` beschlossen und steht deshalb nicht in den Kriterien oben; die Arme heißen in der Tabelle wie die übrigen."""
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "large2.jsonl"
    done = append_done(path)
    sets = settings_kw()
    for n, cap, cl, seed in large_cells():
        if seed in done:
            continue
        t0 = time.time()
        inst, D, start = prepare(n, cap, cl, seed)
        arms = {}
        for b in (300, 1000):
            for run in RUNS3:
                arms[f"V2-Wahl|{b}|{run}"], _ = one_run(inst, D, start, sets["V2-Wahl"], b, run)
        jsonl_append(path, dict(seed=seed, arms=arms))
        print("large2", n, cap, cl, seed, round(time.time() - t0, 1), "s", flush=True)


# ------------------------------------------------------------------------------------------------------------------ solver
def cmd_solver():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "solver.jsonl"
    done = append_done(path)
    kw = C.SETTINGS[TUNED]
    for n, cap, cl, seed in solver_cells():
        if seed in done:
            continue
        t0 = time.time()
        inst, D, start = prepare(n, cap, cl, seed)
        start_run, r = one_run(inst, D, start, kw, 300, RUNS3[0])
        alns1000 = []
        for run in RUNS3:
            o, _ = one_run(inst, D, start, kw, 1000, run)
            alns1000.append(dict(alns=o["alns"], sp=o["all"]["sp"], sec=round(o["alns_sec"] + o["all"]["sec"], 3)))
        rec = dict(seed=seed, n=n, cap=cap, cl=cl, start300=start_run["alns"], alns1000=alns1000, flow_ohne={}, flow_mit={}, enum_ohne=[], enum_mit=[])
        for budget in (5.0, 10.0):
            for ss in (0, 1, 2):
                o = F.solve_flow(D, inst.demands, inst.capacity, budget, ss)
                rec["flow_ohne"][f"{budget}|{ss}"] = dict(obj=r6(o["obj"]), optimal=o["optimal"], nodes=o["nodes"], sec=round(o["seconds"], 2))
                o = F.solve_flow(D, inst.demands, inst.capacity, budget, ss, r["best_routes"])
                rec["flow_mit"][f"{budget}|{ss}"] = dict(obj=r6(o["obj"]), optimal=o["optimal"], nodes=o["nodes"], sec=round(o["seconds"], 2), start=r6(o["start_cost"]),
                                                        warm=o["warm_accepted"])
        if n == 20:
            for ss in (0, 1, 2):
                for key, st in (("enum_ohne", None), ("enum_mit", r["best_routes"])):
                    o = F.solve_enumeration(D, inst.demands, inst.capacity, 120.0, ss, st)
                    rec[key].append(dict(obj=r6(o["obj"]), optimal=o["optimal"], nodes=o["nodes"], sec=round(o["seconds"], 2), columns=o["columns"],
                                         build=round(o["build_seconds"], 2)))
            ub = min(x["obj"] for x in rec["enum_ohne"] + rec["enum_mit"])
            rec["opt"] = r6(ub) if all(x["optimal"] for x in rec["enum_ohne"] + rec["enum_mit"]) else None
        jsonl_append(path, rec)
        print("solver", n, cap, cl, seed, round(time.time() - t0, 1), "s", flush=True)


# ------------------------------------------------------------------------------------------------------------------ nodes
NODE_LIMITS = (0, 1, 10, 100, 1000, C.NODE_LIMIT)


def cmd_nodes():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / "nodes.jsonl"
    done = append_done(path)
    kw = C.SETTINGS[TUNED]
    picks = [c for c in large_cells() if c[3] in (7000, 7001, 7004, 7005, 7006, 7007, 7014, 7015)]
    for n, cap, cl, seed in picks:
        if seed in done:
            continue
        t0 = time.time()
        inst, D, start = prepare(n, cap, cl, seed)
        r = A.alns_pool(D, start, inst.demands, inst.capacity, 1000, RUNS3[0], **kw)
        pool = r["pools"]["all"]
        arms = {}
        for limit in NODE_LIMITS:
            for warm in (False, True):
                runs = []
                for ss in (0, 1, 2):
                    s = S.select_pool(pool, n, r["best_routes"] if warm else None, ss, limit)
                    runs.append(dict(obj=r6(s["obj"]), status=s["status"], optimal=bool(s["optimal"]), nodes=s["nodes"], iters=s["iters"], sec=round(s["seconds"], 3)))
                again = S.select_pool(pool, n, r["best_routes"] if warm else None, 0, limit)
                repeat = (r6(again["obj"]), again["nodes"], again["iters"], again["status"]) == (runs[0]["obj"], runs[0]["nodes"], runs[0]["iters"], runs[0]["status"])
                arms[f"{limit}|{'warm' if warm else 'kalt'}"] = dict(runs=runs, repeat_equal=repeat)
        rec = dict(seed=seed, n=n, cap=cap, cl=cl, alns=r6(r["best_cost"]), pool=len(pool), arms=arms)
        jsonl_append(path, rec)
        print("nodes", n, cap, cl, seed, "Pool", len(pool), round(time.time() - t0, 1), "s", flush=True)


# ------------------------------------------------------------------------------------------------------------------ build / check
def merged_large():
    """`large` mit den Armen aus `large2` (Einstellung „V2-Wahl“), je Instanz-Zufalls-Seed zusammengeführt."""
    extra = {r["seed"]: r["arms"] for r in load_jsonl("large2")}
    out = []
    for rec in load_jsonl("large"):
        rec["arms"].update(extra.get(rec["seed"], {}))
        out.append(rec)
    return out


def cmd_build():
    tune = load_jsonl("tune")
    table, best = tune_result(tune)
    data = dict(
        meta=dict(highspy=__import__("highspy").__version__ if hasattr(__import__("highspy"), "__version__") else "1.16.1", numpy=np.__version__,
                  python=platform.python_version(), platform=platform.system(), settings=C.SETTINGS, tuned_name=TUNED, node_limit=C.NODE_LIMIT,
                  built=time.strftime("%Y-%m-%d")),
        tune=dict(instances=[dict(seed=r["seed"], n=r["n"], cap=r["cap"], cl=r["cl"], opt=r["opt"]) for r in tune], grid=table, best=list(best),
                  runs=TUNE_RUNS, best_on_edge=bool(best[0] in (GRID_K[0], GRID_K[-1]) or best[1] in (GRID_T0[0], GRID_T0[-1]))),
        tune2=dict(grid=tune2_result(load_jsonl("tune2")) if load_jsonl("tune2") else None, k=list(EXT_K), t0=list(EXT_T0)),
        small=load_jsonl("small"), large=merged_large(), solver=load_jsonl("solver"), nodes=load_jsonl("nodes"),
    )
    TABLES.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8", newline="\n")
    print("geschrieben:", TABLES, f"{TABLES.stat().st_size / 1024:.0f} KB;", {k: len(v) for k, v in data.items() if isinstance(v, list)}, "tune best", best)


def cmd_check():
    data = json.loads(TABLES.read_text(encoding="utf-8"))
    problems = []
    for rec in data["small"]:
        for key, a in rec["arms"].items():
            for mode in C.RECORDINGS:
                m = a[mode]
                if m["sp"] is None or m["sp"] > a["alns"] + 1e-7:
                    problems.append(("Auswahl über der ALNS-Lösung", rec["seed"], key, mode))
                if m["sp"] is not None and m["sp"] < rec["opt"] - 1e-6:
                    problems.append(("Auswahl unter dem bewiesenen Optimum", rec["seed"], key, mode))
                if not m["optimal"]:
                    problems.append(("Auswahl nicht bewiesen optimal", rec["seed"], key, mode))
            if a["alns"] < rec["opt"] - 1e-6:
                problems.append(("ALNS unter dem bewiesenen Optimum", rec["seed"], key))
    print("innere Prüfung:", len(data["small"]), "kleine Instanzen,", len(data["large"]), "große;", len(problems), "Verletzungen")
    sample = [data["small"][0], data["small"][5], data["large"][0]]
    kw = C.SETTINGS[TUNED]
    diffs = []
    for rec in sample:
        inst, D, start = prepare(rec["n"], rec["cap"], rec["cl"], rec["seed"])
        arm = rec["arms"][f"{TUNED}|300|9100"]
        o, _ = one_run(inst, D, start, kw, 300, 9100)
        for name, new, old in (("alns", o["alns"], arm["alns"]), ("all", o["all"]["sp"], arm["all"]["sp"]), ("best", o["best"]["sp"], arm["best"]["sp"])):
            d = abs(new - old) / old
            diffs.append(d)
            if d > 1e-6:
                problems.append(("Neu-Rechnen weicht ab", rec["seed"], name, new, old))
    print("Neu-Rechnen einer Stichprobe (3 Instanzen, abgestimmt 2, 300 Iterationen, Lauf 9100): größte relative Abweichung", f"{max(diffs):.2e}")
    if problems:
        print("PROBLEME:", problems[:10])
        return 1
    print("OK")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", choices=["tune", "tune2", "small", "large", "large2", "solver", "nodes", "build"])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        return cmd_check()
    if not args.cmd:
        ap.error("Befehl fehlt")
    globals()[f"cmd_{args.cmd}"]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
