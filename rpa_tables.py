"""Eingefrorene Messtabellen (`rpa_tables.json`, Erzeuger `tools/rpa_make_tables.py`) und ihre Kennzahlen.

Die Rohwerte stehen je Instanz und Lauf in der Datei; alle Mittel, Standardfehler und Zählungen werden hier daraus gebildet, nie von Hand
eingetragen. Lücke = (Wert - Bezug) / Bezug in Prozent. Bezug ist bei den kleinen Instanzen (n = 20 bis 28) das bewiesene Optimum
(Aufzählung aller Routen), bei den großen (n = 40, 60) die beste bekannte Lösung: das Minimum aller Werte, die auf der Instanz gemessen
wurden; diese Lücke ist eine Untergrenze der Lücke zum Optimum. Je Instanz wird zuerst über die Läufe gemittelt, die Standardfehler laufen über die Instanzen."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import rpa_constants as C

TABLES_PATH = Path(__file__).resolve().parent / C.TABLES_FILE
EPS = 1e-9


@lru_cache(maxsize=1)
def load():
    """Der Inhalt von `rpa_tables.json` (None, wenn die Datei fehlt)."""
    if not TABLES_PATH.exists():
        return None
    return json.loads(TABLES_PATH.read_text(encoding="utf-8"))


def gap(value, reference):
    """Lücke in Prozent des Bezugs."""
    return (value - reference) / reference * 100.0


def se(values):
    """Standardfehler des Mittels (ddof = 1); NaN bei weniger als zwei Werten."""
    x = np.asarray(values, dtype=float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def best_known(rec):
    """Beste bekannte Lösung einer großen Instanz: das Minimum aller gemessenen Werte (ALNS und Auswahlen, auch der Referenzlauf mit 3000 Iterationen)."""
    values = [a["alns"] for a in rec["arms"].values()] + [a[m]["sp"] for a in rec["arms"].values() for m in C.RECORDINGS]
    ref = rec.get("ref3000")
    if ref:
        values += [ref["alns"]] + [ref[m]["sp"] for m in C.RECORDINGS]
    return min(values)


def reference(rec):
    """Bezug einer Instanz: bewiesenes Optimum (kleine Instanzen) oder beste bekannte Lösung (große)."""
    return rec["opt"] if rec.get("opt") is not None else best_known(rec)


def runs_of(rec, setting, budget):
    """Die Lauf-Zufalls-Seeds, die für (Einstellung, Iterationen) vorliegen, aufsteigend."""
    return sorted(int(k.split("|")[2]) for k in rec["arms"] if k.startswith(f"{setting}|{budget}|"))


def _value(arm, field, mode):
    if field == "alns":
        return arm["alns"]
    if field == "hk":
        return arm["hk"]
    return arm[mode]["sp"]


def inst_gap(rec, setting, budget, field, mode=None, runs=None):
    """Lücke einer Instanz, gemittelt über die Läufe. `field`: 'alns', 'sp' (mit `mode`) oder 'hk' (Bestlösung je Route exakt umgeordnet)."""
    ref = reference(rec)
    chosen = runs if runs is not None else runs_of(rec, setting, budget)
    return float(np.mean([gap(_value(rec["arms"][f"{setting}|{budget}|{r}"], field, mode), ref) for r in chosen]))


def paired(records, setting, budget, mode="all", runs=None, upper="alns"):
    """Gewinn der Auswahl über einen Pool gegen die ALNS-Lösung desselben Laufs (oder gegen die umgeordnete, `upper='hk'`), gepaart über Instanzen.

    Rückgabe: dict(alns, sp, diff, se, better_inst, better_runs, n_inst, n_runs, pool); `better_*` zählen Fälle mit Gewinn über 1e-9 (absolut)."""
    a = np.array([inst_gap(r, setting, budget, upper, None, runs) for r in records])
    s = np.array([inst_gap(r, setting, budget, "sp", mode, runs) for r in records])
    d = a - s
    better_runs = n_runs = 0
    pools = []
    for r in records:
        for run in (runs if runs is not None else runs_of(r, setting, budget)):
            arm = r["arms"][f"{setting}|{budget}|{run}"]
            n_runs += 1
            better_runs += (_value(arm, upper, None) - arm[mode]["sp"]) > EPS
            pools.append(arm[mode]["pool"])
    return dict(alns=float(a.mean()), sp=float(s.mean()), diff=float(d.mean()), se=se(d), better_inst=int((d > EPS).sum()), worse_inst=int((d < -EPS).sum()),
                better_runs=int(better_runs), n_inst=len(records), n_runs=n_runs, pool=float(np.mean(pools)))


def same_iterations(records, setting, short=300, long=1000, runs=None, mode="all"):
    """Gleiche Iterationszahl: Auswahl nach `short` Iterationen minus ALNS allein nach `long` Iterationen, gepaart (negativ = Pool vorn)."""
    p = np.array([inst_gap(r, setting, short, "sp", mode, runs) for r in records])
    a = np.array([inst_gap(r, setting, long, "alns", None, runs) for r in records])
    d = p - a
    return dict(pool=float(p.mean()), alns=float(a.mean()), diff=float(d.mean()), se=se(d), alns_front=int((d > EPS).sum()), pool_front=int((d < -EPS).sum()), n=len(records))


def small_records(which=None):
    data = load()
    return [r for r in data["small"] if which is None or r["set"] == which]


def large_records(cell=None):
    """Große Instanzen; `cell` = (n, Kapazität) oder None für alle."""
    data = load()
    return [r for r in data["large"] if cell is None or (r["n"], r["cap"]) == tuple(cell)]


def large_settings():
    """Einstellungen, die auf allen großen Instanzen gemessen sind (in der Reihenfolge von `C.SETTING_NAMES`)."""
    recs = large_records()
    return tuple(name for name in C.SETTING_NAMES if recs and all(runs_of(r, name, 300) for r in recs))


def mixed_instances(records, setting, budget, mode="all"):
    """Instanzen, auf denen die Läufe „Auswahl besser als ALNS“ verschieden bewerten (ein Lauf ja, ein anderer nein)."""
    count = 0
    for r in records:
        flags = {(r["arms"][f"{setting}|{budget}|{run}"]["alns"] - r["arms"][f"{setting}|{budget}|{run}"][mode]["sp"]) > EPS for run in runs_of(r, setting, budget)}
        count += len(flags) > 1
    return count


def gain_share(records, setting, budget, cell, mode="all"):
    """Anteil einer Zelle (n, Kapazität) am Gesamtgewinn aller `records` (Summe der Instanzgewinne)."""
    total = sum(inst_gap(r, setting, budget, "alns") - inst_gap(r, setting, budget, "sp", mode) for r in records)
    part = sum(inst_gap(r, setting, budget, "alns") - inst_gap(r, setting, budget, "sp", mode) for r in records if (r["n"], r["cap"]) == tuple(cell))
    return part / total if total > 0 else float("nan")


def node_counts(key):
    """Auswahlen der Tabelle `key` ('small' oder 'large') mit höchstens einem Knoten: (Zahl, alle Auswahlen), über alle Läufe und Aufzeichnungen."""
    nodes = [arm[mode]["nodes"] for rec in load()[key] for arm in rec["arms"].values() for mode in C.RECORDINGS]
    return sum(1 for x in nodes if x <= 1), len(nodes)


def origin(records, setting, budget):
    """Herkunft der gewählten Routen (Pool aller Routen): Mittel der gewählten Routen und der davon nicht in der ALNS-Bestlösung, über alle Läufe."""
    routes, new = [], []
    for r in records:
        for run in runs_of(r, setting, budget):
            a = r["arms"][f"{setting}|{budget}|{run}"]["all"]
            routes.append(a["routes"])
            new.append(a["new"])
    return float(np.mean(routes)), float(np.mean(new))


def solver_reference(rec):
    """Bezug einer Instanz der Tabelle „Löser allein“: bewiesenes Optimum (n = 20), sonst das Minimum aller gemessenen Werte (ALNS, Auswahl, Start, Fluss-Modell)."""
    if rec.get("opt") is not None:
        return rec["opt"]
    values = [a["alns"] for a in rec["alns1000"]] + [a["sp"] for a in rec["alns1000"]] + [rec["start300"]]
    for kind in ("flow_ohne", "flow_mit"):
        values += [x["obj"] for x in rec[kind].values() if x["obj"] is not None]
    return min(values)


def solver_gaps(records, kind, budget):
    """Fluss-Modell allein (`kind` 'flow_ohne' oder 'flow_mit') bei Zeitgrenze `budget`: je Instanz die mittlere Lücke über die Zufalls-Seeds des Lösers,
    Instanzen ohne jede Lösung zählen getrennt. Rückgabe: (Mittel der Lücken in %, Zahl der Instanzen mit Lösung, Zahl der Läufe ohne Lösung, Zahl der Läufe)."""
    per_inst, no_solution, total = [], 0, 0
    for rec in records:
        ref = solver_reference(rec)
        values = [x["obj"] for key, x in rec[kind].items() if key.startswith(f"{budget}|")]
        total += len(values)
        no_solution += sum(v is None for v in values)
        got = [gap(v, ref) for v in values if v is not None]
        if got:
            per_inst.append(float(np.mean(got)))
    return (float(np.mean(per_inst)) if per_inst else float("nan")), len(per_inst), no_solution, total


# ------------------------------------------------------------------------------------------------------------------ Markdown für die README
def de(x, digits=3):
    return f"{x:.{digits}f}".replace(".", ",")


T0_LABEL = {0.003: "0,003", 0.01: "0,01", 0.03: "0,03", 0.1: "0,1", 0.3: "0,3", 1.0: "1"}


def _pm(diff, se_):
    return f"{de(diff)} ± {de(se_)}"


def befunde_markdown():
    """Die Tabellen des Abschnitts „Befunde“ der README, ausschließlich aus `rpa_tables.json` gebildet; `tests/test_claims.py` verlangt, dass die README diesen Block wörtlich enthält."""
    data = load()
    small, large, nodes, solver = small_records(), large_records(), data["nodes"], data["solver"]
    tuned = C.DEFAULT_SETTING
    out = []

    # --- Abstimmen
    grid = data["tune"]["grid"]
    best = data["tune"]["best"]
    out.append("**Abstimmen** (16 Instanzen, bewiesene Optima, 3 Läufe; Maß = Mittel der Lücken in % bei 300 und 1000 Iterationen; fett: bester Punkt):\n")
    out.append("| k \\ T0 | " + " | ".join(de(t, 2).rstrip("0").rstrip(",") if t != 0.03 else "0,03" for t in (0.03, 0.1, 0.3, 1.0)) + " |")
    out.append("|---|---|---|---|---|")
    for k in (20, 35, 50, 65):
        cells = []
        for t in (0.03, 0.1, 0.3, 1.0):
            v = de(grid[f"{k}|{t}"])
            cells.append(f"**{v}**" if [k, t] == list(best) else v)
        out.append(f"| {k} % | " + " | ".join(cells) + " |")
    t2 = data.get("tune2", {}).get("grid")
    if t2:
        out.append("")
        out.append("Randprobe unterhalb des Rasters (dieselben Instanzen und Läufe): " + "; ".join(f"k = {k} %, T0 = {T0_LABEL[t]}: {de(t2[f'{k}|{t}'])}" for k in (35, 50) for t in (0.003, 0.01)) + ".")
    out.append("")

    # --- B1
    out.append("**B1. Gewinn der Auswahl über alle gebauten Routen, n = 20/24/28** (48 Instanzen, bewiesene Optima, je 5 Läufe; 3000 Iterationen 3 Läufe). Lücke in % des Optimums, ALNS → mit Pool; Differenz gepaart (SE):\n")
    out.append("| Iterationen | Einstellung | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | besser in Läufen | Routen im Pool (Mittel) |")
    out.append("|---|---|---|---|---|---|---|")
    for b, settings in ((300, C.SETTING_NAMES), (1000, C.SETTING_NAMES), (3000, (tuned,))):
        for setting in settings:
            p = paired(small, setting, b, "all")
            out.append(f"| {b} | {setting} | {de(p['alns'])} → {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} | {p['better_runs']} von {p['n_runs']} | {de(p['pool'], 0)} |")
    out.append("")
    for which in ("A", "B"):
        p = paired(small_records(which), tuned, 300, "all")
        out.append(f"* Menge {which} ({p['n_inst']} Instanzen, {tuned}, 300 Iterationen): {de(p['alns'])} → {de(p['sp'])}, gepaart {_pm(p['diff'], p['se'])}.")
    for n_ in (20, 24, 28):
        recs = [r for r in small if r["n"] == n_]
        p = paired(recs, tuned, 300, "all")
        out.append(f"* n = {n_} ({p['n_inst']} Instanzen, {tuned}, 300 Iterationen): {de(p['alns'])} → {de(p['sp'])}.")
    out.append(f"* Die fünf Läufe einer Instanz bewerten „Auswahl besser als ALNS“ auf {mixed_instances(small, tuned, 300)} von {len(small)} Instanzen verschieden ({tuned}, 300 Iterationen).")
    out.append("")

    # --- B2
    out.append("**B2. Welche Routen in den Pool kommen** (48 Instanzen, " + tuned + "):\n")
    out.append("| Iterationen | Aufzeichnung | Routen im Pool (Mittel) | Auswahl (Lücke %) | Gewinn gegen ALNS (SE) | besser auf Instanzen |")
    out.append("|---|---|---|---|---|---|")
    for b in (300, 1000):
        for mode in C.RECORDINGS:
            p = paired(small, tuned, b, mode)
            out.append(f"| {b} | {C.RECORDING_LABELS[mode]} | {de(p['pool'], 0)} | {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} |")
        ph = paired(small, tuned, b, "all", upper="hk")
        out.append(f"| {b} | Kontrolle: ALNS-Bestlösung je Route exakt umgeordnet (Held-Karp), ohne Auswahl | - | {de(ph['alns'])} | {de(paired(small, tuned, b, 'all')['alns'] - ph['alns'])} | - |")
    n_routes, n_new = origin(small, tuned, 300)
    out.append("")
    out.append(f"Herkunft (300 Iterationen, alle Routen): Die Auswahl wählt im Mittel {de(n_routes, 1)} Routen, davon {de(n_new, 1)} nicht aus der ALNS-Bestlösung.")
    out.append("")

    # --- B3
    out.append("**B3. Gleiche Iterationszahl:** Auswahl nach 300 Iterationen gegen ALNS allein nach 1000 (Faktor 3,3 in Iterationen; die Rechenzeit der Auswahl ist nicht mitgezählt), gepaart über Instanzen, Lücke in %; negativ in der Differenz heißt Pool vorn:\n")
    out.append("| Instanzen | Einstellung | Auswahl nach 300 | ALNS nach 1000 | Differenz (SE) | ALNS vorn / Pool vorn (Instanzen) |")
    out.append("|---|---|---|---|---|---|")
    for label, recs, settings in ((f"n = 20 bis 28 ({len(small)})", small, C.SETTING_NAMES), (f"n = 40 und 60 ({len(large)})", large, large_settings())):
        for setting in settings:
            g = same_iterations(recs, setting)
            out.append(f"| {label} | {setting} | {de(g['pool'])} | {de(g['alns'])} | {_pm(g['diff'], g['se'])} | {g['alns_front']} / {g['pool_front']} |")
    out.append("")

    # --- B4
    if large:
        out.append("**B4. Große Instanzen, n = 40 und 60** (18 Instanzen, je 3 Läufe, Bezug beste bekannte Lösung, also eine Untergrenze der Lücke):\n")
        out.append("| Iterationen | Einstellung | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | Routen im Pool (Mittel) |")
        out.append("|---|---|---|---|---|---|")
        for b in (300, 1000):
            for setting in large_settings():
                p = paired(large, setting, b, "all")
                out.append(f"| {b} | {setting} | {de(p['alns'])} → {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} | {de(p['pool'], 0)} |")
        out.append("")
        out.append("Nach Zelle (" + tuned + ", 1000 Iterationen; Anteil = Anteil der Zelle an der Summe der Instanzgewinne):\n")
        out.append("| Zelle | Instanzen | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | Anteil am Gewinn |")
        out.append("|---|---|---|---|---|---|")
        for cell in ((60, 60), (40, 60), (60, 120), (40, 120)):
            recs = large_records(cell)
            p = paired(recs, tuned, 1000, "all")
            share = gain_share(large, tuned, 1000, cell)
            out.append(f"| n = {cell[0]}, Kapazität {cell[1]} | {len(recs)} | {de(p['alns'])} → {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} | {de(100 * share, 0)} % |")
        rest = [r for r in large if (r["n"], r["cap"]) != (60, 60)]
        for b in (300, 1000):
            p = paired(rest, tuned, b, "all")
            out.append(f"| ohne n = 60, Kapazität 60 ({b} Iterationen) | {len(rest)} | {de(p['alns'])} → {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} | - |")
        for b in (300, 1000):
            p = paired(large, tuned, b, "best")
            out.append(f"| nur Routen der Bestlösungsfolge ({b} Iterationen) | {len(large)} | {de(p['alns'])} → {de(p['sp'])} | {_pm(p['diff'], p['se'])} | {p['better_inst']} von {p['n_inst']} | - |")
        rec60 = large_records((60, 60))
        g_alns = float(np.mean([gap(r["ref3000"]["alns"], best_known(r)) for r in rec60]))
        g_sp = float(np.mean([gap(r["ref3000"]["all"]["sp"], best_known(r)) for r in rec60]))
        out.append("")
        out.append(f"Referenzlauf mit 3000 Iterationen in der Zelle n = 60, Kapazität 60 (ein Lauf je Instanz): ALNS {de(g_alns)} → mit Pool {de(g_sp)} (Lücke zur besten bekannten Lösung).")
        out.append("")

    # --- B5
    if nodes:
        out.append(f"**B5. Auswahl bei kleiner Knotengrenze** ({len(nodes)} Pools mit n = 40 und 60, {tuned}, 1000 Iterationen, erster Lauf; je Zeile 3 Zufalls-Seeds des Lösers, also {3 * len(nodes)} Auswahlen je Spalte). Ergebnis je Spalte: mit Lösung / besser als die ALNS-Lösung / bewiesen optimal:\n")
        out.append("| Knotengrenze | kalt | mit Warmstart | Knoten im Mittel (kalt) |")
        out.append("|---|---|---|---|")
        for limit in (0, 1, 10, 100, 1000, C.NODE_LIMIT):
            cells = []
            nodes_cold = []
            for tag in ("kalt", "warm"):
                sol = bet = opt = 0
                for r in nodes:
                    for x in r["arms"][f"{limit}|{tag}"]["runs"]:
                        sol += x["obj"] is not None
                        bet += x["obj"] is not None and x["obj"] < r["alns"] - EPS
                        opt += bool(x["optimal"])
                        if tag == "kalt":
                            nodes_cold.append(x["nodes"])
                cells.append(f"{sol} / {bet} / {opt} von {3 * len(nodes)}")
            out.append(f"| {limit} | {cells[0]} | {cells[1]} | {de(float(np.mean(nodes_cold)), 1)} |")
        reps = sum(a["repeat_equal"] for r in nodes for a in r["arms"].values())
        tot = sum(len(r["arms"]) for r in nodes)
        sizes = [r["pool"] for r in nodes]
        out.append("")
        out.append(f"Pools mit {min(sizes)} bis {max(sizes)} Routen. Wiederholbarkeit: derselbe Aufruf (Knotengrenze, gleicher Zufalls-Seed, `threads = 1`) gab in {reps} von {tot} Wiederholungspaaren Wert, Knoten, Iterationen und Status gleich.")
        out.append("")

    # --- B6
    if solver:
        n20 = [r for r in solver if r["n"] == 20]
        n20_open = sum(r.get("opt") is None for r in n20)
        opt_text = "bewiesenes Optimum bei n = 20" + (f" (bei {n20_open} von {len(n20)} Instanzen nicht in allen Aufzählungsläufen bewiesen: dort beste bekannte Lösung)" if n20_open else "") + ", sonst beste bekannte Lösung"
        out.append(f"**B6. Der Löser allein** (12 Instanzen, je 4 mit n = 20, 30, 40; je 3 Zufalls-Seeds des Lösers; Fluss-Modell; Lücke in % zum Bezug = {opt_text}; Mittel je Instanz, dann über Instanzen). Start = ALNS-Lösung nach 300 Iterationen, deren Zeit nicht abgezogen ist:\n")
        out.append("| n | Zeitgrenze | ohne Start | ohne Lösung | mit Start | ALNS 1000 Iterationen | ALNS 1000 + Auswahl |")
        out.append("|---|---|---|---|---|---|---|")
        for n_ in (20, 30, 40):
            recs = [r for r in solver if r["n"] == n_]
            alns_g = float(np.mean([np.mean([gap(a["alns"], solver_reference(r)) for a in r["alns1000"]]) for r in recs]))
            sp_g = float(np.mean([np.mean([gap(a["sp"], solver_reference(r)) for a in r["alns1000"]]) for r in recs]))
            for b in (5.0, 10.0):
                g0, _, none0, tot0 = solver_gaps(recs, "flow_ohne", b)
                g1, _, none1, tot1 = solver_gaps(recs, "flow_mit", b)
                out.append(f"| {n_} | {b:.0f} s | {de(g0, 2)} | {none0} von {tot0} | {de(g1, 2)} ({none1} von {tot1} ohne Lösung) | {de(alns_g, 2)} | {de(sp_g, 2)} |")
        better = tot = 0
        for r in solver:
            for x in r["flow_mit"].values():
                tot += 1
                better += x["obj"] is not None and x["obj"] < x["start"] - EPS
        out.append("")
        out.append(f"Mit Start war das Fluss-Modell in {better} von {tot} Läufen besser als sein Start (nie schlechter folgt aus der Konstruktion).")
        e20 = [r for r in solver if r["n"] == 20]
        if e20 and all(r["enum_ohne"] for r in e20):
            sec_o = sorted(x["sec"] for r in e20 for x in r["enum_ohne"])
            sec_m = sorted(x["sec"] for r in e20 for x in r["enum_mit"])
            cols = sorted(r["enum_ohne"][0]["columns"] for r in e20)
            ok_o = sum(bool(x["optimal"]) for r in e20 for x in r["enum_ohne"])
            ok_m = sum(bool(x["optimal"]) for r in e20 for x in r["enum_mit"])
            out.append(f"Aufzählung bei n = 20 ({cols[0]} bis {cols[-1]} Spalten): bewiesenes Optimum in {ok_o} von {len(sec_o)} Läufen ohne Start und in {ok_m} von {len(sec_m)} mit Start; Zeit ohne Start {de(sec_o[0], 1)} bis {de(sec_o[-1], 1)} s, mit Start {de(sec_m[0], 1)} bis {de(sec_m[-1], 1)} s (Größenordnung, Rechner unter Last).")
        out.append("")
    return "\n".join(out).rstrip() + "\n"
