"""Live-Rechnungen der App (ein Lauf, mehrere Läufe, Löser allein) und die Verdikte als reine Funktionen `verdict_*(...) -> (Art, Text)`.

Die App ruft `getattr(st, Art)(Text)`; `tests/test_verdicts.py` prüft jede Schwelle und jede Zahl im Text an handgesetzten Werten.
Zahlen im Text haben das Dezimalkomma (`de`). Befundzahlen aus den eingefrorenen Tabellen werden den Verdikten übergeben, nicht hier eingetragen."""

from dataclasses import dataclass

import numpy as np

import rpa_alns as A
import rpa_constants as C
import rpa_construction as CN
import rpa_exact as X
import rpa_flow as F
import rpa_scenario as SC
import rpa_solver as S
import rpa_tour as T
from rpa_pool import route_mask


# ------------------------------------------------------------------------------------------------------------------ Formate
def de(x, digits=3):
    """Zahl mit Dezimalkomma."""
    return f"{x:.{digits}f}".replace(".", ",")


def de1(x):
    return de(x, 1)


def gap_percent(value, reference):
    """Lücke in Prozent des Bezugs."""
    return (value - reference) / reference * 100.0


# ------------------------------------------------------------------------------------------------------------------ Live: Instanz und Lauf
@dataclass(frozen=True)
class InstanceSpec:
    n: int = C.DEFAULT_N
    capacity: int = C.DEFAULT_CAPACITY
    ballung: int = 0
    seed: int = C.DEFAULT_SEED


def build_instance(spec):
    """(Instanz, Entfernungsmatrix, Savings-Startlösung)."""
    inst, D = SC.make_instance(spec.n, spec.seed, spec.capacity, spec.ballung)
    start = CN.savings_construction(spec.n, D, inst.demands, inst.capacity)
    return inst, D, start


def run_once(spec, setting, iterations, run_seed):
    """Ein ALNS-Lauf und die Auswahl über alle drei Pools (kalt). Rückgabe: dict mit `alns` (Wert), `best_routes`, `start_cost`, `best_history`,
    `modes` = {Aufzeichnung: dict(sp, pool, nodes, optimal, status, chosen_masks, new)}, `pools` (die Pool-Objekte, für die Anzeige)."""
    inst, D, start = build_instance(spec)
    kw = C.SETTINGS[setting]
    r = A.alns_pool(D, start, inst.demands, inst.capacity, iterations, run_seed, **kw)
    best_masks = {route_mask(x) for x in r["best_routes"]}
    modes = {}
    for mode in C.RECORDINGS:
        s = S.select_pool(r["pools"][mode], spec.n)
        chosen = s["chosen_masks"]
        modes[mode] = dict(sp=s["obj"], pool=len(r["pools"][mode]), nodes=s["nodes"], optimal=s["optimal"], status=s["status"], chosen_masks=chosen,
                           new=None if chosen is None else sum(1 for m in chosen if m not in best_masks))
    return dict(alns=r["best_cost"], best_routes=r["best_routes"], start_cost=T.solution_cost(start, D), best_history=r["best_history"], modes=modes,
                pools=r["pools"], accepted=r["n_accepted"])


def proven_optimum(spec, upper_bound):
    """Bewiesenes Optimum durch Aufzählung aller Routen (nur für kleine n sinnvoll); None, wenn nicht bewiesen."""
    inst, D, _ = build_instance(spec)
    out = X.optimum_by_enumeration(D, inst.demands, inst.capacity, upper_bound)
    return out["optimum"] if out["proven"] else None


def reference_for(spec, runs):
    """Bezug der Lücken auf der Live-Instanz: das bewiesene Optimum bei n <= `C.SOLVER_N_MAX`, sonst die beste bekannte Lösung (Minimum aller Werte der Läufe).
    Rückgabe: (Wert, bewiesen als Optimum)."""
    values = [r["alns"] for r in runs] + [m["sp"] for r in runs for m in r["modes"].values() if m["sp"] is not None]
    best = min(values)
    if spec.n <= C.SOLVER_N_MAX:
        opt = proven_optimum(spec, best)
        if opt is not None:
            return opt, True
    return best, False


def summarize_runs(runs, reference_value):
    """Mittlere Lücken über die Läufe: ALNS und Auswahl je Aufzeichnung, Zählung „Auswahl besser“."""
    out = {"alns": float(np.mean([gap_percent(r["alns"], reference_value) for r in runs]))}
    for mode in C.RECORDINGS:
        out[mode] = float(np.mean([gap_percent(r["modes"][mode]["sp"], reference_value) for r in runs]))
        out[f"{mode}_better"] = int(sum(1 for r in runs if r["alns"] - r["modes"][mode]["sp"] > 1e-9))
        out[f"{mode}_pool"] = float(np.mean([r["modes"][mode]["pool"] for r in runs]))
    return out


# ------------------------------------------------------------------------------------------------------------------ Live: Herkunft (Experiment 3)
def origin_of_chosen(run, pools):
    """Herkunft der gewählten Routen (Pool aller Routen): in der ALNS-Bestlösung, nur in angenommenen Lösungen, nur in verworfenen.
    Rückgabe: dict(best, accepted_only, rejected_only, total)."""
    best_masks = {route_mask(x) for x in run["best_routes"]}
    chosen = run["modes"]["all"]["chosen_masks"] or []
    counts = dict(best=0, accepted_only=0, rejected_only=0)
    for m in chosen:
        if m in best_masks:
            counts["best"] += 1
        elif m in pools["accepted"]:
            counts["accepted_only"] += 1
        else:
            counts["rejected_only"] += 1
    counts["total"] = len(chosen)
    return counts


def reorder_gain(spec, run):
    """Wert der ALNS-Bestlösung mit je Route exakt (Held-Karp) umgeordneter Reihenfolge; None, wenn eine Route länger als `C.HK_LIVE_MAX` Kunden hat."""
    _, D, _ = build_instance(spec)
    if max(len(r) for r in run["best_routes"]) > C.HK_LIVE_MAX:
        return None
    return X.reorder_exact(run["best_routes"], D)


# ------------------------------------------------------------------------------------------------------------------ Live: Arbeitsgrenze (Experiment 6)
def limited_selection(run, spec, node_limit, warm):
    """Auswahl über den Pool aller Routen mit Knotengrenze, kalt oder mit der ALNS-Bestlösung als Start."""
    return S.select_pool(run["pools"]["all"], spec.n, run["best_routes"] if warm else None, 0, node_limit)


# ------------------------------------------------------------------------------------------------------------------ Live: Löser allein (Experiment 5)
def solver_alone(spec, budget, model, with_start, run_seed=C.LIVE_RUN_SEED_BASE):
    """Löser allein auf der Instanz: Modell „Fluss“ (kompakt, MTZ) oder „Aufzählung“ (alle Routen), mit oder ohne ALNS-Lösung (300 Iterationen) als Start.
    Rückgabe: dict(model, with_start, obj, optimal, seconds, nodes, status, start_cost, columns)."""
    inst, D, start = build_instance(spec)
    start_routes = None
    if with_start:
        r = A.alns_pool(D, start, inst.demands, inst.capacity, 300, run_seed, **C.SETTINGS[C.DEFAULT_SETTING])
        start_routes = r["best_routes"]
    if model == "Fluss":
        out = F.solve_flow(D, inst.demands, inst.capacity, budget, 0, start_routes)
        out["columns"] = None
    else:
        out = F.solve_enumeration(D, inst.demands, inst.capacity, max(budget, 5.0), 0, start_routes)
    out.update(model=model, with_start=with_start)
    return out


# ------------------------------------------------------------------------------------------------------------------ Verdikte
def verdict_pool(gap_alns, gap_sp, pool, n_new, record, proven_opt, best_gain=None, all_gain=None, grid_label=""):
    """Experiment 1: Gewinn der Auswahl über dem Pool gegen die ALNS-Lösung desselben Laufs. Lücken in % des Bezugs (bewiesenes Optimum, wenn `proven_opt`).

    Ein Gewinn bis einschließlich `C.GAP_THRESHOLD` Prozentpunkte heißt „kein Gewinn“. `best_gain` und `all_gain` (Mittel der eingefrorenen Tabelle, Prozentpunkte)
    ergänzen bei der Aufzeichnung `best` den Satz über den kleinen Anteil der Bestlösungsfolge."""
    gain = round(gap_alns - gap_sp, 6)
    zus = ""
    if record == "best":
        zus = " Der Pool enthält nur Routen der Bestlösungsfolge."
        if best_gain is not None and all_gain is not None:
            zus += f" In den eingefrorenen Messungen ({grid_label}) brachte das im Mittel {de(best_gain)} Prozentpunkte gegen {de(all_gain)} mit allen Routen."
    bezug = "" if proven_opt else " Bezug der Lücken ist die beste bekannte Lösung dieser Rechnung, kein Optimum."
    if gain <= C.GAP_THRESHOLD:
        return "info", f"Kein Gewinn: Die Auswahl aus {pool} Routen liegt bei {de(gap_sp)} %, die ALNS bei {de(gap_alns)} %.{zus}{bezug}"
    s = f"Gewinn {de(gain)} Prozentpunkte (ALNS {de(gap_alns)} %, Auswahl {de(gap_sp)} %); {n_new} der gewählten Routen stehen nicht in der ALNS-Bestlösung.{zus}"
    if proven_opt and gap_sp <= 1e-9:
        s += " Die Auswahl trifft hier das bewiesene Optimum; das gilt nur für diese Instanz."
    elif proven_opt:
        s += " Das Optimum erreicht die Auswahl hier nicht."
    return "success", s + bezug


def verdict_wann_hilft(rows):
    """Experiment 2: Gewinn je Iterationsstufe. `rows`: Liste von dict(iterations, gap_alns, gap_sp, better, n, label), aufsteigend nach Iterationen. Eine Zeile je Stufe; die Schwelle ist dieselbe wie in `verdict_pool`.

    Jeder Satz muss für jede Reglerstellung wahr sein: „Kein Gewinn“ heißt nur, dass der Gewinn im Mittel höchstens die Schwelle ist, nicht, dass die ALNS fertig ist.
    Gesagt wird, ab welcher Stufe bis zur höchsten gerechneten kein Gewinn mehr steht (darüber ist nichts gerechnet), und, wenn eine Stufe ohne Gewinn vor einer mit Gewinn liegt, dass der Gewinn nicht gleichmäßig schwindet."""
    schwelle = de(C.GAP_THRESHOLD, 2)
    parts, ohne = [], []
    for r in rows:
        gain = round(r["gap_alns"] - r["gap_sp"], 6)
        ohne.append(gain <= C.GAP_THRESHOLD)
        if ohne[-1]:
            parts.append(f"{r['iterations']} Iterationen: kein Gewinn (ALNS {de(r['gap_alns'])} %, Auswahl {de(r['gap_sp'])} %)")
        else:
            parts.append(f"{r['iterations']} Iterationen: Gewinn {de(gain)} Prozentpunkte, besser auf {r['better']} von {r['n']} {r['label']}")
    text = "; ".join(parts) + "."
    anfang = len(rows)                                   # Anfang der Stufen ohne Gewinn am oberen Ende
    while anfang > 0 and ohne[anfang - 1]:
        anfang -= 1
    luecke = next(((rows[i]["iterations"], rows[j]["iterations"]) for i in range(len(rows)) if ohne[i] for j in range(i + 1, len(rows)) if not ohne[j]), None)
    if luecke:
        text += f" Der Gewinn schwindet nicht gleichmäßig: Bei {luecke[0]} Iterationen steht keiner, bei {luecke[1]} wieder einer."
    if rows and anfang == 0:
        text += f" Auf allen gerechneten Stufen bringt der Pool im Mittel höchstens {schwelle} Prozentpunkte."
    elif anfang < len(rows):
        text += (f" Ab {rows[anfang]['iterations']} Iterationen bringt der Pool bis zur höchsten gerechneten Stufe ({rows[-1]['iterations']}) im Mittel höchstens {schwelle} Prozentpunkte; "
                 "darüber ist nichts gerechnet.")
    return ("info" if anfang < len(rows) else "success"), text


def verdict_gleiche_iterationen(diff, se_, n_alns_vorn, n_pool_vorn, n):
    """Experiment 4: diff = Lücke(Auswahl nach b/3 Iterationen) minus Lücke(ALNS allein nach b Iterationen), gepaart über Instanzen; se_ = Standardfehler der Differenz.
    „Nicht unterscheidbar“ heißt: Betrag der Differenz unter zwei Standardfehlern (kein Nachweis der Gleichheit). Verglichen werden Iterationen (300 mit Auswahl gegen 1000 allein), nicht Rechenzeiten; die Zeit der Auswahl ist nicht mitgezählt."""
    z = f"(gepaart {de(diff)} ± {de(se_)} Prozentpunkte; ALNS allein vorn auf {n_alns_vorn}, Pool vorn auf {n_pool_vorn} von {n} Instanzen)"
    if abs(diff) < 2 * se_:
        return "info", f"Nicht entschieden: Pool mit einem Drittel der Iterationen und ALNS allein sind nicht unterscheidbar {z}."
    if diff > 0:
        return "warning", f"ALNS allein ist vorn {z}."
    return "success", f"Der Pool mit einem Drittel der Iterationen ist vorn {z}."


def verdict_loeser_allein(enum_status, enum_sec, cols, flow_gap_pct, budget):
    """Experiment 5. enum_status: 'bewiesen', 'nicht bewiesen' (Aufzählung in der Zeitgrenze) oder 'zu groß' (Aufzählung nicht möglich)."""
    if enum_status == "bewiesen":
        head = f"Das Modell mit allen Routen bewies das Optimum in {de1(enum_sec)} s ({cols} Spalten)"
        if flow_gap_pct is None:
            return "info", head + "."
        return "info", head + f"; das Fluss-Modell lag nach {budget:.0f} s bei {de(flow_gap_pct)} % über diesem Optimum."
    if enum_status == "nicht bewiesen":
        return "warning", (f"Das Modell mit allen Routen ({cols} Spalten) bewies das Optimum in {budget:.0f} s nicht; ein Bezug für die Lücke des Fluss-Modells fehlt, "
                           "es wird nur der Wert gezeigt.")
    return "warning", "Aufzählung nicht möglich (zu viele Routen); die Auswahl über den Pool bleibt hier die einzige Lösung dieser Familie."


def verdict_woher(n_new, n_chosen, reorder_gain_pp):
    """Experiment 3: wie viele gewählte Routen nicht in der ALNS-Bestlösung stehen und was das bloße Umordnen der Routen brächte (Prozentpunkte; None = nicht berechnet)."""
    if n_chosen == 0:
        return "warning", "Keine Auswahl vorhanden."
    if n_new == 0:
        return "info", "Die Auswahl ist die ALNS-Lösung: Alle gewählten Routen stehen in der Bestlösung."
    s = f"{n_new} von {n_chosen} gewählten Routen stehen nicht in der ALNS-Bestlösung."
    if reorder_gain_pp is not None:
        s += f" Das bloße Umordnen der Routen brächte {de(reorder_gain_pp)} Prozentpunkte."
    else:
        s += " Das Umordnen wird nur für Routen bis " + str(C.HK_LIVE_MAX) + " Kunden berechnet."
    return "success", s


def verdict_arbeitsgrenze(node_limit, warm, obj, optimal, alns_value):
    """Experiment 6: Auswahl bei Knotengrenze `node_limit`, kalt (`warm` False) oder mit der ALNS-Lösung als Start. `obj` None heißt: keine Lösung gefunden."""
    if obj is None:
        return "warning", f"Ohne Warmstart lieferte der Löser bei Knotengrenze {node_limit} keine Lösung, obwohl die Aufteilung der ALNS-Lösung im Pool steht."
    head = "Mit Warmstart" if warm else "Ohne Warmstart"
    tail = "bewiesen optimal über diesem Pool" if optimal else "nicht bewiesen optimal"
    if obj < alns_value - 1e-9:
        rel = f"besser als die ALNS-Lösung ({de(alns_value, 2)} km)"
    elif warm:
        rel = f"gleich dem Start ({de(alns_value, 2)} km): keine bessere Aufteilung gefunden"
    else:
        rel = f"nicht besser als die ALNS-Lösung ({de(alns_value, 2)} km)"
    return ("success" if obj < alns_value - 1e-9 else "info"), f"{head} liefert der Löser bei Knotengrenze {node_limit} den Wert {de(obj, 2)} km, {rel}; {tail}."


def verdict_bestfolge(gain_best, se_best, gain_all, better_inst, n_inst, pool_best, pool_all):
    """Experiment 3 (eingefroren): Gewinn, wenn der Pool nur die Routen der Bestlösungsfolge enthält, gegen den Gewinn mit allen gebauten Routen (gepaart über Instanzen, Prozentpunkte).
    Drei Zweige: höchstens die Schwelle `C.GAP_THRESHOLD` (praktisch kein Gewinn), unter zwei Standardfehlern (von null nicht zu unterscheiden) oder beides."""
    z = f"(Pool {de(pool_best, 0)} statt {de(pool_all, 0)} Routen; besser auf {better_inst} von {n_inst} Instanzen)"
    unter_schwelle = gain_best <= C.GAP_THRESHOLD
    unter_se = gain_best < 2 * se_best
    if unter_schwelle or unter_se:
        if unter_schwelle and unter_se:
            urteil = f"das ist unter der Schwelle von {de(C.GAP_THRESHOLD, 2)} Prozentpunkten und von null nicht zu unterscheiden"
        elif unter_schwelle:
            urteil = f"das ist unter der Schwelle von {de(C.GAP_THRESHOLD, 2)} Prozentpunkten: praktisch kein Gewinn"
        else:
            urteil = "das ist von null nicht zu unterscheiden"
        return "info", f"Nur die Routen der Bestlösungsfolge bringen {de(gain_best)} ± {de(se_best)} Prozentpunkte, {urteil} {z}; mit allen gebauten Routen sind es {de(gain_all)}."
    anteil = gain_best / gain_all * 100 if gain_all > 0 else float("nan")
    return "info", (f"Nur die Routen der Bestlösungsfolge bringen {de(gain_best)} ± {de(se_best)} Prozentpunkte {z}, das sind {de(anteil, 0)} % des Gewinns "
                    f"mit allen gebauten Routen ({de(gain_all)}).")
