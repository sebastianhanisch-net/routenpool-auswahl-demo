"""Routenpool und Auswahl - interaktive Konzept-Demo der Reihe „Matheuristiken“
Sebastian Hanisch - Operations Research und Machine Learning

Eine ALNS sucht Touren für ein CVRP (erfundene Daten); alle Touren, die sie dabei baut, kommen in einen Pool, und ein MIP (highspy) wählt aus dem Pool exakt aus.
Die Auswahl ist nur über dem Pool optimal. Eingefrorene Messtabellen: rpa_tables.json (Erzeuger tools/rpa_make_tables.py).

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import rpa_constants as C
import rpa_evaluation as ev
import rpa_tables as TB
from rpa_layout import dunkles_design, kopf_css
from rpa_pool import route_mask
from rpa_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from rpa_visualization import build_bars, build_history, build_routes_map

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Routenpool und Auswahl – Sebastian Hanisch", layout="wide")

LABEL_RUNS = "Läufe"


# ------------------------------------------------------------------------------------------------------------------ Rechnungen (zwischengespeichert)
@st.cache_data(show_spinner=False)
def _runs(spec, setting, iterations, base_seed):
    return [ev.run_once(spec, setting, iterations, base_seed + i) for i in range(C.LIVE_RUNS)]


@st.cache_data(show_spinner=False)
def _reference(spec, setting, iterations, base_seed):
    return ev.reference_for(spec, _runs(spec, setting, iterations, base_seed))


@st.cache_data(show_spinner=False)
def _reorder(spec, setting, iterations, base_seed):
    return ev.reorder_gain(spec, _runs(spec, setting, iterations, base_seed)[0])


@st.cache_data(show_spinner=False)
def _wann_hilft(spec, setting, base_seed):
    """Experiment 2 live: dieselbe Instanz bei 100, 300 und 1000 Iterationen (je drei Läufe)."""
    rows = []
    for its in C.ITERATION_CHOICES:
        runs = _runs(spec, setting, its, base_seed)
        ref, proven = _reference(spec, setting, its, base_seed)
        s = ev.summarize_runs(runs, ref)
        rows.append(dict(iterations=its, gap_alns=s["alns"], gap_sp=s["all"], better=s["all_better"], n=len(runs), label="Läufen", proven=proven))
    return rows


@st.cache_data(show_spinner=False)
def _gleiches_budget(spec, base_seed):
    """Experiment 4 live: Auswahl nach 300 Iterationen gegen ALNS allein nach 1000, für Standard und abgestimmt 2 (je drei Läufe)."""
    out = {}
    for setting in ("Standard", C.DEFAULT_SETTING):
        short, long_ = _runs(spec, setting, 300, base_seed), _runs(spec, setting, 1000, base_seed)
        values = [r["alns"] for r in short + long_] + [r["modes"]["all"]["sp"] for r in short + long_]
        ref = min(values)
        out[setting] = dict(
            pool300=sum(ev.gap_percent(r["modes"]["all"]["sp"], ref) for r in short) / len(short),
            alns1000=sum(ev.gap_percent(r["alns"], ref) for r in long_) / len(long_),
            alns300=sum(ev.gap_percent(r["alns"], ref) for r in short) / len(short),
            pool_front=sum(1 for a, b in zip(short, long_) if a["modes"]["all"]["sp"] < b["alns"] - 1e-9),
            alns_front=sum(1 for a, b in zip(short, long_) if a["modes"]["all"]["sp"] > b["alns"] + 1e-9),
        )
    return out


@st.cache_data(show_spinner=False)
def _solver(spec, budget, model, with_start):
    return ev.solver_alone(spec, budget, model, with_start)


@st.cache_data(show_spinner=False)
def _limited(spec, setting, iterations, base_seed, node_limit, warm):
    run = _runs(spec, setting, iterations, base_seed)[0]
    s = ev.limited_selection(run, spec, node_limit, warm)
    return dict(obj=s["obj"], optimal=s["optimal"], nodes=s["nodes"], status=s["status"], alns=run["alns"])


def de(x, digits=3):
    return ev.de(x, digits)


def pct(x, digits=3):
    return f"{de(x, digits)} %"


def run_on_click(name, signature, label, compute, help_text=""):
    """Teure Rechnung erst auf Klick; das Ergebnis bleibt gegen die aktuelle Einstellung (`signature`) in `st.session_state`."""
    if st.button(label, key=f"btn_{name}", help=help_text):
        with st.spinner("Rechnet …"):
            st.session_state[f"res_{name}"] = (signature, compute())
    res = st.session_state.get(f"res_{name}")
    return res[1] if res and res[0] == signature else None


# ------------------------------------------------------------------------------------------------------------------ Kopf und Einleitung
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Routenpool und Auswahl")

TABLES = TB.load()

st.markdown(
    """
Eine **ALNS** (Adaptive Large Neighborhood Search: wiederholt Kunden aus den Touren entfernen und neu einfügen) sucht Touren für ein Tourenproblem mit Fahrzeugkapazität (CVRP; **erfundene Daten**).
Alle Touren, die sie dabei **baut**, wirft diese Demo in einen **Pool** und wählt daraus **exakt** aus (Set-Partitioning mit `highspy`): jeder Kunde in genau einer gewählten Tour, kürzeste Gesamtstrecke.
Die Auswahl ist nicht schlechter als die beste ALNS-Lösung desselben Laufs, sofern der Löser bis zum Optimum über dem Pool läuft oder mit der ALNS-Lösung startet, beweist aber nichts: **optimal nur über dem Pool**. Wie viel sie bringt, hängt an der ALNS, am Pool und am Vergleich; die Gegenseite steht jeweils daneben.

Anwendungsbeispiel: Eine Tour-Disposition sammelt die Touren, die ein Suchverfahren ohnehin probiert hat, und lässt prüfen, ob sich daraus eine kürzere Aufteilung der Kunden zusammensetzen lässt. Das ist Lernmaterial mit erfundenen Daten, keine Beratung.

Weiter unten: **🎯 Ein Lauf**, die **❓ Kernfrage**, sechs Experimente, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Pool + Auswahl", expanded=True):
    st.markdown(
        """
1. **ALNS-Lauf.** Ausgehend von einer Savings-Lösung (Clarke-Wright: Touren zusammenlegen, wo es am meisten Strecke spart) wird in jeder **Iteration** ein Teil der Kunden entfernt (Zerstören) und wieder eingefügt (Reparieren); eine neue Lösung wird nach der Metropolis-Regel angenommen (Simulated Annealing).
   Das Zerstören kostet nur die Entfernungen, das Reparieren fügt gierig oder nach Regret-2 ein; die Gewichte der Operatoren passen sich an.
2. **Pool.** Jede Tour ist eine **Kundenmenge** mit der **kürzesten bekannten Reihenfolge**. Der Regler **Aufzeichnung** bestimmt, welche Touren in den Pool kommen: nur die Touren neuer Bestlösungen, die aller angenommenen oder die aller gebauten Lösungen (jeder Pool enthält den davor).
3. **Auswahl (Set-Partitioning).** Ein MIP wählt aus dem Pool Touren so, dass jeder Kunde genau einmal vorkommt und die Strecke minimal ist. Gelöst wird mit `highspy` (HiGHS), ohne Lücke (`mip_rel_gap = 0`); die Arbeitsgrenze ist eine **Knotengrenze** (Zahl der Branch-and-Bound-Knoten), keine Zeit.
4. **Warum nicht schlechter, aber ohne Beweis.** Die beste ALNS-Lösung besteht aus Pool-Touren, also ist sie eine mögliche Auswahl: Der Wert liegt höchstens beim ALNS-Wert, sofern der Löser bis zum Optimum über dem Pool läuft oder mit der ALNS-Lösung startet (Konstruktion, kein Befund). Das **Optimum** der Aufgabe erreicht die Auswahl nur, wenn alle Touren einer optimalen Aufteilung im Pool stehen; das ist durch nichts garantiert.
5. **Gegenseite „Löser allein“.** Dasselbe Problem als kompaktes Fluss-Modell (MTZ) oder mit allen aufgezählten Touren, ohne ALNS; mit **Warmstart** (der Löser bekommt eine ALNS-Lösung als Startpunkt, `setSolution`) und ohne, als zwei getrennte Zeilen.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

# ------------------------------------------------------------------------------------------------------------------ Seitenleiste
with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("🗺️ Instanz")
    n = st.slider("Kunden n", *bounds("n_slider"), key="n_slider", step=C.N_STEP,
                  help=f"Live gerechnet wird bis n = {C.LIVE_N_MAX}; darüber zeigt die Demo nur die eingefrorenen Messungen (die Läufe für n = 40 und 60 dauern für die Standardansicht zu lange).")
    capacity = st.slider("Kapazität Q", *bounds("capacity_slider"), key="capacity_slider", step=C.CAPACITY_STEP, help="Bedarf je Kunde 1 bis 9, im Mittel 5; Q = 60 heißt also rund 12 Kunden je Tour.")
    ballung = st.select_slider("Anteil gebündelter Kunden in %", options=list(C.BALLUNG_CHOICES), key="ballung_select", help="0: Kunden gleichverteilt, 50: die Hälfte in fünf Gruppen.")
    seed = st.number_input("Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Instanz generieren", width="stretch", on_click=randomize_seed)
    st.header("🔁 ALNS und Pool")
    setting_name = st.selectbox("ALNS-Einstellung", list(C.SETTING_NAMES), key="setting_select",
                                help="Zerstörungsanteil k und Starttemperatur T0: " + "; ".join(f"{k}: {v['k_percent']} %, {v['t0_factor']}".replace(".", ",") for k, v in C.SETTINGS.items()))
    iterations = st.select_slider("Iterationen", options=list(C.ITERATION_CHOICES), key="iterations_select", help="Zerstören + Reparieren je Iteration; die Abkühlung ist auf diese Zahl kalibriert.")
    run_seed = st.number_input("Zufalls-Seed des ersten Laufs", *bounds("run_seed_input"), key="run_seed_input", step=1, help="Es laufen drei Läufe mit den Zufalls-Seeds s, s + 1, s + 2.")
    recording = st.radio("Aufzeichnung", list(C.RECORDINGS), key="recording_radio", format_func=lambda m: C.RECORDING_LABELS[m],
                         help="Welche Touren in den Pool kommen; bei gleichem Lauf ist jeder Pool in dem nach ihm genannten enthalten.")
    st.header("⚖️ Arbeitsgrenze der Auswahl")
    nodes = st.select_slider("Knotengrenze", options=list(C.NODE_CHOICES), key="nodes_select", help="Höchste Zahl von Branch-and-Bound-Knoten; mit fester Grenze ist der Lauf wiederholbar, mit Zeitgrenze nicht.")
    warm = st.toggle("Warmstart mit der ALNS-Lösung", key="warm_toggle")
    st.header("🧮 Löser allein")
    solver_n = st.slider("Kunden n (Löser allein)", *bounds("solver_n_slider"), key="solver_n_slider", help="Die Aufzählung aller Touren ist bis n = 16 live möglich, bei großer Kapazität (viele Spalten) aber nicht immer innerhalb der Zeitgrenze bewiesen.")
    solver_model = st.radio("Modell", ["Fluss", "Aufzählung"], key="solver_model_radio", help="Fluss: kompaktes Modell (MTZ). Aufzählung: Auswahl über alle kapazitätsmöglichen Touren.")
    solver_start = st.toggle("Start aus der ALNS-Lösung (300 Iterationen)", key="solver_start_toggle")
    solver_budget = st.select_slider("Zeitgrenze in s (Fluss-Modell)", options=list(C.SOLVER_BUDGET_CHOICES), key="solver_budget_select")

sync_query_params({key: st.session_state[key] for key in SETTING_SPECS})

spec = ev.InstanceSpec(int(n), int(capacity), int(ballung), int(seed))
live = spec.n <= C.LIVE_N_MAX
base = int(run_seed)
no_tables = TABLES is None
if no_tables:
    st.warning("Die eingefrorenen Messtabellen (`rpa_tables.json`) fehlen; die Live-Teile laufen, die Tabellen nicht.")


def small_records():
    return TB.small_records()


# ------------------------------------------------------------------------------------------------------------------ Ein Lauf
st.markdown("## 🎯 Ein Lauf")
if not live:
    st.info(f"Bei n = {spec.n} wird nicht live gerechnet (die Läufe dauern für die Standardansicht zu lange); unten stehen die eingefrorenen Messungen dieser Größe. Live gehen n ≤ {C.LIVE_N_MAX}.")
    cell = [r for r in (TABLES["large"] if TABLES else []) if (r["n"], r["cap"]) == (spec.n, spec.capacity)]
    if cell:
        rows = []
        for setting in TB.large_settings():
            for b in (300, 1000):
                p = TB.paired(cell, setting, b, "all")
                rows.append({"Einstellung": setting, "Iterationen": b, "ALNS (Lücke %)": de(p["alns"]), "Auswahl (Lücke %)": de(p["sp"]),
                             "Gewinn (Pp ± SE)": f"{de(p['diff'])} ± {de(p['se'])}", "besser auf": f"{p['better_inst']} von {p['n_inst']} Instanzen"})
        st.markdown(f"**Eingefroren: Zelle n = {spec.n}, Kapazität {spec.capacity}** ({len(cell)} Instanzen, 3 Läufe, Bezug beste bekannte Lösung, Pool aller gebauten Routen)")
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("Für diese Kombination aus n und Kapazität gibt es keine eingefrorene Zelle (gemessen: n = 40 und 60, Kapazität 60 und 120).")
    runs = None
else:
    with st.spinner(f"ALNS-Läufe und Auswahlen rechnen (drei Läufe à {iterations} Iterationen; lokal wenige Sekunden, in der Cloud länger) …"):
        runs = _runs(spec, setting_name, int(iterations), base)
        ref_value, proven = _reference(spec, setting_name, int(iterations), base)
    run0 = runs[0]
    inst, D, _ = ev.build_instance(spec)
    mode0 = run0["modes"][recording]
    bez = "bewiesenes Optimum" if proven else "beste bekannte Lösung dieser Seite"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("ALNS-Bestlösung", f"{de(run0['alns'], 2)} km", delta=f"{de(ev.gap_percent(run0['alns'], ref_value))} % über Bezug", delta_color="off")
    m2.metric("Auswahl über dem Pool", f"{de(mode0['sp'], 2)} km", delta=f"{de(mode0['sp'] - run0['alns'], 2)} km gegen ALNS", delta_color="inverse")
    m3.metric("Routen im Pool", f"{mode0['pool']}", delta=f"Savings-Start {de(run0['start_cost'], 2)} km", delta_color="off")
    m4.metric("Bezug", f"{de(ref_value, 2)} km", delta=bez, delta_color="off")
    new_masks = {m for m in mode0["chosen_masks"] if m not in {route_mask(r) for r in run0["best_routes"]}}
    c1, c2 = st.columns(2)
    c1.plotly_chart(build_routes_map(inst, run0["best_routes"], None, f"ALNS-Bestlösung: {de(run0['alns'], 2)} km, {len(run0['best_routes'])} Touren"), width="stretch", key="map_alns")
    chosen_routes = [r for m in mode0["chosen_masks"] for r in [list(run0["pools"][recording].best[m][1])]]
    c2.plotly_chart(build_routes_map(inst, chosen_routes, new_masks, f"Auswahl über dem Pool ({C.RECORDING_LABELS[recording]}): {de(mode0['sp'], 2)} km"), width="stretch", key="map_sp")
    st.caption("Rot: Touren, deren Kundenmenge nicht in der ALNS-Bestlösung steht. Quadrat: Depot. Die Zahlen gelten für diesen einen Lauf; "
               f"ein einzelner Lauf sagt über eine Instanz wenig, die Tabelle unten fasst {C.LIVE_RUNS} Läufe zusammen. "
               "Matheuristiken beweisen keine Optimalität: Der Bezug ist nur dann ein Optimum, wenn dort „bewiesenes Optimum“ steht.")
    st.plotly_chart(build_history([r["best_history"] for r in runs]), width="stretch", key="history")

# ------------------------------------------------------------------------------------------------------------------ Kernfrage (Experiment 1)
st.markdown("## ❓ Kernfrage: Was bringt der Pool auf dieser Instanz?")
if runs is not None:
    summary = ev.summarize_runs(runs, ref_value)
    rows = []
    for mode in C.RECORDINGS:
        rows.append({"Aufzeichnung": C.RECORDING_LABELS[mode], "Routen im Pool (Mittel)": f"{summary[mode + '_pool']:.0f}", "ALNS (Lücke %)": de(summary["alns"]),
                     "Auswahl (Lücke %)": de(summary[mode]), "Gewinn (Pp)": de(summary["alns"] - summary[mode]),
                     "Auswahl besser in": f"{summary[mode + '_better']} von {len(runs)} Läufen"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Lücke in % des Bezugs ({bez}); Mittel über {len(runs)} Läufe. Pp = Prozentpunkte. Die Auswahl ist über ihrem Pool optimal (Modellstatus Optimal: "
               f"{'ja' if all(m['optimal'] for r in runs for m in r['modes'].values()) else 'nicht in jedem Lauf'}), nicht über der Aufgabe.")
    best_gain = all_gain = None
    grid_label = ""
    if TABLES:
        recs = TB.small_records()
        best_gain = TB.paired(recs, C.DEFAULT_SETTING, 300, "best")["diff"]
        all_gain = TB.paired(recs, C.DEFAULT_SETTING, 300, "all")["diff"]
        grid_label = f"{len(recs)} Instanzen mit n = 20 bis 28, {C.DEFAULT_SETTING}, 300 Iterationen"
    kind, text = ev.verdict_pool(ev.gap_percent(run0["alns"], ref_value), ev.gap_percent(mode0["sp"], ref_value), mode0["pool"], mode0["new"], recording, proven,
                                 best_gain, all_gain, grid_label)
    st.caption("Verdikt für den ersten Lauf (die Karte oben):")
    getattr(st, kind)(text)
else:
    st.caption("Für diese Größe nur eingefroren, siehe oben.")

if TABLES:
    st.markdown("#### Eingefroren: Gewinn über das Raster")
    recs = TB.small_records()
    rows = []
    for b, settings in ((300, C.SETTING_NAMES), (1000, C.SETTING_NAMES), (3000, (C.DEFAULT_SETTING,))):
        for setting in settings:
            p = TB.paired(recs, setting, b, "all")
            rows.append({"Iterationen": b, "Einstellung": setting, "ALNS (Lücke %)": de(p["alns"]), "+ Pool (Lücke %)": de(p["sp"]), "gepaart (Pp ± SE)": f"{de(p['diff'])} ± {de(p['se'])}",
                         "besser auf Instanzen": f"{p['better_inst']} von {p['n_inst']}", "besser in Läufen": f"{p['better_runs']} von {p['n_runs']}"})
    st.dataframe(rows, hide_index=True, width="stretch")
    nruns = {b: len(TB.runs_of(recs[0], C.DEFAULT_SETTING, b)) for b in (300, 1000, 3000)}
    st.caption(f"{len(recs)} Instanzen mit n = 20, 24, 28 (Instanz-Zufalls-Seeds 2000 bis 2023 und 5000 bis 5023), Bezug bewiesenes Optimum (Aufzählung aller Routen), "
               f"je {nruns[300]} Läufe ({nruns[3000]} bei 3000 Iterationen), Pool aller gebauten Routen, `highspy` {TABLES['meta']['highspy']}. Gilt nur für diese Instanzfamilie, "
               "diese ALNS (Python, Operatoren der `alns-demo`) und diese Einstellungen.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Experiment 2
st.subheader("🔬 Experiment 2: Wann hilft der Pool? Die Fertigkeit der ALNS")
st.markdown("Schwindet der Gewinn bei der Einstellung „abgestimmt 2“, wenn die ALNS länger läuft? (Bei „Standard“ ist in den eingefrorenen Messungen kein Rückgang zu sehen, siehe die Tabelle „Gewinn über das Raster“ oben.) Eine Schwelle von 0,01 Prozentpunkten trennt „Gewinn“ von „kein Gewinn“ (in Verdikten und Tabellen dieselbe).")
if TABLES:
    rows = []
    for b in (300, 1000, 3000):
        p = TB.paired(TB.small_records(), C.DEFAULT_SETTING, b, "all")
        rows.append(dict(iterations=b, gap_alns=p["alns"], gap_sp=p["sp"], better=p["better_inst"], n=p["n_inst"], label="Instanzen"))
    kind, text = ev.verdict_wann_hilft(rows)
    st.caption(f"Eingefroren ({C.DEFAULT_SETTING}, 48 Instanzen, bewiesene Optima):")
    getattr(st, kind)(text)
if live:
    res = run_on_click("wann", (spec, setting_name, base), "Diese Instanz bei 100, 300 und 1000 Iterationen rechnen",
                       lambda: _wann_hilft(spec, setting_name, base), "Dreimal drei ALNS-Läufe; lokal wenige Sekunden, in der Cloud mehr.")
    if res:
        kind, text = ev.verdict_wann_hilft(res)
        st.caption(f"Diese Instanz, {C.LIVE_RUNS} Läufe je Stufe (Bezug: {'bewiesenes Optimum' if res[0]['proven'] else 'beste bekannte Lösung'}):")
        getattr(st, kind)(text)
        st.plotly_chart(build_bars([str(r["iterations"]) for r in res], [("ALNS", [r["gap_alns"] for r in res], "#4c78a8"), ("Auswahl über dem Pool", [r["gap_sp"] for r in res], "#2F6B65")],
                                   "Lücke in %"), width="stretch", key="bars_wann")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Experiment 3
st.subheader("🔬 Experiment 3: Woher kommt der Gewinn?")
st.markdown("Entweder aus **anderen Touren** (Kundenmengen, die die Bestlösung nicht hat) oder aus der **besseren Reihenfolge** innerhalb derselben Touren. Die Kontrolle ordnet jede Tour der ALNS-Bestlösung exakt um (Held-Karp, ein exaktes Teilmengenverfahren je Tour).")
if runs is not None:
    origin = ev.origin_of_chosen(run0, run0["pools"])
    hk = _reorder(spec, setting_name, int(iterations), base)
    hk_gain = None if hk is None else ev.gap_percent(run0["alns"], ref_value) - ev.gap_percent(hk, ref_value)
    kind, text = ev.verdict_woher(origin["rejected_only"] + origin["accepted_only"], origin["total"], hk_gain)
    getattr(st, kind)(text)
    st.markdown(f"Gewählte Touren (Pool aller gebauten Routen, erster Lauf): **{origin['best']}** aus der Bestlösung, **{origin['accepted_only']}** nur aus angenommenen, **{origin['rejected_only']}** nur aus verworfenen Lösungen.")
    cats = ["ALNS-Bestlösung", "ALNS umgeordnet (Held-Karp je Tour)", "Auswahl über dem Pool"]
    vals = [ev.gap_percent(run0["alns"], ref_value), None if hk is None else ev.gap_percent(hk, ref_value), ev.gap_percent(run0["modes"]["all"]["sp"], ref_value)]
    st.plotly_chart(build_bars(cats, [("Lücke in %", vals, "#4c78a8")], "Lücke in % des Bezugs"), width="stretch", key="bars_woher")
if TABLES:
    recs = TB.small_records()
    n_routes, n_new = TB.origin(recs, C.DEFAULT_SETTING, 300)
    p_best = TB.paired(recs, C.DEFAULT_SETTING, 300, "best")
    p_acc = TB.paired(recs, C.DEFAULT_SETTING, 300, "accepted")
    p_all = TB.paired(recs, C.DEFAULT_SETTING, 300, "all")
    p_hk = TB.paired(recs, C.DEFAULT_SETTING, 300, "all", upper="hk")
    st.caption(
        f"Eingefroren ({len(recs)} Instanzen, {C.DEFAULT_SETTING}, 300 Iterationen, {p_all['n_runs'] // p_all['n_inst']} Läufe): Die Auswahl wählt im Mittel {de(n_routes, 1)} Touren, davon {de(n_new, 1)} nicht aus der ALNS-Bestlösung. "
        f"Lücken: ALNS {de(p_all['alns'])} %, mit Touren der Bestlösungsfolge {de(p_best['sp'])} %, mit angenommenen {de(p_acc['sp'])} % ({de(p_acc['pool'], 0)} Touren), "
        f"mit allen gebauten {de(p_all['sp'])} % ({de(p_all['pool'], 0)} Touren). Nur umordnen (Held-Karp je Tour) bringt {de(p_all['alns'] - p_hk['alns'])} Pp."
    )
    kind, text = ev.verdict_bestfolge(p_best["diff"], p_best["se"], p_all["diff"], p_best["better_inst"], p_best["n_inst"], p_best["pool"], p_all["pool"])
    getattr(st, kind)(text)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Experiment 4
st.subheader("🔬 Experiment 4: Gleiche Iterationszahl, Pool oder mehr Iterationen?")
st.markdown("Der Pool kostet eine Auswahl, die ALNS allein kostet Iterationen. Verglichen werden **300 Iterationen mit Pool** (die Auswahl über alle gebauten Routen) und **1000 Iterationen allein** (Faktor 3,3 in Iterationen; "
            "die Rechenzeit der Auswahl ist nicht mitgezählt, der Vergleich gilt also für gleiche Iterationen, nicht für gleiche Rechenzeit), "
            "**mit jeder gezeigten Einstellung der ALNS**: Das Urteil gilt je Einstellung und je Instanzgruppe.")
if TABLES:
    cells = [("n = 20 bis 28, bewiesene Optima", TB.small_records()), ("n = 40 und 60, Bezug beste bekannte Lösung", TB.large_records())]
    for label, recs in cells:
        st.markdown(f"**{label}** ({len(recs)} Instanzen)")
        rows = []
        for setting in C.SETTING_NAMES if label.startswith("n = 20") else TB.large_settings():
            g = TB.same_iterations(recs, setting)
            kind, text = ev.verdict_gleiche_iterationen(g["diff"], g["se"], g["alns_front"], g["pool_front"], g["n"])
            rows.append({"Einstellung": setting, "Pool nach 300 (Lücke %)": de(g["pool"]), "ALNS allein nach 1000 (Lücke %)": de(g["alns"]), "gepaart (Pp ± SE)": f"{de(g['diff'], 3)} ± {de(g['se'])}", "Urteil": text})
        st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Urteil: gepaarte Differenz „Auswahl nach 300 minus ALNS allein nach 1000“; negativ heißt Pool vorn; „nicht unterscheidbar“ heißt Betrag unter zwei Standardfehlern (Standardfehler über Instanzen), kein Nachweis der Gleichheit.")
if live:
    res = run_on_click("budget", (spec, base), "Diese Instanz live vergleichen (Standard und abgestimmt 2, je drei Läufe)", lambda: _gleiches_budget(spec, base),
                       "ALNS 300 und 1000 Iterationen, je drei Läufe, zwei Einstellungen: lokal rund zehn Sekunden, in der Cloud mehr.")
    if res:
        rows = [{"Einstellung": k, "Pool nach 300 (Lücke %)": de(v["pool300"]), "ALNS allein nach 300": de(v["alns300"]), "ALNS allein nach 1000": de(v["alns1000"]),
                 "Pool vorn in": f"{v['pool_front']} von {C.LIVE_RUNS} Läufen", "ALNS vorn in": f"{v['alns_front']} von {C.LIVE_RUNS} Läufen"} for k, v in res.items()]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Eine Instanz, drei Läufe, Bezug beste bekannte Lösung dieser Rechnung: ein Beispiel, kein Verdikt über das Raster.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Experiment 5
st.subheader("🔬 Experiment 5: Der Löser allein, ohne Start und mit Start")
st.markdown("Ohne ALNS und ohne Pool: dieselbe Aufgabe als **Fluss-Modell** (kompakt, jeder Bogen eine Variable, Ladung nach Miller-Tucker-Zemlin) oder als **Aufzählung** (alle kapazitätsmöglichen Touren als Spalten, Auswahl wie oben). "
            "Beide Zeilen, **ohne Start** und **mit Start** (die ALNS-Lösung nach 300 Iterationen, per `setSolution`), werden getrennt gezeigt, nie vermischt; die ALNS-Zeit ist nicht aus der Zeitgrenze abgezogen.")
sspec = ev.InstanceSpec(int(solver_n), spec.capacity, spec.ballung, spec.seed)
res = run_on_click("solver", (sspec, float(solver_budget), solver_model, bool(solver_start)), f"Löser starten (n = {sspec.n}, {solver_model}, {'mit' if solver_start else 'ohne'} Start)",
                   lambda: dict(main=_solver(sspec, float(solver_budget), solver_model, bool(solver_start)), enum=_solver(sspec, float(solver_budget), "Aufzählung", False)),
                   "Lokal ein bis wenige Sekunden (Zeitgrenze des Fluss-Modells), in der Cloud mehr.")
if res:
    main, enum = res["main"], res["enum"]
    rows = []
    for tag, o in ((f"{main['model']}, {'mit' if main['with_start'] else 'ohne'} Start", main), ("Aufzählung, ohne Start (Bezug)", enum)):
        rows.append({"Zeile": tag, "Wert (km)": "keine Lösung" if o["obj"] is None else de(o["obj"], 2), "bewiesen optimal": "ja" if o["optimal"] else "nein", "Zeit (s)": de(o["seconds"], 1),
                     "Knoten": o["nodes"], "Spalten": o.get("columns") or "-"})
    st.dataframe(rows, hide_index=True, width="stretch")
    if enum["optimal"] and enum["obj"] is not None:
        flow_gap = None if main["model"] == "Aufzählung" or main["obj"] is None else ev.gap_percent(main["obj"], enum["obj"])
        kind, text = ev.verdict_loeser_allein("bewiesen", enum["seconds"], enum["columns"], flow_gap, float(solver_budget))
    else:
        kind, text = ev.verdict_loeser_allein("nicht bewiesen", None, enum.get("columns"), None, max(float(solver_budget), 5.0))
    getattr(st, kind)(text)
    if main["with_start"] and main["start_cost"] is not None and main["obj"] is not None:
        st.caption(f"Mit Start: Wert {de(main['obj'], 2)} km gegen Startwert {de(main['start_cost'], 2)} km. „Nie schlechter als der Start“ folgt aus der Konstruktion; die Information ist, ob der Löser den Start verbessert.")
else:
    st.caption("Wählen Sie in der Seitenleiste unter „Löser allein“ Modell, Start und Größe und starten Sie den Löser.")
if TABLES:
    solver = TABLES["solver"]
    st.markdown(f"#### Eingefroren: Löser allein ({len(solver)} Instanzen, je {len(solver[0]['flow_ohne']) // 2} Zufalls-Seeds des Lösers je Zeitgrenze)")
    rows = []
    for n_ in (20, 30, 40):
        recs = [r for r in solver if r["n"] == n_]
        alns_gap = sum(sum(ev.gap_percent(a["alns"], TB.solver_reference(r)) for a in r["alns1000"]) / len(r["alns1000"]) for r in recs) / len(recs)
        sp_gap = sum(sum(ev.gap_percent(a["sp"], TB.solver_reference(r)) for a in r["alns1000"]) / len(r["alns1000"]) for r in recs) / len(recs)
        for b in (5.0, 10.0):
            g0, c0, none0, tot0 = TB.solver_gaps(recs, "flow_ohne", b)
            g1, c1, none1, tot1 = TB.solver_gaps(recs, "flow_mit", b)
            rows.append({"n": n_, "Zeitgrenze (s)": f"{b:.0f}", "Fluss ohne Start (Lücke %)": de(g0, 2), "ohne Lösung": f"{none0} von {tot0}",
                         "Fluss mit Start (Lücke %)": de(g1, 2), "mit Start ohne Lösung": f"{none1} von {tot1}", "zum Vergleich: ALNS 1000 (Lücke %)": de(alns_gap, 2),
                         "ALNS 1000 + Auswahl (Lücke %)": de(sp_gap, 2)})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Lücke zum bewiesenen Optimum (n = 20) beziehungsweise zur besten bekannten Lösung (n = 30, 40; Minimum aller gemessenen Werte der Instanz, also eine Untergrenze der Lücke zum Optimum). "
               "Mittel je Instanz über die Zufalls-Seeds des Lösers, dann über die Instanzen; die ALNS-Zeit ist nicht aus der Zeitgrenze abgezogen. Das Ergebnis des Lösers hängt stark am Zufalls-Seed und an der Instanz.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Experiment 6
st.subheader("🔬 Experiment 6: Kleine Arbeitsgrenze und Warmstart")
_kn_klein, _kn_gesamt_klein = TB.node_counts("small") if TABLES else (0, 0)
_kn_gross, _kn_gesamt_gross = TB.node_counts("large") if TABLES else (0, 0)
st.markdown("Die Auswahl über dem Pool wird fast immer in der Wurzel oder im ersten Knoten gelöst"
            + (f" ({_kn_klein} von {_kn_gesamt_klein} kleinen und {_kn_gross} von {_kn_gesamt_gross} großen eingefrorenen Auswahlen)" if TABLES else "") + ". Mit **Knotengrenze 0** (nur die Wurzel) findet der Löser kalt meist **keine** Lösung; mit **Warmstart** (der ALNS-Lösung als Start) hat er immer eine.")
if runs is not None:
    res = _limited(spec, setting_name, int(iterations), base, int(nodes), bool(warm))
    kind, text = ev.verdict_arbeitsgrenze(int(nodes), bool(warm), res["obj"], res["optimal"], res["alns"])
    getattr(st, kind)(text)
    rows = []
    for limit in C.NODE_CHOICES:
        row = {"Knotengrenze": limit}
        for w, tag in ((False, "kalt"), (True, "mit Warmstart")):
            o = _limited(spec, setting_name, int(iterations), base, limit, w)
            row[tag] = "keine Lösung" if o["obj"] is None else f"{de(o['obj'], 2)} km ({o['status']})"
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Pool aller gebauten Routen des ersten Laufs ({run0['modes']['all']['pool']} Touren), ALNS-Wert {de(run0['alns'], 2)} km. „Nie schlechter als die ALNS“ gilt mit Warmstart per Konstruktion; gemessen wird, ob die Auswahl besser ist als der Start.")
if TABLES:
    nodes_data = TABLES["nodes"]
    st.markdown(f"#### Eingefroren: {len(nodes_data)} Pools mit n = 40 und 60 (abgestimmt 2, 1000 Iterationen, erster Lauf)")
    rows = []
    for limit in (0, 1, 10, 100, 1000, C.NODE_LIMIT):
        row = {"Knotengrenze": limit}
        for tag in ("kalt", "warm"):
            cnt_sol = cnt_better = cnt_opt = 0
            for r in nodes_data:
                o = r["arms"][f"{limit}|{tag}"]["runs"][0]
                cnt_sol += o["obj"] is not None
                cnt_better += o["obj"] is not None and o["obj"] < r["alns"] - 1e-9
                cnt_opt += bool(o["optimal"])
            row[f"{'kalt' if tag == 'kalt' else 'mit Warmstart'}: Lösung / besser als ALNS / bewiesen"] = f"{cnt_sol} / {cnt_better} / {cnt_opt} von {len(nodes_data)}"
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    reps = sum(a["repeat_equal"] for r in nodes_data for a in r["arms"].values())
    total = sum(1 for r in nodes_data for _ in r["arms"])
    st.caption(f"Wiederholbarkeit: derselbe Aufruf mit Knotengrenze, gleichem Zufalls-Seed und `threads = 1` gab in {reps} von {total} Wiederholungspaaren Wert, Knoten, Iterationen und Status gleich.")

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Grenzen
st.subheader("🚧 Wo die Annahmen enden")
cfg = C.SETTINGS[C.DEFAULT_SETTING]
zeile_alns = (f"Die Gegenseite ist eine ALNS in Python mit den Operatoren der `alns-demo`; „{C.DEFAULT_SETTING}“ ({cfg['k_percent']} %; {de(cfg['t0_factor'], 2)}) ist der beste Punkt eines 4 × 4-Rasters auf 16 Instanzen "
              "(Abstimmen und Messen auf getrennten Instanzen). Gegen einen starken Metaheuristik-Standard (HGS-CVRP, ohne Pool) wurde nicht gemessen: „der Pool schlägt die Metaheuristik“ gilt hier nicht.")
zeile_einst = "Experiment 4 (gleiche Iterationen, nicht gleiche Rechenzeit) zeigt das Urteil je Einstellung; mit einer anderen Einstellung der ALNS kann es anders ausfallen."
zeile_zelle = "Ein Lauf sagt über eine Instanz wenig; der Gewinn hängt an Instanzgruppe, Iterationszahl und Einstellung."
zeile_loeser = "Das Fluss-Modell (MTZ) ist kompakt; die Aufzählung beweist das Optimum nur, solange alle Touren aufzählbar sind und die Zeit reicht (live bis n = 16, bei großer Kapazität nicht immer innerhalb der Zeitgrenze; die eingefrorene Tabelle zeigt, dass sie bei n = 20 nicht in jedem Lauf beweist)."
if TABLES:
    ks, vs = TB.paired(TB.small_records(), C.DEFAULT_SETTING, 1000, "all")["alns"], TB.paired(TB.small_records(), "V2-Wahl", 1000, "all")["alns"]
    zeile_alns += (f" Auf den Messinstanzen (n = 20 bis 28, 1000 Iterationen) liegt die ALNS mit „{C.DEFAULT_SETTING}“ bei {de(ks)} % über dem Optimum, mit „V2-Wahl“ bei {de(vs)} %: "
                   "Die Abstimmung auf 16 Instanzen überträgt sich nur teilweise.")
    urteile = []
    for setting in C.SETTING_NAMES:
        g = TB.same_iterations(TB.small_records(), setting)
        urteile.append(f"{setting} {de(g['diff'])} ± {de(g['se'])}")
    zeile_einst = "Gepaarte Differenz „Auswahl nach 300 minus ALNS allein nach 1000“ in Prozentpunkten (negativ: Pool vorn), n = 20 bis 28: " + "; ".join(urteile) + ". " + zeile_einst
    share = TB.gain_share(TB.large_records(), C.DEFAULT_SETTING, 1000, (60, 60))
    zeile_zelle = (f"Bei n = 40 und 60 liegen {de(100 * share, 0)} % des Gewinns (1000 Iterationen, {C.DEFAULT_SETTING}) in der Zelle n = 60, Kapazität 60 "
                   f"({len(TB.large_records((60, 60)))} von {len(TB.large_records())} Instanzen). " + zeile_zelle)
    g40 = TB.solver_gaps([r for r in TABLES["solver"] if r["n"] == 40], "flow_ohne", 10.0)
    zeile_loeser = (f"Das Fluss-Modell lag bei n = 40 nach 10 s ohne Start im Mittel {de(g40[0], 1)} % über dem Bezug (Zufalls-Seed und Instanz streuen stark). " + zeile_loeser)
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Die ALNS ist einfach und nur grob abgestimmt.** | {zeile_alns} | `alns-demo` (ALNS ohne exakten Baustein) |
| **Die Einstellung entscheidet über „nicht unterscheidbar“.** | {zeile_einst} | - |
| **Der Pool ist die Grenze der Auswahl.** | Fehlt eine Tour einer optimalen Aufteilung im Pool, liegt die Auswahl über dem Optimum; sie beweist nichts. Das Handbeispiel der Tests zeigt es mit 42 gegen 40. | `crew-pairing-demo` (Pool aus Spaltengenerierung) |
| **Der Gewinn hängt an der Instanzgruppe.** | {zeile_zelle} | - |
| **„Löser allein“ ist ein Modell ohne problemspezifische Schnitte (die eigenen Schnitte von HiGHS laufen) und ohne Feinabstimmung.** | {zeile_loeser} | - |
| **Gemessen mit `highspy` 1.16.1, `threads = 1`.** | Andere Fassungen oder Einstellungen des Lösers können andere Zeiten und Knotenzahlen liefern; die Auswahlwerte bei bewiesenem Optimum gelten unabhängig davon. Zeiten sind Größenordnungen, keine Eigenschaft des Verfahrens. | - |
| **Erfundene Daten.** | Instanzen: Depot in der Mitte, Kunden gleichverteilt oder gebündelt, Bedarf 1 bis 9. Für echte Netze ist das eine Lernumgebung, keine Entscheidungsgrundlage. | - |
    """
)

st.markdown("---")

# ------------------------------------------------------------------------------------------------------------------ Mathematik
with st.expander("📐 Mathematische Formulierung"):
    st.markdown("**Lesehilfe.** Gegeben sind ein Depot, $n$ Kunden mit Bedarf $q_i$, Fahrzeuge der Kapazität $Q$ und Entfernungen $d_{ij}$; gesucht ist eine Aufteilung der Kunden in Touren, die zusammen am kürzesten ist.")
    st.markdown(
        """
| Symbol | Bedeutung |
|---|---|
| $N = \\{1, \\dots, n\\}$ | Kunden, Depot ist der Knoten $0$ |
| $q_i,\\ Q$ | Bedarf des Kunden $i$ (ganzzahlig, 1 bis 9), Kapazität |
| $d_{ij}$ | euklidische Entfernung zwischen den Knoten $i$ und $j$ |
| $S \\subseteq N$ | Kundenmenge einer Tour, kapazitätsmöglich, wenn $\\sum_{i \\in S} q_i \\le Q$ |
| $c_S$ | Länge der kürzesten bekannten Tour über $S$ (Depot, alle Kunden aus $S$, Depot) |
| $\\mathcal{P}$ | Pool: Menge der Kundenmengen $S$, die die ALNS beim Suchen gebaut hat |
        """
    )
    st.markdown(
        r"""
**Auswahl über dem Pool (Set-Partitioning).** Variable $x_S \in \{0,1\}$ für jede Menge $S \in \mathcal{P}$:

$$\min \sum_{S \in \mathcal{P}} c_S\, x_S \qquad \text{unter} \qquad \sum_{S \in \mathcal{P}:\, i \in S} x_S = 1 \quad \forall i \in N, \qquad x_S \in \{0,1\}.$$

Der Optimalwert ist höchstens der Wert der besten ALNS-Lösung, weil deren Touren in $\mathcal{P}$ stehen, und er ist nur über $\mathcal{P}$ optimal. Mit $\mathcal{P} = $ alle kapazitätsmöglichen Mengen ist er das Optimum des CVRP (**Aufzählungsmodell**).

**Pool.** $\mathcal{P}$ ist die Menge der Kundenmengen aller Touren der Lösungen, die je nach Aufzeichnung gebaut, angenommen oder als neue Bestlösung gefunden wurden (einschließlich der Savings-Startlösung); zu jeder Menge zählt die kürzeste bekannte Reihenfolge $c_S$.

**Kürzeste Reihenfolge einer Menge (Held-Karp).** $f(T, j)$ sei die kürzeste Strecke vom Depot über alle Kunden aus $T \subseteq S$ mit Endkunde $j \in T$:
$f(\{j\}, j) = d_{0j}$ und $f(T, j) = \min_{i \in T \setminus \{j\}} \big(f(T \setminus \{j\}, i) + d_{ij}\big)$; $c_S = \min_{j \in S} \big(f(S, j) + d_{j0}\big)$.

**Fluss-Modell (MTZ), Gegenseite „Löser allein“.** Variablen $x_{ij} \in \{0,1\}$ für jeden Bogen, $u_i$ die Ladung nach Kunde $i$:

$$\min \sum_{i \ne j} d_{ij}\, x_{ij} \quad \text{unter} \quad \sum_{i \ne j} x_{ij} = 1,\ \ \sum_{i \ne j} x_{ji} = 1 \ \ (j \in N), \qquad u_j \ge u_i + q_j - Q\,(1 - x_{ij}) \ \ (i \ne j \in N), \qquad q_j \le u_j \le Q.$$

Das Depot hat keine Gradgleichung (die Zahl der Touren ist frei). Das Modell ist schwächer als das Aufzählungsmodell.

**Gelöst** wird mit HiGHS über `highspy` 1.16.1 mit `mip_rel_gap = 0`, `mip_abs_gap = 1e-9`, `threads = 1`; „bewiesen optimal“ gilt nur bei Modellstatus Optimal.

**Literatur** (nur als Verweis, keine Zahlen von dort): Subramanian, Uchoa, Ochi: ILS-RVND-SP (Pool aus einer Iterated Local Search plus Set-Partitioning); Vidal: HGS-CVRP, 2022 (ohne Pool); Ropke, Pisinger: ALNS, 2006.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html)."
)
