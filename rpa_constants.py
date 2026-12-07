"""Konstanten: Instanzfamilie, ALNS-Parameter (Namen wie in `alns-demo`, weil die kopierten Bausteine sie so lesen), Regler-Grenzen, Presets.

Komplexität an den Reglergrenzen (DEMO-PLAYBOOK 1c): ALNS-Lauf O(Iterationen · k · n · Routen) in Python; Auswahl-MIP über den Pool
(bis einige tausend Spalten, n Zeilen); Aufzählung aller Routen O(M · n²) mit M = Zahl der kapazitätsmöglichen Kundenmengen (n = 16,
Kapazität 25: 9 916 Spalten; n = 20: in den Messungen bis 182 993 Spalten, deshalb nur eingefroren); Fluss-Modell (MTZ) O(n²) Variablen."""

# --- Instanzfamilie (wie `alns-demo`: Depot in der Mitte eines 100 x 100-km-Gebiets, euklidische Entfernungen; erfundene Daten) -------------
AREA = 100.0                     # Kantenlänge des Gebiets in km
N_CLUSTERS = 5
CLUSTER_SIGMA = 6.0              # Streuung einer Gruppe in km
CLUSTER_MARGIN = 12.0            # Gruppenmittelpunkte liegen mindestens so weit vom Rand entfernt
DEMAND_MIN, DEMAND_MAX = 1, 9    # Bedarf je Kunde (ganzzahlig, gleichverteilt)

# --- ALNS (Namen und Werte wie in `alns-demo`; von den kopierten Bausteinen gelesen) ---------------------------------------------------------
REACTION_FACTOR = 0.2            # Ropke & Pisinger 2006: Gewichts-Update-Trägheit
SEGMENT_LENGTH = 100             # Iterationen je Gewichts-Update-Segment
REWARD_BEST, REWARD_BETTER, REWARD_ACCEPTED, REWARD_REJECTED = 33.0, 9.0, 3.0, 0.0
SISR_MAX_STRING_LENGTH = 10      # Christiaens & Vanden Berghe 2020: höchste Stringlänge je entfernter Route
SHAW_DISTANCE_WEIGHT, SHAW_DEMAND_WEIGHT = 9.0, 1.0
WORST_REMOVAL_P = 3
DESTROY_OPS = ("random", "worst", "shaw", "sisr")
REPAIR_OPS = ("greedy", "regret2")
COOLING_END = 0.01               # die Temperatur fällt nach der gewählten Iterationszahl auf 1 % der Starttemperatur

# Die drei gezeigten Einstellungen (Zerstörungsanteil k in %, Starttemperatur T0 als Faktor der Startkosten). Herkunft in der README:
# "Standard" = Voreinstellung der `alns-demo`; "V2-Wahl" und "abgestimmt 2" aus Rastern auf getrennten Instanzen (tools/rpa_make_tables.py tune).
SETTINGS = {
    "Standard": {"k_percent": 20, "t0_factor": 0.1},
    "V2-Wahl": {"k_percent": 35, "t0_factor": 0.3},
    "abgestimmt 2": {"k_percent": 35, "t0_factor": 0.03},
}
DEFAULT_SETTING = "abgestimmt 2"
SETTING_NAMES = tuple(SETTINGS)

# --- Auswahl (Set-Partitioning, highspy) ----------------------------------------------------------------------------------------------------
NODE_LIMIT = 200000              # Knotengrenze der Auswahl (mip_max_nodes); in den Messungen brauchten fast alle Auswahlen höchstens 1 Knoten (4749 von 4752 kleinen, alle 972 großen)
EMERGENCY_SECONDS = 300.0        # Zeitgrenze nur als Notbremse
GAP_THRESHOLD = 0.01             # Prozentpunkte: ein Gewinn bis zu dieser Schwelle gilt als „kein Gewinn“ (Verdikte und Experiment 2)
RECORDINGS = ("best", "accepted", "all")
RECORDING_LABELS = {"best": "nur Routen der Bestlösungsfolge", "accepted": "Routen aller angenommenen Lösungen", "all": "Routen aller gebauten Lösungen"}

# --- Regler-Grenzen (Seitenleiste) ----------------------------------------------------------------------------------------------------------
SEED_MAX, DEFAULT_SEED = 999999, 3220
N_MIN, N_MAX, DEFAULT_N, N_STEP = 14, 60, 28, 2
LIVE_N_MAX = 28                  # ALNS-Läufe live nur bis zu dieser Kundenzahl; größere Instanzen nur eingefroren
CAPACITY_MIN, CAPACITY_MAX, DEFAULT_CAPACITY, CAPACITY_STEP = 15, 120, 20, 5
BALLUNG_CHOICES = (0, 50)
ITERATION_CHOICES = (100, 300, 1000)
DEFAULT_ITERATIONS = 300
NODE_CHOICES = (0, 1, 10, 100, 1000)
DEFAULT_NODES = 1000
LIVE_RUNS = 3                    # ALNS-Läufe je Live-Experiment (Zufalls-Seeds LIVE_RUN_SEED_BASE + 0 .. 2)
LIVE_RUN_SEED_BASE = 9100
SOLVER_N_MIN, SOLVER_N_MAX, SOLVER_DEFAULT_N = 8, 16, 12    # „Löser allein“ live (Aufzählung aller Routen: n = 16, Kapazität 25: 9 916 Spalten)
SOLVER_BUDGET_CHOICES = (1.0, 2.0, 5.0)                     # Sekunden Zeitgrenze für das Fluss-Modell live
HK_LIVE_MAX = 12                 # Held-Karp je Route (Kontrollzahl „Umordnen“) nur für Routen bis zu dieser Kundenzahl

# --- Messprotokoll der eingefrorenen Tabellen (Seeds getrennt: Abstimmen, Messen) -----------------------------------------------------------
TABLES_FILE = "rpa_tables.json"

COLOR_BEST = "#4c78a8"
COLOR_CHOSEN = "#2F6B65"
COLOR_NEW = "#d62728"
COLOR_OTHER = "rgba(150,150,150,0.55)"

_BASIS = dict(n=28, capacity=20, ballung=0, seed=3220, setting="abgestimmt 2", iterations=300, run_seed=9100, recording="all", nodes=1000, warm=True,
              solver_n=12, solver_model="Aufzählung", solver_start=False, solver_budget=2.0)
PRESETS = {
    "Unfertige ALNS, n = 28": dict(_BASIS),
    "ALNS mit 1000 Iterationen, n = 28 (Fall ohne Effekt)": dict(_BASIS, iterations=1000),
    "Nur Bestlösungs-Routen": dict(_BASIS, recording="best"),
    "Kleine Arbeitsgrenze ohne Warmstart": dict(_BASIS, nodes=0, warm=False),
    "Löser allein, n = 12": dict(_BASIS, solver_model="Fluss"),
    "Unfertige ALNS, n = 60, Kapazität 60 (eingefroren)": dict(_BASIS, n=60, capacity=60),
}
PRESET_HELP = {   # jede Aussage prüft tests/test_presets.py am gerechneten Fall
    "Unfertige ALNS, n = 28": "Nach 300 Iterationen findet die Auswahl über alle gebauten Routen im ersten Lauf eine kürzere Aufteilung als die ALNS.",
    "ALNS mit 1000 Iterationen, n = 28 (Fall ohne Effekt)": "Dieselbe Instanz nach 1000 Iterationen: In allen drei Läufen findet die Auswahl nichts Besseres; auf anderen Instanzen findet sie auch bei 1000 Iterationen noch Besseres (Experiment 2).",
    "Nur Bestlösungs-Routen": "Pool nur aus den Routen neuer Bestlösungen: im ersten Lauf kein Gewinn, obwohl der Pool aller gebauten Routen einen bringt.",
    "Kleine Arbeitsgrenze ohne Warmstart": "Knotengrenze 0 ohne Warmstart: Der Löser liefert keine Lösung, obwohl die ALNS-Aufteilung im Pool steht; mit Warmstart hat er immer eine.",
    "Löser allein, n = 12": "Experiment 5 mit dem Fluss-Modell (MTZ) auf 12 Kunden; der Löser startet mit dem Knopf im Abschnitt „Löser allein“.",
    "Unfertige ALNS, n = 60, Kapazität 60 (eingefroren)": "n = 60 wird nicht live gerechnet; die Demo zeigt die eingefrorene Zelle (n = 60, Kapazität 60).",
}
