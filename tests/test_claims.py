"""Aussagen der README (DEMO-PLAYBOOK §4, §11a): Der Befunde-Block ist aus den Tabellen erzeugt, jede andere Zahl steht in einer erlaubten Menge.

Zwei Wege: (1) Der Block „Befunde“ der README ist die Ausgabe von `rpa_tables.befunde_markdown()`, also aus `rpa_tables.json` gebildet; die README muss ihn
wörtlich enthalten. (2) Jede andere Zahl der README muss irgendwo in einer erlaubten Menge stehen: im Block, bei den Zahlen der Bauart (Seeds, Versionen, Grenzen aus
`rpa_constants`, pauschal kleine Zahlen und die Reglerwerte), bei den Plan-Zahlen (`PLAN_ZAHLEN`, als solche in der README genannt, ungeprüft) oder unter den aus den
Tabellen berechneten Zahlen (`ABGELEITET`). Der Test prüft NICHT, dass eine Zahl zur richtigen Größe gehört (etwa „4 von 18“ gegen „4 von 48“) und nicht die Wörter
um sie („vorn“, „nicht unterscheidbar“); das ist Handprüfung."""

import re
from pathlib import Path

import rpa_constants as C
import rpa_tables as TB

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")
BEGIN, END = "<!-- BEFUNDE:BEGIN -->", "<!-- BEFUNDE:END -->"
NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")

# Zahlen aus PLAN-02 (Vormessung, anderer Generator und anderer Zufall): nur in „Befunde und Korrekturen“ als Plan-Zahlen genannt
PLAN_ZAHLEN = {"0,278", "0,058", "0,33", "0,06", "0,038", "0,013", "0,017", "0,008", "14", "50", "0,3", "0,162", "0,121", "0,069", "0,303", "0,217", "0,061", "0,031", "0,025",
               "0,332", "0,055", "0,294", "0,085", "0,026", "0,00", "0,09", "0,313", "0,020", "0,006", "0,000", "0,001", "0,017", "5", "3", "4",
               "0,056", "0,087", "0,092", "0,153", "0,155", "0,17", "0,255", "0,628", "1,2", "11,0", "14608", "27,6", "36", "55079", "74", "8,6"}
# Zahlen des Handbeispiels (`tests/test_handbeispiel.py` prüft 41 Spalten, 166 Aufteilungen, Auswahl 44), als solche in der README genannt
HANDBEISPIEL_ZAHLEN = {"41", "44", "166"}
# Zahlen des Bauprotokolls (Zahl der gesammelten Tests, einmaliger Lauf des Orakels mit RPA_ORACLE_N=250): im Test nicht nachrechenbar, in der README mit „Zum Stand der Textprüfung“ bzw. „einmalig“ genannt
BAUPROTOKOLL_ZAHLEN = {"339", "250"}


def _block():
    assert BEGIN in README and END in README, "Marken des Befunde-Blocks fehlen"
    return README.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n")


def test_befunde_block_ist_die_ausgabe_der_tabellen():
    assert _block().strip() == TB.befunde_markdown().strip()


def test_readme_hat_die_pflichtabschnitte_in_der_reihenfolge():
    kopf = [m.group(1) for m in re.finditer(r"^## (.+)$", README, flags=re.M)]
    erwartet = ["Warum dieses Problem", "Befunde und Korrekturen gegenüber dem Plan", "Modell", "Methodik", "Befunde (gemessen, keine Behauptungen)", "Ehrliche Grenzen",
                "Tests", "Dateistruktur", "Bewusst nicht umgesetzt", "Lokal ausführen"]
    positionen = [kopf.index(e) for e in erwartet]
    assert positionen == sorted(positionen)


def test_readme_enthaelt_kein_todo_und_den_live_link():
    assert "TODO" not in README
    assert "sebastianhanisch-routenpool-auswahl-demo.streamlit.app" in README
    assert "github.com/sebastianhanisch-net/routenpool-auswahl-demo" in README


def _bekannte_zahlen():
    """Alle Zahlen, die die README nennen darf (als Text, wie sie dort stehen)."""
    bekannt = set(NUM.findall(_block()))
    bekannt |= set(PLAN_ZAHLEN)
    bekannt |= {str(x) for x in (C.NODE_LIMIT, C.LIVE_N_MAX, C.LIVE_RUNS, C.LIVE_RUN_SEED_BASE, C.N_MIN, C.N_MAX, C.CAPACITY_MIN, C.CAPACITY_MAX, C.SOLVER_N_MIN, C.SOLVER_N_MAX,
                                C.HK_LIVE_MAX, C.EMERGENCY_SECONDS, *C.ITERATION_CHOICES, *C.NODE_CHOICES, C.SEED_MAX)}
    bekannt |= {f"{x:g}".replace(".", ",") for x in (C.GAP_THRESHOLD, C.COOLING_END, *[v for s in C.SETTINGS.values() for v in s.values()])}
    bekannt |= {str(int(v)) for s in C.SETTINGS.values() for v in s.values() if float(v).is_integer()}
    data = TB.load()
    bekannt |= {str(r["seed"]) for key in ("small", "large", "solver") for r in data[key]}
    bekannt |= {str(r["seed"]) for r in data["tune"]["instances"]}
    bekannt |= {str(x) for x in range(9100, 9106)} | {str(x) for x in range(9200, 9203)}
    bekannt |= HANDBEISPIEL_ZAHLEN | BAUPROTOKOLL_ZAHLEN | {"1.16"}
    bekannt |= {"1100", "1115", "2000", "2023", "5000", "5023", "6000", "6011", "7000", "7017", "1.16.1", "1,16,1"}
    bekannt |= {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "12", "16", "20", "24", "28", "30", "40", "48", "60", "100", "120", "300", "1000", "3000", "300", "2026", "10000"}
    bekannt |= ABGELEITET()
    return bekannt


def ABGELEITET():
    """Zahlen der README-Prosa, die aus den Tabellen abgeleitet sind (hier berechnet, nicht von Hand)."""
    data = TB.load()
    small, large = TB.small_records(), TB.large_records()
    tuned = C.DEFAULT_SETTING
    out = set()
    d = TB.de
    for setting in C.SETTING_NAMES:
        for b in (300, 1000):
            p = TB.paired(small, setting, b, "all")
            out |= {d(p["diff"]), d(p["se"]), d(p["alns"]), d(p["sp"]), d(p["diff"] / p["alns"] * 100, 0), d(p["pool"], 0)}
    p3 = TB.paired(small, tuned, 3000, "all")
    out |= {d(p3["diff"]), d(p3["se"]), d(p3["alns"]), d(p3["sp"])}
    for mode in C.RECORDINGS:
        for b in (300, 1000):
            p = TB.paired(small, tuned, b, mode)
            out |= {d(p["diff"]), d(p["se"]), d(p["pool"], 0), d(p["diff"] / TB.paired(small, tuned, b, "all")["diff"] * 100, 0)}
    out |= {d(x, 1) for x in TB.origin(small, tuned, 300)}
    b0 = data["tune"]["grid"]
    out |= {d(v) for v in b0.values()}
    p = TB.paired(large, tuned, 1000, "all")
    out |= {d(p["diff"]), d(p["se"]), d(p["alns"]), d(p["sp"])}
    out |= {d(100 * TB.gain_share(large, tuned, 1000, cell), 0) for cell in ((60, 60), (40, 60), (60, 120), (40, 120))}
    # Anteil der Zelle n = 60, Kapazität 60 bei den anderen Einstellungen, und Kapazität 60 insgesamt (n = 40 und 60) bei „abgestimmt 2“
    out |= {d(100 * TB.gain_share(large, setting, 1000, (60, 60)), 0) for setting in C.SETTING_NAMES}
    out.add(d(100 * (TB.gain_share(large, tuned, 1000, (60, 60)) + TB.gain_share(large, tuned, 1000, (40, 60))), 0))
    # gepaarte Differenz der ALNS-Werte zweier Einstellungen (Punkt 1 und 11 der README): „abgestimmt 2“ minus „V2-Wahl“ (klein, 1000), minus „V2-Wahl“ und Standard (groß, 1000)
    for recs, other in ((small, "V2-Wahl"), (large, "V2-Wahl"), (large, "Standard")):
        diffs = [TB.inst_gap(r, tuned, 1000, "alns") - TB.inst_gap(r, other, 1000, "alns") for r in recs]
        out |= {d(sum(diffs) / len(diffs)), d(TB.se(diffs)), d(abs(sum(diffs) / len(diffs)))}
    out.add(str(max(r["columns"] for r in small)))                      # größte Aufzählung der kleinen Instanzen (Spalten)
    return out


def test_jede_zahl_der_readme_ist_belegt():
    ohne_block = README.replace(_block(), "")
    ohne_block = re.sub(r"https?://\S+|`[^`]*`", " ", ohne_block)                    # Adressen und Code
    ohne_block = re.sub(r"\b[A-Za-z]+[0-9]+[A-Za-z0-9]*\b", " ", ohne_block)        # Namen wie ILS-RVND-SP2, v1
    unbelegt = sorted({z for z in NUM.findall(ohne_block) if z not in _bekannte_zahlen()})
    assert not unbelegt, f"Zahlen der README ohne Beleg (in `PLAN_ZAHLEN`/`ABGELEITET` oder im Block nachweisen): {unbelegt}"
