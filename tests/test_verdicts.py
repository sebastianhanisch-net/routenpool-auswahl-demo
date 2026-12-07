"""Verdikte: reine Funktionen `verdict_*(...) -> (Art, Text)`; je Zweig ein handgesetzter Wert, jede Zahl im Text, jede Schwelle an ihrem Rand."""

import pytest

import rpa_constants as C
import rpa_evaluation as ev


# ------------------------------------------------------------------------------------------------------------------ Formate
def test_dezimalkomma_und_luecke():
    assert ev.de(1.23456) == "1,235" and ev.de(2.0, 1) == "2,0" and ev.de1(0.05) == "0,1"
    assert ev.gap_percent(102.0, 100.0) == pytest.approx(2.0)


# ------------------------------------------------------------------------------------------------------------------ Experiment 1
def test_pool_kein_gewinn_bis_zur_schwelle_einschliesslich():
    assert C.GAP_THRESHOLD == 0.01
    art, text = ev.verdict_pool(1.505, 1.500, 12, 0, "all", False)
    assert art == "info" and text == "Kein Gewinn: Die Auswahl aus 12 Routen liegt bei 1,500 %, die ALNS bei 1,505 %. Bezug der Lücken ist die beste bekannte Lösung dieser Rechnung, kein Optimum."
    assert ev.verdict_pool(1.510, 1.500, 12, 0, "all", False)[0] == "info"           # Gewinn genau 0,01: noch kein Gewinn
    assert ev.verdict_pool(1.511, 1.500, 12, 1, "all", False)[0] == "success"        # 0,011: Gewinn


def test_pool_gewinn_ohne_bewiesenes_optimum():
    art, text = ev.verdict_pool(2.0, 1.2, 40, 3, "all", False)
    assert art == "success"
    assert text == "Gewinn 0,800 Prozentpunkte (ALNS 2,000 %, Auswahl 1,200 %); 3 der gewählten Routen stehen nicht in der ALNS-Bestlösung. Bezug der Lücken ist die beste bekannte Lösung dieser Rechnung, kein Optimum."


def test_pool_gewinn_trifft_das_optimum_oder_nicht():
    _, trifft = ev.verdict_pool(1.0, 0.0, 30, 2, "all", True)
    assert trifft.endswith("Die Auswahl trifft hier das bewiesene Optimum; das gilt nur für diese Instanz.")
    _, nicht = ev.verdict_pool(1.0, 0.4, 30, 2, "all", True)
    assert nicht.endswith("Das Optimum erreicht die Auswahl hier nicht.") and "trifft" not in nicht


def test_pool_bestloesungsfolge_nennt_den_pool_und_die_gemessenen_mittel():
    _, ohne = ev.verdict_pool(1.0, 1.0, 6, 0, "best", False)
    assert ohne.endswith("Der Pool enthält nur Routen der Bestlösungsfolge. Bezug der Lücken ist die beste bekannte Lösung dieser Rechnung, kein Optimum.")
    _, mit = ev.verdict_pool(1.0, 1.0, 6, 0, "best", False, best_gain=0.05, all_gain=0.4, grid_label="48 Instanzen")
    assert "(48 Instanzen) brachte das im Mittel 0,050 Prozentpunkte gegen 0,400 mit allen Routen." in mit and mit.endswith("kein Optimum.")
    assert "Bestlösungsfolge" not in ev.verdict_pool(1.0, 1.0, 6, 0, "all", False, best_gain=0.05, all_gain=0.4)[1]


# ------------------------------------------------------------------------------------------------------------------ Experiment 2
def _zeile(its, a, s, better=5, n=10):
    return dict(iterations=its, gap_alns=a, gap_sp=s, better=better, n=n, label="Instanzen")


def test_wann_hilft_gewinn_auf_jeder_stufe():
    art, text = ev.verdict_wann_hilft([_zeile(300, 1.0, 0.5, 7), _zeile(1000, 0.6, 0.4, 5)])
    assert art == "success"
    assert text == "300 Iterationen: Gewinn 0,500 Prozentpunkte, besser auf 7 von 10 Instanzen; 1000 Iterationen: Gewinn 0,200 Prozentpunkte, besser auf 5 von 10 Instanzen."


def test_wann_hilft_kein_gewinn_ab_einer_stufe_bis_zur_hoechsten():
    art, text = ev.verdict_wann_hilft([_zeile(300, 1.0, 0.5), _zeile(1000, 0.300, 0.295)])
    assert art == "info"
    assert "1000 Iterationen: kein Gewinn (ALNS 0,300 %, Auswahl 0,295 %)" in text
    assert text.endswith("Ab 1000 Iterationen bringt der Pool bis zur höchsten gerechneten Stufe (1000) im Mittel höchstens 0,01 Prozentpunkte; darüber ist nichts gerechnet.")
    assert "fertig" not in text and "nichts mehr" not in text and "schwindet nicht gleichmäßig" not in text


def test_wann_hilft_kein_gewinn_auf_allen_stufen():
    art, text = ev.verdict_wann_hilft([_zeile(100, 1.0, 1.0), _zeile(300, 0.8, 0.795)])
    assert art == "info"
    assert text.endswith("Auf allen gerechneten Stufen bringt der Pool im Mittel höchstens 0,01 Prozentpunkte.")
    assert "Ab " not in text and "fertig" not in text


def test_wann_hilft_stufe_ohne_gewinn_vor_einer_mit_gewinn_ist_nicht_fertig():
    """Voreinstellung der App (n = 28, Q = 20, abgestimmt 2): 100 Iterationen kein Gewinn, 300 Iterationen 1,011 Prozentpunkte, 1000 Iterationen kein Gewinn."""
    art, text = ev.verdict_wann_hilft([_zeile(100, 1.361, 1.361, 0, 3), _zeile(300, 1.217, 0.206, 2, 3), _zeile(1000, 0.0, 0.0, 0, 3)])
    assert art == "info"
    assert "300 Iterationen: Gewinn 1,011 Prozentpunkte" in text
    assert "Der Gewinn schwindet nicht gleichmäßig: Bei 100 Iterationen steht keiner, bei 300 wieder einer." in text
    assert text.endswith("Ab 1000 Iterationen bringt der Pool bis zur höchsten gerechneten Stufe (1000) im Mittel höchstens 0,01 Prozentpunkte; darüber ist nichts gerechnet.")
    assert "fertig" not in text and "nichts mehr" not in text
    # Gewinn auf der höchsten Stufe: nur die Lücke wird genannt, kein „ab“-Satz, Art success
    art, text = ev.verdict_wann_hilft([_zeile(100, 1.0, 1.0), _zeile(300, 1.0, 0.5)])
    assert art == "success" and "Der Gewinn schwindet nicht gleichmäßig: Bei 100 Iterationen steht keiner, bei 300 wieder einer." in text and "Ab " not in text


def test_wann_hilft_schwelle_ist_dieselbe_wie_im_pool_verdikt():
    assert ev.verdict_wann_hilft([_zeile(300, 1.01, 1.0)])[0] == "info"
    assert ev.verdict_wann_hilft([_zeile(300, 1.011, 1.0)])[0] == "success"


# ------------------------------------------------------------------------------------------------------------------ Experiment 4
def test_gleiche_iterationen_drei_zweige_und_der_rand_bei_zwei_standardfehlern():
    z = "(gepaart {d} ± 0,100 Prozentpunkte; ALNS allein vorn auf {a}, Pool vorn auf {p} von 20 Instanzen)"
    art, text = ev.verdict_gleiche_iterationen(0.1, 0.1, 8, 7, 20)
    assert art == "info" and text == "Nicht entschieden: Pool mit einem Drittel der Iterationen und ALNS allein sind nicht unterscheidbar " + z.format(d="0,100", a=8, p=7) + "."
    art, text = ev.verdict_gleiche_iterationen(0.5, 0.1, 15, 3, 20)
    assert art == "warning" and text == "ALNS allein ist vorn " + z.format(d="0,500", a=15, p=3) + "."
    art, text = ev.verdict_gleiche_iterationen(-0.5, 0.1, 3, 15, 20)
    assert art == "success" and text == "Der Pool mit einem Drittel der Iterationen ist vorn " + z.format(d="-0,500", a=3, p=15) + "."
    assert ev.verdict_gleiche_iterationen(0.199, 0.1, 1, 1, 2)[0] == "info" and ev.verdict_gleiche_iterationen(0.2, 0.1, 1, 1, 2)[0] == "warning"
    assert ev.verdict_gleiche_iterationen(-0.2, 0.1, 1, 1, 2)[0] == "success"


# ------------------------------------------------------------------------------------------------------------------ Experiment 5
def test_loeser_allein_alle_zweige():
    art, text = ev.verdict_loeser_allein("bewiesen", 4.26, 9916, None, 2.0)
    assert art == "info" and text == "Das Modell mit allen Routen bewies das Optimum in 4,3 s (9916 Spalten)."
    art, text = ev.verdict_loeser_allein("bewiesen", 4.26, 9916, 3.456, 5.0)
    assert art == "info" and text == "Das Modell mit allen Routen bewies das Optimum in 4,3 s (9916 Spalten); das Fluss-Modell lag nach 5 s bei 3,456 % über diesem Optimum."
    art, text = ev.verdict_loeser_allein("nicht bewiesen", None, 55079, None, 5.0)
    assert art == "warning" and text.startswith("Das Modell mit allen Routen (55079 Spalten) bewies das Optimum in 5 s nicht;")
    art, text = ev.verdict_loeser_allein("zu groß", None, None, None, 5.0)
    assert art == "warning" and text.startswith("Aufzählung nicht möglich")


# ------------------------------------------------------------------------------------------------------------------ Experiment 3
def test_woher_alle_zweige():
    assert ev.verdict_woher(0, 0, None) == ("warning", "Keine Auswahl vorhanden.")
    assert ev.verdict_woher(0, 5, 0.1) == ("info", "Die Auswahl ist die ALNS-Lösung: Alle gewählten Routen stehen in der Bestlösung.")
    art, text = ev.verdict_woher(2, 7, 0.123)
    assert art == "success" and text == "2 von 7 gewählten Routen stehen nicht in der ALNS-Bestlösung. Das bloße Umordnen der Routen brächte 0,123 Prozentpunkte."
    art, text = ev.verdict_woher(2, 7, None)
    assert text.endswith(f"nur für Routen bis {C.HK_LIVE_MAX} Kunden berechnet.")


# ------------------------------------------------------------------------------------------------------------------ Experiment 6
def test_arbeitsgrenze_alle_zweige():
    art, text = ev.verdict_arbeitsgrenze(0, False, None, False, 100.0)
    assert art == "warning" and text == "Ohne Warmstart lieferte der Löser bei Knotengrenze 0 keine Lösung, obwohl die Aufteilung der ALNS-Lösung im Pool steht."
    art, text = ev.verdict_arbeitsgrenze(1000, True, 99.0, True, 100.0)
    assert art == "success" and text == "Mit Warmstart liefert der Löser bei Knotengrenze 1000 den Wert 99,00 km, besser als die ALNS-Lösung (100,00 km); bewiesen optimal über diesem Pool."
    art, text = ev.verdict_arbeitsgrenze(0, True, 100.0, False, 100.0)
    assert art == "info" and text == "Mit Warmstart liefert der Löser bei Knotengrenze 0 den Wert 100,00 km, gleich dem Start (100,00 km): keine bessere Aufteilung gefunden; nicht bewiesen optimal."
    art, text = ev.verdict_arbeitsgrenze(10, False, 100.0, True, 100.0)
    assert art == "info" and text == "Ohne Warmstart liefert der Löser bei Knotengrenze 10 den Wert 100,00 km, nicht besser als die ALNS-Lösung (100,00 km); bewiesen optimal über diesem Pool."
    assert ev.verdict_arbeitsgrenze(10, False, 99.0, True, 100.0)[0] == "success"


def test_bestfolge_beide_zweige():
    art, text = ev.verdict_bestfolge(0.005, 0.01, 0.3, 4, 48, 15, 614)
    assert art == "info" and text == "Nur die Routen der Bestlösungsfolge bringen 0,005 ± 0,010 Prozentpunkte, das ist unter der Schwelle von 0,01 Prozentpunkten und von null nicht zu unterscheiden (Pool 15 statt 614 Routen; besser auf 4 von 48 Instanzen); mit allen gebauten Routen sind es 0,300."
    art, text = ev.verdict_bestfolge(0.060, 0.020, 0.3, 19, 48, 15, 614)
    assert text == "Nur die Routen der Bestlösungsfolge bringen 0,060 ± 0,020 Prozentpunkte (Pool 15 statt 614 Routen; besser auf 19 von 48 Instanzen), das sind 20 % des Gewinns mit allen gebauten Routen (0,300)."
    text = ev.verdict_bestfolge(0.03, 0.02, 0.3, 4, 48, 15, 614)[1]                                    # unter zwei Standardfehlern, über der Schwelle
    assert "von null nicht zu unterscheiden" in text and "Schwelle" not in text
    text = ev.verdict_bestfolge(0.01, 0.001, 0.3, 4, 48, 15, 614)[1]                                   # genau an der Schwelle, über zwei Standardfehlern
    assert "unter der Schwelle von 0,01 Prozentpunkten: praktisch kein Gewinn" in text and "nicht zu unterscheiden" not in text
