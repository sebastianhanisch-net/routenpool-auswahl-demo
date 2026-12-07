# Routenpool und Auswahl – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-routenpool-auswahl-demo.streamlit.app/)**

Stück der Linie **Matheuristiken** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“; Repo-Adresse (Organisation): `github.com/sebastianhanisch-net/routenpool-auswahl-demo`, App-Adresse (wird mit dem Deploy erreichbar): `sebastianhanisch-routenpool-auswahl-demo`.
Das Stück zeigt eine **Matheuristik** im engeren Sinn: Eine Metaheuristik (hier eine **ALNS**, Adaptive Large Neighborhood Search, Operatoren wie in der veröffentlichten [`alns-demo`](https://github.com/sebastian-hanisch/alns-demo)) sucht Touren für ein Tourenproblem mit Fahrzeugkapazität (CVRP, **erfundene Daten**),
alle dabei gebauten Touren kommen in einen **Pool**, und ein exakter Löser (`highspy`, HiGHS) wählt daraus die kürzeste Aufteilung aller Kunden aus (**Set-Partitioning**). Die Gegenseite ist der **Löser allein** auf demselben Problem, mit und ohne Start aus der ALNS-Lösung.
Anwendungsbeispiel: eine Tour-Disposition, die die Touren, die ein Suchverfahren ohnehin probiert hat, sammelt und prüfen lässt, ob sich daraus eine kürzere Aufteilung zusammensetzen lässt. Lernmaterial, keine Beratung.

## Warum dieses Problem

Eine ALNS behält nur ihre aktuelle und ihre beste Lösung; die Touren der übrigen angenommenen und der verworfenen Nachbarlösungen sind danach weg. Die Kernfrage: **Lohnt es sich, diese Touren in einen Pool zu legen und exakt auszuwählen, und wovon hängt es ab?**
Die Auswahl ist nicht schlechter als die beste ALNS-Lösung desselben Laufs, sofern der Löser bis zum Optimum über dem Pool läuft oder mit der ALNS-Lösung startet (Konstruktion: deren Touren stehen im Pool), und beweist nichts: Sie ist **nur über dem Pool optimal**, nicht über der Aufgabe.

## Befunde und Korrekturen gegenüber dem Plan

Der Plan (`PLAN-02`) stützte sich auf Vormessungen mit anderem Generator (NumPy-Zufall statt SplitMix64), anderen Instanzen und einer anderen Einstellung; im Bau wurde **alles neu gemessen**. Geänderte Aussagen zuerst; die Plan-Zahlen stehen als „Plan“ dabei und sind **nicht** im Bau gemessen.

1. **Die abgestimmte Einstellung ist eine andere, und sie überträgt sich nur teilweise.** Der Plan hatte „abgestimmt 2“ = 50 %; T0 0,3. Das Raster 4 × 4 auf 16 neuen Instanzen (anderer Zufall) ergab 35 %; T0 0,03, am Rand des Rasters (kleinstes T0); die Randprobe mit noch kleinerem T0 war schlechter, der Punkt liegt also in dieser Richtung nicht außerhalb. Auf den Messinstanzen liegt diese Einstellung bei 1000 Iterationen im Mittel aber **hinter** „V2-Wahl“ (35 %; T0 0,3): 0,221 gegen 0,150 % über dem Optimum (gepaarte Differenz 0,070 ± 0,038, knapp unter zwei Standardfehlern). Abstimmen auf 16 Instanzen überträgt sich also nur teilweise; B1, B3 und B4 stehen für alle drei Einstellungen.
2. **Der Gewinn bei n = 20 bis 28 ist kleiner und hängt an der Einstellung.** Bei 300 Iterationen mit „abgestimmt 2“ gepaart 0,142 ± 0,040 (Plan 0,278 ± 0,058); mit „V2-Wahl“ 0,322 ± 0,062; mit Standard 0,150 ± 0,036. Bei gleichem Zerstörungsanteil (35 %) baut die heißere ALNS („V2-Wahl“, T0 0,3 statt 0,03) mehr verschiedene Routen (Pool 432 statt 292) und die Auswahl findet bei 300 Iterationen mehr (0,322 statt 0,142); „Standard“ (20 %; T0 0,1) fügt sich in diese Reihenfolge nicht ein (177 Routen, 0,150).
3. **Nur die Routen der Bestlösungsfolge bringen praktisch nichts.** Gepaart 0,005 ± 0,002, besser auf 8 von 48 Instanzen (Plan: 0,038 ± 0,013, „kaum Gewinn, nicht keiner“). Das Wort „kaum“ ist damit zu stark für den Plan-Satz und nur noch als „praktisch kein Gewinn“ zu halten; auch die Routen aller angenommenen Lösungen bringen nur 0,008 ± 0,003. Der Gewinn kommt aus den verworfenen Nachbarlösungen.
4. **Gleiche Iterationszahl (Auswahl nach 300 gegen ALNS allein nach 1000 Iterationen; Faktor 3,3 in Iterationen, die Rechenzeit der Auswahl ist nicht mitgezählt):** n = 20 bis 28: Standard **ALNS allein vorn** (0,174 ± 0,061), „V2-Wahl“ und „abgestimmt 2“ nicht unterscheidbar (Betrag unter zwei Standardfehlern: −0,015 ± 0,040 beziehungsweise 0,049 ± 0,039, der Punktschätzer für „abgestimmt 2“ liegt bei der ALNS allein); der Plan hatte für „abgestimmt 2“ einen Punktschätzer für den Pool (−0,031 ± 0,025). Bei n = 40 und 60 liegt die ALNS allein klar vorn (siehe B3).
5. **ALNS mit 3000 Iterationen (3 Läufe):** 0,058 → 0,032 (0,026 ± 0,015, unter zwei Standardfehlern), besser auf 6 von 48 Instanzen (Plan 0,017 → 0,000 mit 8 von 48): Die Auswahl war in 6 von 144 Läufen besser, die ALNS ist also auch bei 3000 Iterationen nicht in jedem Lauf fertig.
6. **Umordnen erklärt wenig:** exakt umgeordnete ALNS-Bestlösung 0,406 gegen 0,412 (300 Iterationen); der Pool 0,269.
7. **Bei n = 40 und 60 ist der Gewinn der Auswahl kleiner als im Plan und hängt an der Einstellung.** 1000 Iterationen, 18 Instanzen, 3 Läufe: „abgestimmt 2“ 0,806 → 0,784, gepaart 0,022 ± 0,013, besser auf 4 von 18 Instanzen; „V2-Wahl“ 0,381 → 0,284, 0,096 ± 0,039, besser auf 8 von 18; Standard 0,060 ± 0,026, besser auf 7 von 18 (Plan, damalige Einstellung „abgestimmt 2“: 0,33 → 0,17; 0,153 ± 0,045; 13 von 18). Bei 300 Iterationen: „abgestimmt 2“ 0,041 ± 0,018 (9 von 18), „V2-Wahl“ 0,138 ± 0,046 (12 von 18) (Plan: 0,196 ± 0,056; 14 von 18). Die Bündelung bleibt: n = 60 mit Kapazität 60 liefert bei 1000 Iterationen mit „abgestimmt 2“ 67 % der Instanzgewinne (Standard 58 %, „V2-Wahl“ 85 %; Plan 74 %), und Kapazität 60 liefert mit n = 40 und n = 60 zusammen 98 % davon (bei „abgestimmt 2“), aber der Gewinn der Zelle n = 60, Kapazität 60 ist mit 0,032 ± 0,026 (2 von 8 Instanzen; Plan 0,255 ± 0,087, 6 von 8) nicht über zwei Standardfehlern.
8. **Gleiche Iterationszahl bei n = 40 und 60: die ALNS allein liegt vorn, bei allen drei Einstellungen.** Auswahl nach 300 gegen ALNS allein nach 1000 Iterationen (18 Instanzen, Bezug beste bekannte Lösung, Rechenzeit der Auswahl nicht mitgezählt): Standard 0,713 ± 0,245 (ALNS vorn auf 13, Pool vorn auf 4 Instanzen; Plan 0,628 ± 0,201), „V2-Wahl“ 0,579 ± 0,120 (14 gegen 2), „abgestimmt 2“ 0,691 ± 0,201 (15 gegen 2; Plan 0,155 ± 0,092, „nicht entschieden“ mit Punktschätzer gegen den Pool). Der Plan-Wortlaut „nicht entschieden, ALNS allein eher vorn“ ist damit zu „ALNS allein vorn“ geworden.
9. **Kleine Knotengrenze: Warmstart und Auswahl helfen seltener als im Plan.** Knotengrenze 0: kalt hatte 3 von 24 Auswahlen eine Lösung (Plan: 0 von 8 Pools) und keine war besser als die ALNS-Lösung; mit Warmstart war in 3 von 24 Auswahlen die Lösung besser als der Start (Plan: 3 von 8 Pools). Ab Knotengrenze 1 war die Auswahl in allen 24 kalt wie warm bewiesen optimal (Plan: 8 von 8 Pools), aber nur in 3 von 24 Auswahlen besser als die ALNS-Lösung (Plan: 5 von 8 Pools). Einheit hier: Auswahlen (8 Pools mal 3 Zufalls-Seeds des Lösers), nicht Pools; die Seeds des Lösers ändern hier nichts (jeder Pool gibt in allen drei Seeds denselben Wert), jede „3 von 24“ ist also ein einziger Pool, in Pools gezählt 1 von 8 (andere Instanzen als im Plan, nur 8 Pools). Wiederholbar bei fester Knotengrenze: 96 von 96 Paaren, wie im Plan.
10. **Löser allein: in der Größenordnung des Plans, und die Aufzählung bei n = 20 ist nicht immer „in Sekunden“.** Fluss-Modell ohne Start nach 10 s: 1,33 / 11,46 / 27,42 % bei n = 20 / 30 / 40 (Plan: 0,8 / 8,6 / 27,6 %; andere Instanzen, 4 je n, starke Streuung zwischen Instanzen und Zufalls-Seeds des Lösers, der Unterschied ist nicht belastbar); mit Start besser als der Start in 0 von 72 Läufen (Plan: 0 von 36). Aufzählung bei n = 20: eine der vier Instanzen hat 182993 Spalten (Plan: 14608 bis 55079), dort bewies der Löser ohne Start in 1 von 3 Läufen das Optimum, mit Start in 3 von 3; insgesamt ohne Start in 10 von 12 und mit Start in 12 von 12 Läufen, Zeit ohne Start 3,4 bis 124,8 s (Plan: 1,2 bis 11,0 s, alle bewiesen). Der Satz „löst das Optimum in Sekunden“ gilt für drei der vier Instanzen.
11. **Bei n = 40 und 60 liegt „V2-Wahl“ bei 1000 Iterationen vorn.** ALNS allein nach 1000 Iterationen: „V2-Wahl“ 0,381, „abgestimmt 2“ 0,806, Standard 1,007 (Lücke in % zur besten bekannten Lösung, also Untergrenzen; B4); die gepaarte Differenz zu „abgestimmt 2“ ist 0,425 ± 0,195, „abgestimmt 2“ und Standard sind nicht unterscheidbar (−0,201 ± 0,222). Ein Abstimmen getrennt nach Instanzgröße wurde nicht gemacht; die Voreinstellung der App („abgestimmt 2“) gilt für den Live-Bereich bis n = 28, die eingefrorenen Zellen zeigen alle drei Einstellungen.

## Modell

* **Aufgabe:** CVRP mit einem Depot in der Mitte eines 100 × 100-km-Gebiets, n Kunden (gleichverteilt oder zur Hälfte in fünf Gruppen), Bedarf 1 bis 9, Kapazität Q, euklidische Entfernungen. Der Zufall kommt aus SplitMix64 (`rpa_rng.py`, Kopie der Vorlage des Website-Repos; der Zufallsstrom ist auf jeder Plattform bitgleich, die ALNS-Läufe stimmen unter Linux in einer Stichprobe im Band 1e-6 überein); die Instanz zu einem Zufalls-Seed ist deshalb **nicht** dieselbe wie in der `alns-demo` und nicht dieselbe wie in den Vormessungen des Plans.
* **Route** = Kundenmenge S mit höchstens Q Bedarf und der kürzesten **bekannten** Reihenfolge c_S. **Pool** = Menge aller Routen, die eine ALNS beim Suchen gebaut hat. **Auswahl** = Set-Partitioning min Σ c_S x_S, jeder Kunde genau einmal, x_S ∈ {0, 1}; gelöst mit `highspy` 1.16.1 (`threads = 1`, `mip_rel_gap = 0`, `mip_abs_gap = 1e-9`, Knotengrenze 200000, Zeitgrenze nur als Notbremse). „Bewiesen optimal“ gilt nur bei Modellstatus Optimal.
* **Aufzeichnung** (Regler): nur Routen neuer Bestlösungen (`best`), Routen aller angenommenen Lösungen (`accepted`), Routen aller gebauten Lösungen (`all`); die Savings-Startlösung steht immer im Pool, und bei gleichem Lauf gilt best ⊆ accepted ⊆ all. Das Mitschreiben zieht keine Zufallszahl (`tests/test_algorithm.py`).
* **Lücke** = (Wert − Bezug) / Bezug in %. Bezug ist bei n = 20 bis 28 in den eingefrorenen Messungen das **bewiesene Optimum** (Aufzählung aller kapazitätsmöglichen Routen mit Fixieren nach reduzierten Kosten und Auswahl; live in der App wird das Optimum nur bis n = 16 bewiesen, darüber ist der Bezug die beste bekannte Lösung dieser Rechnung), bei n = 40 und 60 die **beste bekannte Lösung** (Minimum aller Werte der Instanz; kein Optimum, die Lücke ist eine Untergrenze).
* **Löser allein:** das Fluss-Modell (MTZ, kompakt) und die **Aufzählung** (alle kapazitätsmöglichen Routen als Spalten, Auswahl wie oben), je **ohne** und **mit** Start aus der ALNS-Lösung nach 300 Iterationen (`setSolution`); die Zeit der ALNS ist nicht aus der Zeitgrenze abgezogen. Beide Zeilen stehen getrennt.
* **Statistik:** je Instanz zuerst über die Läufe gemittelt, dann gepaarte Differenz über die Instanzen mit Standardfehler (SE); „nicht unterscheidbar“ heißt Betrag der Differenz unter zwei Standardfehlern (kein Nachweis der Gleichheit); ein Gewinn bis 0,01 Prozentpunkte gilt im Verdikt der App als „kein Gewinn“, die Zählung „besser auf x von y“ in den Tabellen nimmt dagegen jeden Gewinn über 1e-9.

Die Formeln stehen im 📐-Expander der App (Auswahl, Pool, Held-Karp, Fluss-Modell).

## Methodik

* **ALNS:** Zerstören mit Random, Worst, Shaw, SISR (vereinfachte String-Entfernung); Reparieren mit Greedy und Regret-2; Savings-Start; Metropolis-Annahme; adaptive Gewichte; Abkühlung auf 1 % der Starttemperatur nach der gewählten Iterationszahl. Drei **Einstellungen** (Zerstörungsanteil k, Starttemperatur T0 als Faktor der Startkosten): „Standard“ (20 %; 0,1, Voreinstellung der `alns-demo`), „V2-Wahl“ (35 %; 0,3, aus der Vormessung des Plans) und „abgestimmt 2“ (bester Punkt des Rasters unten).
* **Abstimmen und Messen getrennt:** Abstimmen auf 16 Instanzen (Instanz-Zufalls-Seeds 1100 bis 1115, Läufe 9200 bis 9202), Messen auf anderen Instanzen: n = 20/24/28 Menge A (2000 bis 2023) und Menge B (5000 bis 5023), n = 40/60 (7000 bis 7017), Löser allein (6000 bis 6011); Läufe 9100 bis 9104 (n ≤ 28; 3000 Iterationen nur 3 Läufe) beziehungsweise 9100 bis 9102.
* **Kriterien vor den Läufen festgelegt:** im Kopf von `tools/rpa_make_tables.py`. Die Tabellen entstehen dort (`tune`, `tune2`, `small`, `large`, `solver`, `nodes`, `build`), `--check` prüft sie und rechnet eine Stichprobe neu; der Nachtrag `large2` (Einstellung „V2-Wahl“ bei n = 40 und 60) wurde erst nach dem Lauf `small` beschlossen und steht nicht in diesen Kriterien; `tests/test_tables.py` rechnet dieselbe Stichprobe unter der Plattform der Tests neu.
* **Live** rechnet die App bis n = 28 mit drei Läufen (Zufalls-Seeds 9100 bis 9102); größere Instanzen zeigt sie nur als eingefrorene Zelle.

## Befunde (gemessen, keine Behauptungen)

Dieser Block wird von `rpa_tables.befunde_markdown()` aus `rpa_tables.json` erzeugt und von `tests/test_claims.py` wörtlich gegen diese Datei geprüft. Alle Tabellen: erfundene Daten, Python-Umsetzung, `highspy` 1.16.1 mit `threads = 1`, Zufalls-Seeds und Instanzzahlen wie angegeben; „Lücke“ ist in Prozent.

<!-- BEFUNDE:BEGIN -->
**Abstimmen** (16 Instanzen, bewiesene Optima, 3 Läufe; Maß = Mittel der Lücken in % bei 300 und 1000 Iterationen; fett: bester Punkt):

| k \ T0 | 0,03 | 0,1 | 0,3 | 1 |
|---|---|---|---|---|
| 20 % | 0,463 | 0,411 | 0,578 | 0,622 |
| 35 % | **0,103** | 0,188 | 0,219 | 0,271 |
| 50 % | 0,107 | 0,142 | 0,258 | 0,388 |
| 65 % | 0,519 | 0,447 | 0,708 | 0,780 |

Randprobe unterhalb des Rasters (dieselben Instanzen und Läufe): k = 35 %, T0 = 0,003: 0,421; k = 35 %, T0 = 0,01: 0,268; k = 50 %, T0 = 0,003: 0,353; k = 50 %, T0 = 0,01: 0,235.

**B1. Gewinn der Auswahl über alle gebauten Routen, n = 20/24/28** (48 Instanzen, bewiesene Optima, je 5 Läufe; 3000 Iterationen 3 Läufe). Lücke in % des Optimums, ALNS → mit Pool; Differenz gepaart (SE):

| Iterationen | Einstellung | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | besser in Läufen | Routen im Pool (Mittel) |
|---|---|---|---|---|---|---|
| 300 | Standard | 0,759 → 0,609 | 0,150 ± 0,036 | 33 von 48 | 54 von 240 | 177 |
| 300 | V2-Wahl | 0,458 → 0,136 | 0,322 ± 0,062 | 34 von 48 | 86 von 240 | 432 |
| 300 | abgestimmt 2 | 0,412 → 0,269 | 0,142 ± 0,040 | 25 von 48 | 46 von 240 | 292 |
| 1000 | Standard | 0,436 → 0,252 | 0,184 ± 0,050 | 24 von 48 | 47 von 240 | 375 |
| 1000 | V2-Wahl | 0,150 → 0,019 | 0,131 ± 0,037 | 23 von 48 | 47 von 240 | 922 |
| 1000 | abgestimmt 2 | 0,221 → 0,100 | 0,120 ± 0,030 | 18 von 48 | 34 von 240 | 553 |
| 3000 | abgestimmt 2 | 0,058 → 0,032 | 0,026 ± 0,015 | 6 von 48 | 6 von 144 | 910 |

* Menge A (24 Instanzen, abgestimmt 2, 300 Iterationen): 0,365 → 0,252, gepaart 0,113 ± 0,051.
* Menge B (24 Instanzen, abgestimmt 2, 300 Iterationen): 0,458 → 0,287, gepaart 0,171 ± 0,061.
* n = 20 (16 Instanzen, abgestimmt 2, 300 Iterationen): 0,260 → 0,173.
* n = 24 (16 Instanzen, abgestimmt 2, 300 Iterationen): 0,504 → 0,349.
* n = 28 (16 Instanzen, abgestimmt 2, 300 Iterationen): 0,472 → 0,285.
* Die fünf Läufe einer Instanz bewerten „Auswahl besser als ALNS“ auf 25 von 48 Instanzen verschieden (abgestimmt 2, 300 Iterationen).

**B2. Welche Routen in den Pool kommen** (48 Instanzen, abgestimmt 2):

| Iterationen | Aufzeichnung | Routen im Pool (Mittel) | Auswahl (Lücke %) | Gewinn gegen ALNS (SE) | besser auf Instanzen |
|---|---|---|---|---|---|
| 300 | nur Routen der Bestlösungsfolge | 14 | 0,406 | 0,005 ± 0,002 | 8 von 48 |
| 300 | Routen aller angenommenen Lösungen | 33 | 0,403 | 0,008 ± 0,003 | 11 von 48 |
| 300 | Routen aller gebauten Lösungen | 292 | 0,269 | 0,142 ± 0,040 | 25 von 48 |
| 300 | Kontrolle: ALNS-Bestlösung je Route exakt umgeordnet (Held-Karp), ohne Auswahl | - | 0,406 | 0,006 | - |
| 1000 | nur Routen der Bestlösungsfolge | 15 | 0,215 | 0,006 ± 0,004 | 3 von 48 |
| 1000 | Routen aller angenommenen Lösungen | 68 | 0,196 | 0,024 ± 0,011 | 11 von 48 |
| 1000 | Routen aller gebauten Lösungen | 553 | 0,100 | 0,120 ± 0,030 | 18 von 48 |
| 1000 | Kontrolle: ALNS-Bestlösung je Route exakt umgeordnet (Held-Karp), ohne Auswahl | - | 0,212 | 0,008 | - |

Herkunft (300 Iterationen, alle Routen): Die Auswahl wählt im Mittel 6,1 Routen, davon 0,7 nicht aus der ALNS-Bestlösung.

**B3. Gleiche Iterationszahl:** Auswahl nach 300 Iterationen gegen ALNS allein nach 1000 (Faktor 3,3 in Iterationen; die Rechenzeit der Auswahl ist nicht mitgezählt), gepaart über Instanzen, Lücke in %; negativ in der Differenz heißt Pool vorn:

| Instanzen | Einstellung | Auswahl nach 300 | ALNS nach 1000 | Differenz (SE) | ALNS vorn / Pool vorn (Instanzen) |
|---|---|---|---|---|---|
| n = 20 bis 28 (48) | Standard | 0,609 | 0,436 | 0,174 ± 0,061 | 30 / 7 |
| n = 20 bis 28 (48) | V2-Wahl | 0,136 | 0,150 | -0,015 ± 0,040 | 15 / 15 |
| n = 20 bis 28 (48) | abgestimmt 2 | 0,269 | 0,221 | 0,049 ± 0,039 | 16 / 10 |
| n = 40 und 60 (18) | Standard | 1,719 | 1,007 | 0,713 ± 0,245 | 13 / 4 |
| n = 40 und 60 (18) | V2-Wahl | 0,960 | 0,381 | 0,579 ± 0,120 | 14 / 2 |
| n = 40 und 60 (18) | abgestimmt 2 | 1,497 | 0,806 | 0,691 ± 0,201 | 15 / 2 |

**B4. Große Instanzen, n = 40 und 60** (18 Instanzen, je 3 Läufe, Bezug beste bekannte Lösung, also eine Untergrenze der Lücke):

| Iterationen | Einstellung | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | Routen im Pool (Mittel) |
|---|---|---|---|---|---|
| 300 | Standard | 1,765 → 1,719 | 0,045 ± 0,018 | 10 von 18 | 232 |
| 300 | V2-Wahl | 1,098 → 0,960 | 0,138 ± 0,046 | 12 von 18 | 519 |
| 300 | abgestimmt 2 | 1,538 → 1,497 | 0,041 ± 0,018 | 9 von 18 | 333 |
| 1000 | Standard | 1,007 → 0,947 | 0,060 ± 0,026 | 7 von 18 | 542 |
| 1000 | V2-Wahl | 0,381 → 0,284 | 0,096 ± 0,039 | 8 von 18 | 1346 |
| 1000 | abgestimmt 2 | 0,806 → 0,784 | 0,022 ± 0,013 | 4 von 18 | 677 |

Nach Zelle (abgestimmt 2, 1000 Iterationen; Anteil = Anteil der Zelle an der Summe der Instanzgewinne):

| Zelle | Instanzen | ALNS → + Pool | gepaart (SE) | besser auf Instanzen | Anteil am Gewinn |
|---|---|---|---|---|---|
| n = 60, Kapazität 60 | 8 | 0,776 → 0,744 | 0,032 ± 0,026 | 2 von 8 | 67 % |
| n = 40, Kapazität 60 | 4 | 0,609 → 0,579 | 0,030 ± 0,030 | 1 von 4 | 31 % |
| n = 60, Kapazität 120 | 4 | 1,414 → 1,412 | 0,002 ± 0,002 | 1 von 4 | 2 % |
| n = 40, Kapazität 120 | 2 | 0,101 → 0,101 | 0,000 ± 0,000 | 0 von 2 | 0 % |
| ohne n = 60, Kapazität 60 (300 Iterationen) | 10 | 1,619 → 1,602 | 0,017 ± 0,013 | 4 von 10 | - |
| ohne n = 60, Kapazität 60 (1000 Iterationen) | 10 | 0,829 → 0,817 | 0,013 ± 0,012 | 2 von 10 | - |
| nur Routen der Bestlösungsfolge (300 Iterationen) | 18 | 1,538 → 1,527 | 0,011 ± 0,008 | 3 von 18 | - |
| nur Routen der Bestlösungsfolge (1000 Iterationen) | 18 | 0,806 → 0,789 | 0,016 ± 0,010 | 3 von 18 | - |

Referenzlauf mit 3000 Iterationen in der Zelle n = 60, Kapazität 60 (ein Lauf je Instanz): ALNS 0,302 → mit Pool 0,288 (Lücke zur besten bekannten Lösung).

**B5. Auswahl bei kleiner Knotengrenze** (8 Pools mit n = 40 und 60, abgestimmt 2, 1000 Iterationen, erster Lauf; je Zeile 3 Zufalls-Seeds des Lösers, also 24 Auswahlen je Spalte). Ergebnis je Spalte: mit Lösung / besser als die ALNS-Lösung / bewiesen optimal:

| Knotengrenze | kalt | mit Warmstart | Knoten im Mittel (kalt) |
|---|---|---|---|
| 0 | 3 / 0 / 3 von 24 | 24 / 3 / 3 von 24 | 0,0 |
| 1 | 24 / 3 / 24 von 24 | 24 / 3 / 24 von 24 | 0,8 |
| 10 | 24 / 3 / 24 von 24 | 24 / 3 / 24 von 24 | 0,8 |
| 100 | 24 / 3 / 24 von 24 | 24 / 3 / 24 von 24 | 0,8 |
| 1000 | 24 / 3 / 24 von 24 | 24 / 3 / 24 von 24 | 0,8 |
| 200000 | 24 / 3 / 24 von 24 | 24 / 3 / 24 von 24 | 0,8 |

Pools mit 24 bis 1252 Routen. Wiederholbarkeit: derselbe Aufruf (Knotengrenze, gleicher Zufalls-Seed, `threads = 1`) gab in 96 von 96 Wiederholungspaaren Wert, Knoten, Iterationen und Status gleich.

**B6. Der Löser allein** (12 Instanzen, je 4 mit n = 20, 30, 40; je 3 Zufalls-Seeds des Lösers; Fluss-Modell; Lücke in % zum Bezug = bewiesenes Optimum bei n = 20 (bei 1 von 4 Instanzen nicht in allen Aufzählungsläufen bewiesen: dort beste bekannte Lösung), sonst beste bekannte Lösung; Mittel je Instanz, dann über Instanzen). Start = ALNS-Lösung nach 300 Iterationen, deren Zeit nicht abgezogen ist:

| n | Zeitgrenze | ohne Start | ohne Lösung | mit Start | ALNS 1000 Iterationen | ALNS 1000 + Auswahl |
|---|---|---|---|---|---|---|
| 20 | 5 s | 2,99 | 0 von 12 | 0,00 (0 von 12 ohne Lösung) | 0,00 | 0,00 |
| 20 | 10 s | 1,33 | 0 von 12 | 0,00 (0 von 12 ohne Lösung) | 0,00 | 0,00 |
| 30 | 5 s | 14,94 | 0 von 12 | 0,13 (0 von 12 ohne Lösung) | 0,05 | 0,05 |
| 30 | 10 s | 11,46 | 0 von 12 | 0,13 (0 von 12 ohne Lösung) | 0,05 | 0,05 |
| 40 | 5 s | 51,21 | 0 von 12 | 0,29 (0 von 12 ohne Lösung) | 0,13 | 0,13 |
| 40 | 10 s | 27,42 | 0 von 12 | 0,29 (0 von 12 ohne Lösung) | 0,13 | 0,13 |

Mit Start war das Fluss-Modell in 0 von 72 Läufen besser als sein Start (nie schlechter folgt aus der Konstruktion).
Aufzählung bei n = 20 (21847 bis 182993 Spalten): bewiesenes Optimum in 10 von 12 Läufen ohne Start und in 12 von 12 mit Start; Zeit ohne Start 3,4 bis 124,8 s, mit Start 2,1 bis 58,7 s (Größenordnung, Rechner unter Last).
<!-- BEFUNDE:END -->

## Ehrliche Grenzen

* **Der Gegner ist eine einfache ALNS.** Python-Umsetzung mit den Operatoren der `alns-demo`, auf 16 Instanzen mit einem 4 × 4-Raster abgestimmt (und die Abstimmung überträgt sich nur teilweise, siehe oben). Gegen einen starken Metaheuristik-Standard (HGS-CVRP) und gegen ILS-RVND-SP (Pool plus Set-Partitioning aus der Literatur) wurde **nicht** gemessen: „der Pool schlägt die Metaheuristik“ steht hier nirgends und gilt nicht.
* **Der Gewinn hängt an Einstellung, Iterationszahl, Aufzeichnung und Instanzgruppe.** Bei fertiger ALNS ist er klein (3000 Iterationen: 0,026 ± 0,015), bei n = 40 und 60 klein, je nach Einstellung verschieden und bei 1000 Iterationen zu rund zwei Dritteln in einer Zelle gebündelt (abgestimmt 2; Standard 58 %, „V2-Wahl“ 85 %; B4), und die fünf Läufe einer Instanz bewerten „Auswahl besser als ALNS“ oft verschieden (B1): ein Einzellauf sagt über eine Instanz wenig.
* **Die Auswahl ist nur über dem Pool optimal.** Fehlt eine Route der optimalen Aufteilung im Pool, liegt sie über dem Optimum (Handbeispiel in `tests/test_handbeispiel.py`: 42 gegen 40). „Nicht schlechter als die ALNS-Lösung“ (wenn der Löser bis zum Optimum über dem Pool läuft oder mit der ALNS-Lösung startet) und „nie unter dem Optimum“ folgen aus der Konstruktion und sind kein Befund; Befund ist, **wie viel** die Auswahl besser ist.
* **Bezug bei n = 40 und 60:** beste bekannte Lösung statt Optimum, die Lücken sind also Untergrenzen. Die Aufzählung aller Routen war bei Kapazität 20 und 25 bis n = 28 möglich (bis 843764 Spalten); bei größerer Kapazität wächst die Zahl der Routen stark, und darüber (n = 40 und 60) ist kein Optimum bekannt.
* **„Löser allein“ ist ein Modell ohne problemspezifische Schnitte (die eigenen Schnitte von HiGHS laufen) und ohne Feinabstimmung** (Fluss-Modell nach Miller-Tucker-Zemlin, `highspy` mit Standardoptionen bis auf `mip_rel_gap = 0`, `mip_abs_gap = 1e-9`, `threads = 1`, gesetztem Zufalls-Seed und Zeitgrenze), und sein Ergebnis hängt stark am Zufalls-Seed des Lösers und an der Instanz (B6). Auch die Aufzählung aller Routen bewies bei n = 20 nicht in jedem Lauf das Optimum (B6). Die Aussagen gelten für dieses Modell, diese Zeitgrenzen und diese Instanzen, nicht für Löser allgemein.
* **Zeiten sind kein Befund.** Rechner unter Last, Python; Zeitgrenzen des Lösers stehen nur als Beschreibung der Rechnung. Die Arbeitsgrenze der Auswahl ist die Knotengrenze: Mit fester Knotengrenze, festem Zufalls-Seed und `threads = 1` ist ein Einzelaufruf wiederholbar (B5), Zeitgrenzen sind es nicht. Kein Test prüft eine Laufzeitschwelle.
* **`highspy` 1.16.1, `threads = 1`.** Andere Fassungen, andere Thread-Zahlen oder andere Einstellungen können andere Knotenzahlen und Zeiten liefern; Auswahlwerte bei bewiesenem Optimum gelten unabhängig davon.
* **Tabellen unter Windows erzeugt.** Die Linux-CI rechnet eine Stichprobe neu (`tests/test_tables.py`, Band 1e-6); ob die ALNS-Läufe und die Löser-Läufe unter Linux bitgleich sind, ist hier nicht geprüft (die Übereinstimmung im Band ist ein Hinweis, keine Bitgleichheit).
* **Erfundene Daten.** Depot in der Mitte, Kunden gleichverteilt oder zur Hälfte in fünf Gruppen, Bedarf 1 bis 9; für echte Netze ist das eine Lernumgebung, keine Entscheidungsgrundlage.

## Tests

Zum Stand der Textprüfung 339 Tests (pytest, `OMP_NUM_THREADS=1`; Zahl der gesammelten Tests), geordnet nach dem, was sie belegen:

* **Handbeispiel** (`tests/test_handbeispiel.py`, Vorlage `handbeispiele_02.py` des Plans): 6 Kunden, Kapazität 3, 41 Spalten, 166 Aufteilungen (zwei Zählwege), Optimum 40; vier Lösungen, Pools mit 9, 7 und 6 Routen, Auswahlen 42, 44, 44; Sättigung, Warmstart, Knotengrenze, Wiederholbarkeit, Umordnen. Jeder Wert von Hand nachgerechnet.
* **Orakel** (`tests/test_oracle_routenpool_auswahl.py`): Optimum durch Aufzählung aller Aufteilungen, Teilmengen-DP, `scipy.optimize.milp` und das Fluss-Modell auf Zufallsinstanzen (4 bis 7 Kunden); Held-Karp gegen alle Reihenfolgen. Im Test laufen 40 Instanzen je Orakel (`RPA_ORACLE_N`); im Bauprotokoll liefen einmalig 250 Instanzen ohne Abweichung.
* **Eigenschaften** (`tests/test_algorithm.py`): Pool verschachtelt, Bestwert fällt nie, Wiederholbarkeit, Mitschreiben zieht keinen Zufall, Auswahl nie über der ALNS-Lösung und nie unter dem Optimum, Zufallsquelle.
* **Randfälle** (`tests/test_edge_cases.py`): ein Kunde, Kapazität über dem Gesamtbedarf, Bedarf gleich Kapazität, Pool nur aus der Startlösung, unzulässiger Pool, Knotengrenze 0 und 1, zwei Reihenfolgen derselben Menge.
* **Verdikte** (`tests/test_verdicts.py`): je Zweig ein handgesetzter Wert, jede Schwelle an ihrem Rand, jede Zahl im Text.
* **Tabellen und Aussagen** (`tests/test_tables.py`, `tests/test_claims.py`): Kennzahlen an Mini-Datensätzen, Aufbau und innere Widerspruchsfreiheit von `rpa_tables.json`, Neu-Rechnen einer Stichprobe; der Befunde-Block der README ist die Ausgabe von `rpa_tables.befunde_markdown()`; jede andere Zahl der README steht in den Tabellen, im Code oder in der Liste der Plan-Zahlen (die Zuordnung zur richtigen Größe prüft der Test nicht).
* **Kopien und Löser** (`tests/test_kopien.py`, `tests/test_solver.py`): Prüfsummen der kopierten Bausteine und Vergleich mit der `alns-demo`, Zufallsquelle gegen die Vorlage, `Highs` nur in `rpa_solver.make_highs`, Optionen, Wiederholbarkeit.
* **Oberfläche** (`tests/test_app.py`, `tests/test_layout.py`, `tests/test_presets.py`, `tests/test_footer.py`): AppTest für Voreinstellung, jedes Preset, jeden Knopf und jeden Regler an den Rändern; jedes Preset zeigt, was sein Name sagt (gerechnet), darunter ein Fall ohne Effekt; Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.
* **Laufzeit-Importe** (`tests/test_runtime_imports.py`) und `modul_frisch` (`tests/test_modul_frisch.py`).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets, Rohdaten der Messläufe |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: ein Lauf, Kernfrage, sechs Experimente, Grenzen, Formeln |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu (Streamlit Cloud) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (`highspy` fest auf 1.16.1), dazu pytest und scipy (nur Orakel) |
| `rpa_constants.py` | Instanzfamilie, ALNS-Parameter, drei Einstellungen, Regler-Grenzen, Presets |
| `rpa_scenario.py`, `rpa_stream.py`, `rpa_rng.py` | Instanzen; Zufallsquelle (SplitMix64, Kopie der Vorlage) mit numpy-ähnlichen Aufrufen |
| `rpa_tour.py`, `rpa_construction.py`, `rpa_destroy.py`, `rpa_repair.py` | Kopien aus der `alns-demo` (Tour-Kosten, Savings, Zerstören, Reparieren); Prüfsummen in `tests/test_kopien.py` |
| `rpa_alns.py` | ALNS-Lauf mit drei mitgeschriebenen Pools |
| `rpa_pool.py` | Pool: Kundenmenge als Bitmaske, kürzeste bekannte Reihenfolge, Spalten |
| `rpa_solver.py` | alle `highspy`-Aufrufe (Auswahl, Optionen, Warmstart, Knotengrenze) |
| `rpa_exact.py` | Held-Karp, Aufzählung aller Routen, bewiesenes Optimum, Teilmengen-DP als Gegenprobe |
| `rpa_flow.py` | Fluss-Modell (MTZ) und Aufzählungsmodell als „Löser allein“ |
| `rpa_evaluation.py` | Live-Rechnungen und die Verdikte als reine Funktionen |
| `rpa_tables.py`, `rpa_tables.json` | eingefrorene Messtabellen und ihre Kennzahlen |
| `rpa_presets.py`, `rpa_layout.py`, `rpa_visualization.py` | Permalink und Presets, fester Kopf, Plotly-Abbildungen |
| `tools/rpa_make_tables.py` | Erzeuger der Tabellen (Kriterien im Kopf), `--check` |
| `tests/` | Handbeispiel, Orakel, Eigenschaften, Randfälle, Verdikte, Tabellen, Aussagen der README, Kopien, Löser, Presets, Layout, AppTest, Footer |

## Bewusst nicht umgesetzt

* **Kein starker Metaheuristik-Gegner** (HGS-CVRP) und kein ILS-RVND-SP: Der Gegner ist die ALNS der Demo; „der Pool schlägt die Metaheuristik“ steht nirgends.
* **Keine Spaltenerzeugung** und keine Pool-Kürzung (Routen mit Gewicht): der Pool ist, was die ALNS gebaut hat.
* **n über 60** und Optima jenseits n = 28 (die Aufzählung wird zu groß): nicht gemessen.
* **Kein Rückruf** (`cbMipImprovingSolution`) und keine Zeitgrenzen als Messgröße: Arbeitsgrenze der Auswahl ist die Knotengrenze.
* **Keine Cloud- und Linux-Zeiten:** Zeiten stehen nirgends als Befund; die Linux-CI prüft die Zahlen als Band.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Neu messen (Stunden, ein Rechenprozess, `OMP_NUM_THREADS=1`): `python tools/rpa_make_tables.py tune|tune2|small|large|large2|solver|nodes|build`, dann `--check`.

Gebaut mit Streamlit, Plotly, NumPy und `highspy`.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Matheuristiken: Löser als Baustein erklärt](https://sebastianhanisch.net/konzepte-matheuristiken.html).
