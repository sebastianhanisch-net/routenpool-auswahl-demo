"""Kopierte Bausteine: Prüfsumme gegen eine Änderung, Vergleich mit der `alns-demo` (wenn der Ordner daneben liegt) und die Zufallsquelle gegen die Vorlage.

Kopiert sind `rpa_tour.py`, `rpa_construction.py`, `rpa_repair.py` (wortgleich) und `rpa_destroy.py` (nur die Zeile `import alns_constants as C`
heißt `import rpa_constants as C`) aus der `alns-demo`; `rpa_rng.py` ist die Vorlage `tools/templates/rng_splitmix64_exact.py` des Website-Repos."""

import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROJEKTE = ROOT.parent
HASHES = {
    "rpa_tour.py": "b04bd9dc0977840f0e4d9a2e1397e43284242c0c854552a83c7b20a69bb34098",
    "rpa_construction.py": "66340b01a62df94733e3e04d3ec5d924f2e998206d49a736a592afd4076b6247",
    "rpa_repair.py": "9854e9fd554fcaf8acf5b59c681cac27de39e8e88bc96008ab22f2e3fde8b7d2",
    "rpa_destroy.py": "0e420679f0a07006b554efb554c8604cb577ef49262cefeb579540dc0664ebbe",
    "rpa_rng.py": "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f",
}
HERKUNFT = {"rpa_tour.py": "alns_tour.py", "rpa_construction.py": "alns_construction.py", "rpa_repair.py": "alns_repair.py", "rpa_destroy.py": "alns_destroy.py"}


def _text(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


@pytest.mark.parametrize("name", list(HASHES))
def test_kopie_ist_unveraendert(name):
    assert hashlib.sha256(_text(ROOT / name)).hexdigest() == HASHES[name], f"{name} wurde geändert: Kopien nur im Original ändern und neu kopieren"


@pytest.mark.parametrize("name", list(HERKUNFT))
def test_kopie_gleich_original_in_der_alns_demo(name):
    original = PROJEKTE / "alns-demo" / HERKUNFT[name]
    if not original.exists():
        pytest.skip("alns-demo liegt nicht neben dieser Demo")
    soll = _text(original).replace(b"import alns_constants as C", b"import rpa_constants as C")
    assert _text(ROOT / name) == soll


def test_zufallsquelle_gleich_der_vorlage():
    vorlage = PROJEKTE / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not vorlage.exists():
        pytest.skip("Website-Repo liegt nicht neben dieser Demo")
    assert _text(ROOT / "rpa_rng.py") == _text(vorlage)


def test_zufallsquelle_bekannte_werte_und_exakte_funktionen():
    import math

    import rpa_rng as R
    g = R.SplitMix64(0)
    assert g.next_u64() == 0xE220A8397B1DCDAF           # SplitMix64, Seed 0: bekannter erster Wert der Referenzimplementierung
    assert R.exact_log(1.0) == 0.0 and R.exact_cos(0.0) == 1.0
    for x in (0.1, 0.5, 2.0, 7.3):
        assert abs(R.exact_log(x) - math.log(x)) < 1e-15 * max(1.0, abs(math.log(x))) * 4
    for x in (0.1, 1.0, 3.0, 6.0):
        assert abs(R.exact_cos(x) - math.cos(x)) < 1e-15
