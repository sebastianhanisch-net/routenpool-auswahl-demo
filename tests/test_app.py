"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_select_slider_und_zahlenfelder_an_den_grenzen():
    for index, label in enumerate(s.label for s in _fresh_app().select_slider):
        for pos in ("erste", "letzte"):
            at = _fresh_app()
            regler = at.select_slider[index]
            regler.set_value(regler.options[0] if pos == "erste" else regler.options[-1]).run(timeout=TIMEOUT)
            assert not at.exception, (label, pos, [str(e) for e in at.exception])
    for index, label in enumerate(s.label for s in _fresh_app().number_input):
        for edge in ("min", "max"):
            at = _fresh_app()
            feld = at.number_input[index]
            feld.set_value(int(feld.min if edge == "min" else feld.max)).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_auswahlregler_radio_und_toggle_wechseln_ohne_fehler():
    at = _fresh_app()
    for radio in at.radio:
        for option in radio.options:
            at.radio(key=radio.key).set_value(option).run(timeout=TIMEOUT)
            assert not at.exception, (radio.label, option, [str(e) for e in at.exception])
    for toggle in at.toggle:
        at.toggle(key=toggle.key).set_value(not toggle.value).run(timeout=TIMEOUT)
        assert not at.exception, (toggle.label, [str(e) for e in at.exception])


def test_voreinstellung_zeigt_kennzahlen_verdikt_und_alle_abschnitte():
    at = _fresh_app()
    assert len(at.metric) == 4 and all(m.value for m in at.metric)
    ueberschriften = [m.value for m in at.markdown if m.value.startswith("##")]
    assert any("Ein Lauf" in u for u in ueberschriften) and any("Kernfrage" in u for u in ueberschriften)
    assert [e.label for e in at.expander] == ["So funktioniert Pool + Auswahl", "📐 Mathematische Formulierung"]
    assert at.expander[0].proto.expanded and not at.expander[-1].proto.expanded
    assert [h.value for h in at.subheader][-1].startswith("🚧")


def test_n_ueber_der_live_grenze_rechnet_nicht_live_und_zeigt_die_eingefrorene_zelle():
    at = _fresh_app()
    at.sidebar.slider(key="n_slider").set_value(60).run(timeout=TIMEOUT)
    at.sidebar.slider(key="capacity_slider").set_value(60).run(timeout=TIMEOUT)
    assert not at.exception
    assert not at.metric and any("nicht live" in i.value for i in at.info)


def test_app_ruft_modul_frisch_vor_und_nach_den_hilfsimporten():
    quelle = open(APP_PATH, encoding="utf-8").read()
    aufrufe = [i for i in range(len(quelle)) if quelle.startswith("modul_frisch.aktualisieren(__file__)", i)]
    assert len(aufrufe) == 2
    erster_hilfsimport = quelle.index("import rpa_constants as C")
    assert aufrufe[0] < erster_hilfsimport < aufrufe[1]


def test_eingefrorene_texte_der_voreinstellung_nennen_die_zahlen_der_tabellen():
    """Die Zahlen in den eingefrorenen Abschnitten stammen aus `rpa_tables.json`: hier gegen die Kennzahlen der Tabellen nachgerechnet, nicht gegen Text."""
    import rpa_constants as C
    import rpa_tables as TB

    at = _fresh_app()
    text = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [i.value for i in at.info] + [s.value for s in at.success])
    small = TB.small_records()
    tuned = C.DEFAULT_SETTING
    p_all = TB.paired(small, tuned, 300, "all")
    p_best = TB.paired(small, tuned, 300, "best")
    p_hk = TB.paired(small, tuned, 300, "all", upper="hk")
    assert f"Nur umordnen (Held-Karp je Tour) bringt {TB.de(p_all['alns'] - p_hk['alns'])} Pp." in text
    assert f"mit allen gebauten {TB.de(p_all['sp'])} % ({TB.de(p_all['pool'], 0)} Touren)" in text
    assert f"Nur die Routen der Bestlösungsfolge bringen {TB.de(p_best['diff'])} ± {TB.de(p_best['se'])} Prozentpunkte" in text
    for setting in C.SETTING_NAMES:
        g = TB.same_iterations(small, setting)
        assert f"{TB.de(g['diff'])} ± {TB.de(g['se'])}" in text
    large = TB.large_records()
    for setting in TB.large_settings():
        g = TB.same_iterations(large, setting)
        assert f"gepaart {TB.de(g['diff'])} ± {TB.de(g['se'])} Prozentpunkte" in "\n".join(
            "|".join(str(v) for v in row) for df in at.dataframe for row in df.value.values.tolist())
