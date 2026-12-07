"""Presets: Vollständigkeit, gültige Werte, Standard-Preset gleich Standardeinstellung, Hilfetexte; Permalink-Begrenzen und -Einrasten."""

import pytest

import rpa_constants as C
import rpa_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name], name


def test_preset_values_are_inside_the_slider_bounds_or_choices():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec = P.SETTING_SPECS[state_key]
            value = preset[key]
            if spec.choices is not None:
                assert value in spec.choices, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_default_preset_equals_the_default_settings():
    """Das erste Preset ist die Voreinstellung (beim Start ist es hervorgehoben): jeder Regler steht auf seinem Standardwert."""
    erstes = next(iter(C.PRESETS.values()))
    for key, state_key in P.PRESET_KEYS.items():
        assert erstes[key] == P.SETTING_SPECS[state_key].default, key


def test_every_preset_instance_is_live_computable_except_the_frozen_one():
    for name, preset in C.PRESETS.items():
        assert (preset["n"] <= C.LIVE_N_MAX) == ("eingefroren" not in name), name


def test_default_setting_is_one_of_the_three_settings():
    assert set(C.SETTINGS) == {"Standard", "V2-Wahl", "abgestimmt 2"} and C.DEFAULT_SETTING in C.SETTINGS
    assert C.SETTINGS["Standard"] == {"k_percent": 20, "t0_factor": 0.1}          # Voreinstellung der alns-demo


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_clamp_haelt_jeden_wert_im_erlaubten_bereich(state_key):
    spec = P.SETTING_SPECS[state_key]
    if spec.choices is not None:
        assert P.clamp(spec, spec.choices[0]) == spec.choices[0]
        if all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in spec.choices):
            assert P.clamp(spec, max(spec.choices) + 10 ** 6) == max(spec.choices)
            assert P.clamp(spec, min(spec.choices) - 10 ** 6) == min(spec.choices)
        else:
            assert P.clamp(spec, "gibt es nicht") == spec.default
    else:
        assert P.clamp(spec, spec.hi + 10 ** 6) == spec.hi and P.clamp(spec, spec.lo - 10 ** 6) == spec.lo
    assert P.clamp(spec, spec.default) == spec.default


def test_clamp_rastet_auf_den_naechsten_erlaubten_wert_ein():
    assert P.clamp(P.SETTING_SPECS["iterations_select"], 400) == 300
    assert P.clamp(P.SETTING_SPECS["nodes_select"], 50) in (10, 100)
    assert P.clamp(P.SETTING_SPECS["warm_toggle"], True) is True


def test_bool_aus_der_adresszeile():
    caster = P.SETTING_SPECS["warm_toggle"].caster
    assert [caster(x) for x in ("1", "true", "ja", "0", "False", "nein")] == [True, True, True, False, False, False]


# ------------------------------------------------------------------------------------------------------------------ was der Name sagt (gerechnet)
def _laeufe(name):
    import rpa_evaluation as ev
    p = C.PRESETS[name]
    spec = ev.InstanceSpec(p["n"], p["capacity"], p["ballung"], p["seed"])
    runs = [ev.run_once(spec, p["setting"], p["iterations"], p["run_seed"] + i) for i in range(C.LIVE_RUNS)]
    return ev, spec, runs, ev.reference_for(spec, runs)[0]


def _gewinn_pp(ev, run, ref, mode):
    return ev.gap_percent(run["alns"], ref) - ev.gap_percent(run["modes"][mode]["sp"], ref)


def test_preset_unfertige_alns_zeigt_einen_gewinn_im_ersten_lauf():
    ev, _, runs, ref = _laeufe("Unfertige ALNS, n = 28")
    assert _gewinn_pp(ev, runs[0], ref, "all") > C.GAP_THRESHOLD


def test_preset_fertige_alns_zeigt_in_allen_drei_laeufen_keinen_gewinn():
    ev, _, runs, ref = _laeufe("ALNS mit 1000 Iterationen, n = 28 (Fall ohne Effekt)")
    assert all(_gewinn_pp(ev, r, ref, "all") <= C.GAP_THRESHOLD for r in runs)
    assert C.PRESETS["ALNS mit 1000 Iterationen, n = 28 (Fall ohne Effekt)"]["iterations"] > C.PRESETS["Unfertige ALNS, n = 28"]["iterations"]
    assert {k: v for k, v in C.PRESETS["ALNS mit 1000 Iterationen, n = 28 (Fall ohne Effekt)"].items() if k != "iterations"} == {k: v for k, v in C.PRESETS["Unfertige ALNS, n = 28"].items() if k != "iterations"}


def test_preset_nur_bestloesungs_routen_hat_keinen_gewinn_obwohl_der_volle_pool_einen_hat():
    ev, _, runs, ref = _laeufe("Nur Bestlösungs-Routen")
    assert C.PRESETS["Nur Bestlösungs-Routen"]["recording"] == "best"
    assert _gewinn_pp(ev, runs[0], ref, "best") <= C.GAP_THRESHOLD < _gewinn_pp(ev, runs[0], ref, "all")


def test_preset_kleine_arbeitsgrenze_kalt_keine_loesung_warm_immer_eine():
    ev, spec, runs, _ = _laeufe("Kleine Arbeitsgrenze ohne Warmstart")
    p = C.PRESETS["Kleine Arbeitsgrenze ohne Warmstart"]
    assert p["nodes"] == 0 and p["warm"] is False
    assert ev.limited_selection(runs[0], spec, 0, False)["obj"] is None
    warm = ev.limited_selection(runs[0], spec, 0, True)["obj"]
    assert warm is not None and warm <= runs[0]["alns"] + 1e-7


def test_preset_loeser_allein_und_eingefroren():
    p = C.PRESETS["Löser allein, n = 12"]
    assert p["solver_model"] == "Fluss" and C.SOLVER_N_MIN <= p["solver_n"] <= C.SOLVER_N_MAX
    assert C.PRESETS["Unfertige ALNS, n = 60, Kapazität 60 (eingefroren)"]["n"] > C.LIVE_N_MAX
    assert (60, 60) in {(r["n"], r["cap"]) for r in __import__("rpa_tables").load()["large"]}
