"""Permalink (Begrenzen, Einrasten), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler stehen in der Seitenleiste und in `SETTING_SPECS`; das aktive Preset ist zustandslos der, dessen Werte jedem Regler entsprechen."""

import random
from dataclasses import dataclass

import streamlit as st

import rpa_constants as C


def _to_bool(text):
    return str(text).strip().lower() in ("1", "true", "ja", "an")


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: object
    default: object
    lo: float | None = None
    hi: float | None = None
    choices: tuple | None = None


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "capacity_slider": SettingSpec("kap", int, C.DEFAULT_CAPACITY, C.CAPACITY_MIN, C.CAPACITY_MAX),
    "ballung_select": SettingSpec("ballung", int, 0, choices=C.BALLUNG_CHOICES),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "setting_select": SettingSpec("einst", str, C.DEFAULT_SETTING, choices=C.SETTING_NAMES),
    "iterations_select": SettingSpec("its", int, C.DEFAULT_ITERATIONS, choices=C.ITERATION_CHOICES),
    "run_seed_input": SettingSpec("lauf", int, C.LIVE_RUN_SEED_BASE, 0, C.SEED_MAX),
    "recording_radio": SettingSpec("aufz", str, "all", choices=C.RECORDINGS),
    "nodes_select": SettingSpec("knoten", int, C.DEFAULT_NODES, choices=C.NODE_CHOICES),
    "warm_toggle": SettingSpec("warm", _to_bool, True, choices=(False, True)),
    "solver_n_slider": SettingSpec("ln", int, C.SOLVER_DEFAULT_N, C.SOLVER_N_MIN, C.SOLVER_N_MAX),
    "solver_model_radio": SettingSpec("modell", str, "Aufzählung", choices=("Fluss", "Aufzählung")),
    "solver_start_toggle": SettingSpec("start", _to_bool, False, choices=(False, True)),
    "solver_budget_select": SettingSpec("zeit", float, 2.0, choices=C.SOLVER_BUDGET_CHOICES),
}
PRESET_KEYS = {
    "n": "n_slider", "capacity": "capacity_slider", "ballung": "ballung_select", "seed": "seed_input", "setting": "setting_select",
    "iterations": "iterations_select", "run_seed": "run_seed_input", "recording": "recording_radio", "nodes": "nodes_select", "warm": "warm_toggle",
    "solver_n": "solver_n_slider", "solver_model": "solver_model_radio", "solver_start": "solver_start_toggle", "solver_budget": "solver_budget_select",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp(spec, value):
    """Wert auf die Grenzen beziehungsweise die erlaubten Werte des Reglers bringen (Permalink): Zahlen begrenzen, Auswahlwerte einrasten."""
    if spec.choices is not None:
        if value in spec.choices:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool) and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in spec.choices):
            return min(spec.choices, key=lambda c: abs(c - value))
        return spec.default
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt beziehungsweise auf erlaubte Werte eingerastet."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            st.session_state[state_key] = clamp(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
