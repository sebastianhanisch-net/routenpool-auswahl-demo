"""Plotly-Figuren: Karten der Touren, Verlauf der ALNS, Balken für Lücken. Alle Achsen fest (`fixedrange`), Beschriftungen als Annotationen.

Die Zeilenzahl der Karte folgt dem Gebiet (100 x 100 km, Depot in der Mitte); Rand über zwei unsichtbare Eckpunkte, `scaleanchor` nur mit `autorange`."""

import plotly.graph_objects as go

import rpa_constants as C
from rpa_pool import route_mask

PALETTE = ("#4c78a8", "#f58518", "#54a24b", "#b279a2", "#9d755d", "#72b7b2", "#e45756", "#eeca3b", "#bab0ac", "#ff9da6")


def build_routes_map(inst, routes, new_masks=None, title=""):
    """Karte mit dem Depot und den Touren (Kundenfolge je Route). Routen, deren Kundenmenge in `new_masks` steht, sind rot und dicker."""
    xy = inst.xy
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, C.AREA], y=[0, C.AREA], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    for i, route in enumerate(routes):
        path = [0] + [int(c) for c in route] + [0]
        is_new = new_masks is not None and route_mask(route) in new_masks
        fig.add_trace(go.Scatter(
            x=[xy[p, 0] for p in path], y=[xy[p, 1] for p in path], mode="lines+markers", showlegend=False,
            line=dict(color=C.COLOR_NEW if is_new else PALETTE[i % len(PALETTE)], width=4 if is_new else 2), marker=dict(size=6),
            hovertext=[f"Kunde {p}" if p else "Depot" for p in path], hoverinfo="text",
        ))
    fig.add_trace(go.Scatter(x=[xy[0, 0]], y=[xy[0, 1]], mode="markers", marker=dict(symbol="square", size=11, color="black"), showlegend=False, hoverinfo="skip"))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)), height=380, margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(fixedrange=True, showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(fixedrange=True, showgrid=False, zeroline=False, showticklabels=False, scaleanchor="x", scaleratio=1, autorange="reversed"),
    )
    return fig


def build_history(histories, labels=None):
    """Bestwert über die Iterationen: je Lauf eine Linie."""
    fig = go.Figure()
    for i, h in enumerate(histories):
        fig.add_trace(go.Scatter(x=list(range(len(h))), y=[round(float(v), 3) for v in h], mode="lines", name=(labels[i] if labels else f"Lauf {i + 1}"),
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=2)))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(title="Iteration", fixedrange=True), yaxis=dict(title="Bestwert in km", fixedrange=True),
                      legend=dict(orientation="h", y=1.15))
    return fig


def build_bars(categories, series, ytitle, height=320, text_digits=3):
    """Gruppierte Balken. `series`: Liste von (Name, Werte, Farbe); Werte stehen als Beschriftung (Dezimalkomma) über den Balken."""
    fig = go.Figure()
    for name, values, color in series:
        fig.add_trace(go.Bar(
            x=list(categories), y=[None if v is None else round(float(v), 4) for v in values], name=name, marker_color=color,
            text=["" if v is None else f"{v:.{text_digits}f}".replace(".", ",") for v in values], textposition="outside", cliponaxis=False,
        ))
    top = max([v for _, values, _ in series for v in values if v is not None] + [0.0])
    fig.update_layout(barmode="group", height=height, margin=dict(l=10, r=10, t=30, b=10), xaxis=dict(fixedrange=True),
                      yaxis=dict(title=ytitle, fixedrange=True, range=[0, top * 1.25 if top > 0 else 1]), legend=dict(orientation="h", y=1.15))
    return fig
