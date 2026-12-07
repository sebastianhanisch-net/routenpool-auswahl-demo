"""Zufallsstrom auf SplitMix64 mit der Schnittstelle, die die kopierten ALNS-Bausteine von `numpy.random.Generator` erwarten.

Die Bausteine `rpa_destroy.py` und `rpa_repair.py` (Kopien aus `alns-demo`) rufen `rng.random()`, `rng.integers`, `rng.choice` und
`rng.permutation` auf. Statt `numpy.random.default_rng` (dessen Strom sich zwischen Versionen ändern darf) liefert dieser Strom dieselben
Aufrufe auf `rpa_rng.SplitMix64`: gleicher Zufalls-Seed, gleiche Folge, auf jeder Plattform und Python-Version. Nur die hier benutzten
Formen sind umgesetzt; `choice` mit `p=` wählt nach der kumulierten Verteilung (eine Zufallszahl), `choice(..., replace=False)` mischt
teilweise (Fisher-Yates) und gibt die ersten `size` Elemente zurück."""

import numpy as np

import rpa_rng


class Stream(rpa_rng.SplitMix64):
    """SplitMix64 mit numpy-ähnlichen Aufrufen (`random`, `integers`, `normal`, `choice`, `permutation`)."""

    def random(self, size=None):
        """Gleichverteilt in [0, 1): ein Wert oder (mit `size`) ein Array dieser Form."""
        if size is None:
            return super().random()
        shape = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        count = int(np.prod(shape)) if shape else 1
        return np.array([super(Stream, self).random() for _ in range(count)], dtype=float).reshape(shape)

    def integers(self, low, high, size=None):
        """Ganzzahlen in low .. high - 1."""
        span = int(high) - int(low)
        if size is None:
            return int(low) + self.below(span)
        shape = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        count = int(np.prod(shape)) if shape else 1
        return (int(low) + np.array([self.below(span) for _ in range(count)], dtype=np.int64)).reshape(shape)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """Normalverteilt (Box-Muller aus `SplitMix64.normal`)."""
        if size is None:
            return loc + scale * super().normal()
        shape = (size,) if isinstance(size, (int, np.integer)) else tuple(size)
        count = int(np.prod(shape)) if shape else 1
        return (loc + scale * np.array([super(Stream, self).normal() for _ in range(count)], dtype=float)).reshape(shape)

    def permutation(self, x):
        """Gemischte Kopie eines Arrays (oder von 0 .. x-1, wenn x eine Zahl ist)."""
        items = np.arange(int(x)) if isinstance(x, (int, np.integer)) else np.array(x)
        order = list(range(len(items)))
        self.shuffle(order)
        return items[order]

    def choice(self, a, size=None, replace=True, p=None):
        """Element(e) aus `a` (Zahl n heißt 0 .. n-1). Ohne `size` ein Element; mit `p` nach der Verteilung `p`."""
        items = np.arange(int(a)) if isinstance(a, (int, np.integer)) else np.asarray(a)
        n = len(items)
        if p is not None:
            if size is not None or not replace:
                raise NotImplementedError("choice mit p nur für ein Element")
            return items[super().choice(list(np.asarray(p, dtype=float)))]
        if size is None:
            return items[self.below(n)]
        size = int(size)
        if replace:
            return items[np.array([self.below(n) for _ in range(size)], dtype=np.int64)]
        if size > n:
            raise ValueError("size größer als die Menge ohne Zurücklegen")
        order = list(range(n))
        for i in range(size):
            j = i + self.below(n - i)
            order[i], order[j] = order[j], order[i]
        return items[np.array(order[:size], dtype=np.int64)]
