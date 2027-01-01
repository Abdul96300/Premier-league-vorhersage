# Tests fuer grafiken.py: die berechneten Zahlen und ob gueltiges SVG entsteht.

from xml.etree import ElementTree

import numpy as np
import pytest

import grafiken
from backtest_saisons import BACKTEST_SAISONS, BASISLINIE, PINNACLE, POISSON_A, TESTSAISONS

# Vier Spiele, Tipps: Heim, Heim, Auswaerts, Heim. Echt: Heim, Remis, Auswaerts, Auswaerts.
P = np.array([[0.6, 0.3, 0.1], [0.5, 0.3, 0.2], [0.2, 0.3, 0.5], [0.6, 0.2, 0.2]])
WAHR = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])


def test_laufende_saison_wird_nicht_ausgewertet():
    # TESTPLAN.md: Bis zum Saisonende keine Kennzahlen auf 2026/27.
    assert "2627" not in TESTSAISONS
    assert "2627" not in BACKTEST_SAISONS


def test_trefferquote_im_verlauf():
    # richtig, falsch, richtig, falsch -> 1/1, 1/2, 2/3, 2/4
    assert grafiken.trefferquote_im_verlauf(P, WAHR) == pytest.approx([1, 1 / 2, 2 / 3, 1 / 2])


def test_erkannte_ausgaenge():
    assert grafiken.erkannte_ausgaenge(P, WAHR) == [(1, 1), (0, 1), (1, 2)]


def test_kalibrierung():
    p = np.array([[0.1, 0.2, 0.7], [0.3, 0.1, 0.6]])
    wahr = np.array([[0, 0, 1], [1, 0, 0]])
    unten, oben = grafiken.kalibrierung(p, wahr, grenzen=[0, 0.5, 1])
    # Unter 50 %: 0.1, 0.2, 0.3, 0.1, davon eine eingetreten (die 0.3).
    assert unten == pytest.approx((0.175, 0.25, 1.96 * np.sqrt(0.25 * 0.75 / 4), 4))
    # Ab 50 %: 0.7 und 0.6, davon eine eingetreten.
    assert oben == pytest.approx((0.65, 0.5, 1.96 * np.sqrt(0.25 / 2), 2))


def test_kalibrierung_verliert_keine_vorhersage():
    # 0 und 1 liegen genau auf den aeusseren Grenzen, 0.5 auf einer inneren.
    p = np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])
    wahr = np.array([[0, 0, 1], [1, 0, 0]])
    assert sum(anzahl for *_, anzahl in grafiken.kalibrierung(p, wahr)) == 6


def test_skala():
    assert grafiken.skala(5, 0, 10, 100, 200) == 150
    # Pixel wachsen nach unten, groessere Werte stehen also weiter oben.
    assert grafiken.skala(1, 0, 1, 400, 100) == 100


def test_alle_grafiken_sind_gueltiges_svg(monkeypatch):
    monkeypatch.setattr(grafiken, "ERSTES_SPIEL_IM_VERLAUF", 1)
    saisons = [("2324", WAHR, {modell: P for modell in [POISSON_A, PINNACLE, BASISLINIE]})]
    for svg in [grafiken.zeichne_vergleich(saisons), grafiken.zeichne_verlauf(saisons),
                grafiken.zeichne_kalibrierung(P, WAHR), grafiken.zeichne_ausgaenge(P, P, WAHR)]:
        assert ElementTree.fromstring(svg).tag.endswith("svg")


# Drei Tipps auf Remis, und kein Spiel endet so: Auch falsche Remis-Tipps
# widersprechen der Ueberschrift, egal ob vom Modell oder vom Buchmacher.
REMIS_TIPPS = np.array([[0.3, 0.4, 0.3]] * 4)
OHNE_REMIS = np.array([[1, 0, 0]] * 4)


@pytest.mark.parametrize("p, p_buchmacher", [(REMIS_TIPPS, P), (P, REMIS_TIPPS)])
def test_remis_ueberschrift_wird_geprueft(p, p_buchmacher):
    with pytest.raises(AssertionError, match="Ueberschrift"):
        grafiken.zeichne_ausgaenge(p, p_buchmacher, OHNE_REMIS)
