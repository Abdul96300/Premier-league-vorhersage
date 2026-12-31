# Tests fuer model.py. Alle erwarteten Werte sind von Hand gerechnet.

import math

import pandas as pd
import pytest

import model


def modellspiele(zeilen):
    """Baut aus (heim, auswaerts, heimtore, auswaertstore) eine Tabelle."""
    return pd.DataFrame(zeilen, columns=["heim", "auswaerts", "heimtore", "auswaertstore"])


# 6 Tore in 2 Spielen = 1.5 Tore pro Team und Spiel.
# A schiesst 4 Tore in 2 Spielen (Schnitt 2) und kassiert 2 (Schnitt 1).
MINI = modellspiele([("A", "B", 3, 1), ("B", "A", 1, 1)])


def modell_mit(heim_schnitt, auswaerts_schnitt, a, b):
    """Fertiges Modell mit zwei Teams, a und b sind je (angriff, abwehr)."""
    return {
        "liga_heim_schnitt": heim_schnitt,
        "liga_auswaerts_schnitt": auswaerts_schnitt,
        "staerken": {"A": {"angriff": a[0], "abwehr": a[1]},
                     "B": {"angriff": b[0], "abwehr": b[1]}},
    }


def test_poisson_wahrscheinlichkeiten_summieren_sich_fast_zu_1():
    summe = sum(model.poisson_wahrscheinlichkeit(k, 1.7) for k in range(11))
    assert summe < 1                       # mehr als 10 Tore fehlen
    assert summe == pytest.approx(1, abs=1e-5)


def test_vorhersage_summiert_sich_fast_zu_1():
    modell = model.berechne_staerken(MINI)
    ergebnis = model.vorhersage(modell, "A", "B")
    summe = ergebnis["p_heimsieg"] + ergebnis["p_remis"] + ergebnis["p_auswaertssieg"]
    assert summe == pytest.approx(1, abs=1e-2)


def test_staerken_im_mini_beispiel():
    modell = model.berechne_staerken(MINI)

    assert modell["liga_heim_schnitt"] == pytest.approx(2)        # (3 + 1) / 2
    assert modell["liga_auswaerts_schnitt"] == pytest.approx(1)   # (1 + 1) / 2
    assert modell["staerken"]["A"]["angriff"] == pytest.approx(2 / 1.5)
    assert modell["staerken"]["A"]["abwehr"] == pytest.approx(1 / 1.5)
    assert modell["staerken"]["B"]["angriff"] == pytest.approx(1 / 1.5)
    assert modell["staerken"]["B"]["abwehr"] == pytest.approx(2 / 1.5)


def test_erwartete_tore_im_mini_beispiel():
    modell = model.berechne_staerken(MINI)
    heimtore, auswaertstore = model.erwartete_tore(modell, "A", "B")
    assert heimtore == pytest.approx(4 / 3 * 4 / 3 * 2)
    assert auswaertstore == pytest.approx(2 / 3 * 2 / 3 * 1)


def test_erwartete_tore_mit_vier_verschiedenen_staerken():
    # Im Mini-Beispiel sind Angriff von A und Abwehr von B gleich gross. Eine
    # Verwechslung faellt nur auf, wenn alle vier Werte verschieden sind.
    modell = modell_mit(2.0, 1.0, a=(1.5, 0.8), b=(1.2, 0.5))
    heimtore, auswaertstore = model.erwartete_tore(modell, "A", "B")
    assert heimtore == pytest.approx(1.5)         # 1.5 * 0.5 * 2.0
    assert auswaertstore == pytest.approx(0.96)   # 1.2 * 0.8 * 1.0


def test_vorhersage_ordnet_die_ausgaenge_richtig_zu():
    # Erwartet sind 1.5 : 0.5 Tore. P(i:j) = e^-2 * 1.5^i / i! * 0.5^j / j!
    modell = modell_mit(1.5, 0.5, a=(1, 1), b=(1, 1))
    ergebnis = model.vorhersage(modell, "A", "B")

    # Remis 0:0, 1:1, 2:2, 3:3 (4:4 und hoeher aendern fast nichts mehr)
    remis = math.exp(-2) * (1 + 0.75 + 0.75**2 / 4 + 0.75**3 / 36)
    assert ergebnis["p_remis"] == pytest.approx(remis, abs=1e-4)
    # A ist klar staerker, also muss der Heimsieg wahrscheinlicher sein.
    assert ergebnis["p_heimsieg"] > ergebnis["p_auswaertssieg"]

    top = ergebnis["top_ergebnisse"]
    assert [(i, j) for i, j, p in top] == [(1, 0), (2, 0), (0, 0), (1, 1)]
    assert [p for i, j, p in top] == pytest.approx(
        [math.exp(-2) * faktor for faktor in (1.5, 1.125, 1, 0.75)])


def test_spiele_ohne_ergebnis_werden_abgelehnt():
    spiele = modellspiele([("A", "B", 2, 0), ("B", "A", None, None)])
    with pytest.raises(ValueError, match="ohne Ergebnis"):
        model.berechne_staerken(spiele)


def test_team_das_nur_auswaerts_gespielt_hat():
    # C hat noch kein Heimspiel. 6 Tore in 3 Spielen = 1 Tor pro Team und Spiel.
    spiele = modellspiele([("A", "B", 2, 1), ("B", "A", 1, 0), ("A", "C", 2, 0)])
    staerken = model.berechne_staerken(spiele)["staerken"]
    assert set(staerken) == {"A", "B", "C"}
    assert staerken["C"] == {"angriff": 0, "abwehr": 2}


def test_gewichte_1_liefert_dasselbe_wie_ohne_gewichte():
    # == und nicht approx: Es muss exakt dasselbe herauskommen.
    gewichte = pd.Series([1.0, 1.0])
    assert model.berechne_staerken(MINI, gewichte) == model.berechne_staerken(MINI)


def test_halbes_gewicht_zaehlt_wie_ein_halbes_spiel():
    # Das zweite Spiel zaehlt halb: 5 gewichtete Tore in 1.5 Spielen,
    # also 5/3 Tore pro Team und Spiel.
    modell = model.berechne_staerken(MINI, pd.Series([1.0, 0.5]))
    assert modell["liga_heim_schnitt"] == pytest.approx(3.5 / 1.5)
    assert modell["liga_auswaerts_schnitt"] == pytest.approx(1)
    assert modell["staerken"]["A"]["angriff"] == pytest.approx(1.4)   # (3.5 / 1.5) / (5/3)
    assert modell["staerken"]["A"]["abwehr"] == pytest.approx(0.6)    # 1 / (5/3)


# ---------------------------------------------------------------------------
# Shrinkage: Der Ersatzwert ist hier der Schnitt aus Alt1 und Alt2,
# also Angriff 0.7 und Abwehr 1.4.
# ---------------------------------------------------------------------------

def modell_mit_absteigern():
    return {"staerken": {
        "Alt1": {"angriff": 0.6, "abwehr": 1.2},
        "Alt2": {"angriff": 0.8, "abwehr": 1.6},
    }}


def zehn_spiele_von_neu():
    """Neu spielt 5-mal zuhause und 5-mal auswaerts."""
    return pd.DataFrame({"HomeTeam": ["Neu"] * 5 + ["Alt1"] * 5,
                         "AwayTeam": ["Alt1"] * 5 + ["Neu"] * 5})


HEUTE = pd.DataFrame({"HomeTeam": ["Neu"], "AwayTeam": ["Alt1"]})


def test_shrinkage_bei_0_spielen_ist_der_reine_ersatzwert():
    modell = modell_mit_absteigern()
    training = pd.DataFrame({"HomeTeam": ["Alt1"], "AwayTeam": ["Alt2"]})
    ersetzt = model.ergaenze_aufsteiger(modell, training, ["Neu"], ["Alt1", "Alt2"], HEUTE)
    assert ersetzt == 1
    assert modell["staerken"]["Neu"] == pytest.approx({"angriff": 0.7, "abwehr": 1.4})


def test_shrinkage_bei_10_spielen_mischt_halb_und_halb():
    modell = modell_mit_absteigern()
    modell["staerken"]["Neu"] = {"angriff": 1.3, "abwehr": 0.6}
    ersetzt = model.ergaenze_aufsteiger(modell, zehn_spiele_von_neu(), ["Neu"],
                                        ["Alt1", "Alt2"], HEUTE)
    assert ersetzt == 0
    # (10 * 1.3 + 10 * 0.7) / 20 = 1.0 und (10 * 0.6 + 10 * 1.4) / 20 = 1.0
    assert modell["staerken"]["Neu"] == pytest.approx({"angriff": 1.0, "abwehr": 1.0})
    # Alle anderen Teams bleiben unveraendert.
    assert modell["staerken"]["Alt1"] == {"angriff": 0.6, "abwehr": 1.2}


def test_shrinkage_mit_gewichten_zaehlt_die_summe_der_gewichte():
    modell = modell_mit_absteigern()
    modell["staerken"]["Neu"] = {"angriff": 1.3, "abwehr": 0.6}
    # 10 Spiele mit Gewicht 0.5 -> n = 5
    model.ergaenze_aufsteiger(modell, zehn_spiele_von_neu(), ["Neu"], ["Alt1", "Alt2"],
                              HEUTE, pd.Series([0.5] * 10))
    # (5 * 1.3 + 10 * 0.7) / 15 = 0.9
    assert modell["staerken"]["Neu"]["angriff"] == pytest.approx(0.9)
