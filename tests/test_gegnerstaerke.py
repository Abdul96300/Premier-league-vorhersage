# Tests fuer gegnerstaerke.py, nur mit kleinen kuenstlichen Daten.

import numpy as np
import pandas as pd
import pytest
from test_backtest import pruefe_kein_datenleck
from test_ml_modell import kuenstliche_saisons

import gegnerstaerke
import model

SPALTEN = ["heim", "auswaerts", "heimtore", "auswaertstore"]


def gleiche_gewichte(spiele):
    return pd.Series(1.0, index=spiele.index)


# ---------------------------------------------------------------------------
# Staerken
# ---------------------------------------------------------------------------

def test_aus_einem_spiel_werden_zwei_zeilen():
    spiele = pd.DataFrame([("A", "B", 3, 1)], columns=SPALTEN)
    zeilen = gegnerstaerke.zwei_zeilen_pro_spiel(spiele, pd.Series([0.5]))
    assert zeilen.values.tolist() == [["A", "B", 1.0, 3, 0.5], ["B", "A", 0.0, 1, 0.5]]


def test_bekannte_staerken_werden_wiedergefunden():
    # Die Tore werden genau nach der Formel des Modells erzeugt (deshalb
    # Kommazahlen). Fast ohne Regularisierung muessen dieselben erwarteten Tore
    # herauskommen. Vertauschte Spalten oder Vorzeichen fielen hier auf.
    angriff = {"A": 1.5, "B": 1.0, "C": 0.7}
    abwehr = {"A": 0.6, "B": 1.1, "C": 1.4}
    spiele = pd.DataFrame(
        [(heim, gast, angriff[heim] * abwehr[gast] * 1.6, angriff[gast] * abwehr[heim] * 1.2)
         for heim in "ABC" for gast in "ABC" if heim != gast], columns=SPALTEN)

    modell = gegnerstaerke.schaetze_staerken(spiele, gleiche_gewichte(spiele), 1e-8)
    for spiel in spiele.itertuples():
        erwartet = model.erwartete_tore(modell, spiel.heim, spiel.auswaerts)
        assert erwartet == pytest.approx((spiel.heimtore, spiel.auswaertstore), rel=1e-3)


def test_tore_gegen_eine_starke_abwehr_zaehlen_mehr():
    # X und Y schiessen beide 2 Tore pro Spiel, X gegen die starke Abwehr S und Y
    # gegen die schwache W. S und W unterscheiden sich in den Spielen gegen M.
    spiele = pd.DataFrame([
        ("X", "S", 2, 1), ("S", "X", 1, 2),
        ("Y", "W", 2, 1), ("W", "Y", 1, 2),
        ("M", "S", 0, 1), ("S", "M", 1, 0),
        ("M", "W", 4, 1), ("W", "M", 1, 4),
    ], columns=SPALTEN)

    # Das einfache Modell sieht keinen Unterschied zwischen X und Y.
    einfach = model.berechne_staerken(spiele)["staerken"]
    assert einfach["X"]["angriff"] == einfach["Y"]["angriff"]

    gemeinsam = gegnerstaerke.schaetze_staerken(spiele, gleiche_gewichte(spiele), 0.01)["staerken"]
    assert gemeinsam["X"]["angriff"] > gemeinsam["Y"]["angriff"]


def test_gewicht_2_zaehlt_wie_ein_doppeltes_spiel():
    spiele = pd.DataFrame([("A", "B", 3, 1), ("B", "A", 1, 1)], columns=SPALTEN)
    doppelt = pd.concat([spiele, spiele[:1]], ignore_index=True)

    mit_gewicht = gegnerstaerke.schaetze_staerken(spiele, pd.Series([2.0, 1.0]), 0.01)
    mit_kopie = gegnerstaerke.schaetze_staerken(doppelt, gleiche_gewichte(doppelt), 0.01)
    assert model.erwartete_tore(mit_gewicht, "A", "B") == pytest.approx(
        model.erwartete_tore(mit_kopie, "A", "B"))


def test_grosses_alpha_macht_alle_teams_durchschnittlich():
    spiele = pd.DataFrame([("A", "B", 3, 1), ("B", "A", 1, 2)], columns=SPALTEN)
    staerken = gegnerstaerke.schaetze_staerken(spiele, gleiche_gewichte(spiele), 1e6)["staerken"]
    for team in ["A", "B"]:
        assert staerken[team]["angriff"] == pytest.approx(1, abs=1e-3)
        assert staerken[team]["abwehr"] == pytest.approx(1, abs=1e-3)


# ---------------------------------------------------------------------------
# Kein Datenleck, faire Auswahl
# ---------------------------------------------------------------------------

def test_gemeinsame_vorhersagen_ohne_datenleck():
    pruefe_kein_datenleck(
        lambda spiele: gegnerstaerke.gemeinsame_vorhersagen(spiele, "2324", 0.01))


def test_aufsteiger_werden_mit_gewichten_gemischt(monkeypatch):
    # Ohne Gewichte waere n bei Rueckkehrern wie Leeds zu gross, siehe
    # model.ergaenze_aufsteiger().
    uebergeben = []
    original = model.ergaenze_aufsteiger

    def mitschreiben(modell, training, auf, ab, heute, gewichte=None):
        uebergeben.append((training, gewichte))
        return original(modell, training, auf, ab, heute, gewichte)

    monkeypatch.setattr(model, "ergaenze_aufsteiger", mitschreiben)
    gegnerstaerke.gemeinsame_vorhersagen(kuenstliche_saisons(["2122", "2223"]), "2223", 0.01)

    assert len(uebergeben) > 0
    for training, gewichte in uebergeben:
        assert list(gewichte.index) == list(training.index)
        assert (gewichte < 1).all()


def test_vergleichssaisons_beeinflussen_die_auswahl_nicht(monkeypatch):
    alle = kuenstliche_saisons(["2122", "2223", "2324", "2425", "2526"])
    ohne_vergleich = alle[~alle["saison"].isin(gegnerstaerke.VERGLEICHSSAISONS)]

    # Mitschreiben, welche Saisons die Vorhersage zu sehen bekommt.
    gesehen = set()
    original = gegnerstaerke.gemeinsame_vorhersagen

    def mitschreiben(spiele, saison, alpha):
        gesehen.update(spiele["saison"])
        return original(spiele, saison, alpha)

    monkeypatch.setattr(gegnerstaerke, "gemeinsame_vorhersagen", mitschreiben)

    bestes_alpha, ergebnis = gegnerstaerke.waehle_alpha(alle)
    assert gesehen == {"2122", "2223", "2324"}
    assert (bestes_alpha, ergebnis) == gegnerstaerke.waehle_alpha(ohne_vergleich)

    # Bewertet wird auf 2023/24 und nicht auf einer Trainingssaison.
    p = original(ohne_vergleich, "2324", 0.01)
    assert ergebnis[0.01] == gegnerstaerke.log_loss_mit_quoten(ohne_vergleich, "2324", p)

    # Lauter VERSCHIEDENE Werte: alpha kommt wirklich im Modell an.
    assert len(set(ergebnis.values())) == len(gegnerstaerke.ALPHAS)
    assert ergebnis[bestes_alpha] == min(ergebnis.values())


def test_auswahl_lehnt_die_saison_2026_27_ab():
    with pytest.raises(AssertionError):
        gegnerstaerke.waehle_alpha(pd.DataFrame({"saison": ["2526", "2627"]}))


def test_jede_vorhersage_ist_eine_verteilung():
    p = gegnerstaerke.gemeinsame_vorhersagen(kuenstliche_saisons(["2122", "2223"]), "2223", 0.01)
    assert np.allclose(p.sum(axis=1), 1)
    assert (p > 0).all()
