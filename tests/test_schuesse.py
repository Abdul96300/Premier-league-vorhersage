# Tests fuer schuesse.py, nur mit kleinen kuenstlichen Daten.

import copy

import numpy as np
import pandas as pd
import pytest
from test_ml_modell import kuenstliche_saisons

import model
import schuesse
import zeitgewichtung

SPALTEN = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"]


def gleiche_gewichte(spiele):
    return pd.Series(1.0, index=spiele.index)


# ---------------------------------------------------------------------------
# Staerken
# ---------------------------------------------------------------------------

def test_staerken_von_hand_nachgerechnet():
    # Tore 3:1, Schnitt pro Team 2    -> Angriff A = 1.5,  B = 0.5
    # Schuesse 5:3, Schnitt pro Team 4 -> Angriff A = 1.25, B = 0.75
    # Mit 25 % Schuessen: A = 0.75 * 1.5 + 0.25 * 1.25 = 1.4375, B = 0.5625
    # Bei nur einem Spiel ist die Abwehr von A der Angriff von B und umgekehrt.
    spiele = pd.DataFrame([("A", "B", 3, 1, 5, 3)], columns=SPALTEN)
    modell = schuesse.gemischte_staerken(spiele, gleiche_gewichte(spiele), 0.25)
    assert modell["staerken"]["A"] == pytest.approx({"angriff": 1.4375, "abwehr": 0.5625})
    assert modell["staerken"]["B"] == pytest.approx({"angriff": 0.5625, "abwehr": 1.4375})


def test_liga_schnitte_kommen_aus_toren():
    # Auch mit 100 % Schuessen werden Tore vorhergesagt und keine Schuesse.
    spiele = pd.DataFrame([("A", "B", 3, 1, 5, 3)], columns=SPALTEN)
    modell = schuesse.gemischte_staerken(spiele, gleiche_gewichte(spiele), 1.0)
    assert modell["liga_heim_schnitt"] == 3
    assert modell["liga_auswaerts_schnitt"] == 1


def test_gewichte_gelten_auch_fuer_schuesse():
    spiele = pd.DataFrame([("A", "B", 1, 1, 6, 2), ("A", "B", 1, 1, 2, 6)], columns=SPALTEN)
    modell = schuesse.gemischte_staerken(spiele, pd.Series([3.0, 1.0]), 1.0)
    # A hat im gewichteten Schnitt (3 * 6 + 1 * 2) / 4 = 5 Schuesse, die Liga 4.
    assert modell["staerken"]["A"]["angriff"] == pytest.approx(5 / 4)


def test_anteil_0_ist_das_zeitgewichtete_modell():
    # Nur dann kommt ein Unterschied im Vergleich wirklich von den Schuessen.
    spiele = kuenstliche_saisons(["2122", "2223"])
    ohne = zeitgewichtung.zeitgewichtete_vorhersagen(spiele, "2223", schuesse.HALBWERTSZEIT)
    assert np.allclose(schuesse.vorhersagen_mit_schuessen(spiele, "2223", 0), ohne)
    assert not np.allclose(schuesse.vorhersagen_mit_schuessen(spiele, "2223", 0.5), ohne)


def test_fehlende_schuesse_brechen_ab():
    spiele = pd.DataFrame([("A", "B", 3, 1, np.nan, 3)], columns=SPALTEN)
    with pytest.raises(ValueError, match="Schuesse"):
        schuesse.gemischte_staerken(spiele, gleiche_gewichte(spiele), 0.5)


# ---------------------------------------------------------------------------
# Kein Datenleck, faire Auswahl
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("spalten", [["FTHG", "FTAG"], ["HST", "AST"]])
def test_kein_datenleck_bei_toren_und_schuessen(spalten):
    # Ein Spiel mitten in der Saison wird geaendert. Nur die Vorhersagen fuer spaetere
    # Tage duerfen sich aendern, nicht die davor, nicht die fuer das Spiel selbst und
    # nicht die fuer ein anderes Spiel am selben Tag.
    spiele = kuenstliche_saisons(["2122", "2223"])
    nummer = 5
    zeile = spiele.index[spiele["saison"] == "2223"][nummer]
    spiele.loc[zeile + 1, "datum"] = spiele.loc[zeile, "datum"]
    geaendert = spiele.copy()
    geaendert.loc[zeile, spalten] = [20, 0]

    vorher = schuesse.vorhersagen_mit_schuessen(spiele, "2223", 0.5)
    nachher = schuesse.vorhersagen_mit_schuessen(geaendert, "2223", 0.5)
    bis_selber_tag = nummer + 2
    assert (vorher[:bis_selber_tag] == nachher[:bis_selber_tag]).all()
    assert (vorher[bis_selber_tag:] != nachher[bis_selber_tag:]).any()


def test_aufsteiger_werden_nach_dem_mischen_und_mit_gewichten_ergaenzt(monkeypatch):
    uebergeben = []
    original = model.ergaenze_aufsteiger

    def mitschreiben(modell, training, auf, ab, heute, gewichte=None):
        # Kopie, weil die Funktion die Staerken danach veraendert.
        uebergeben.append((copy.deepcopy(modell["staerken"]), training, gewichte))
        return original(modell, training, auf, ab, heute, gewichte)

    monkeypatch.setattr(model, "ergaenze_aufsteiger", mitschreiben)
    schuesse.vorhersagen_mit_schuessen(kuenstliche_saisons(["2122", "2223"]), "2223", 0.5)

    assert len(uebergeben) > 0
    for staerken, training, gewichte in uebergeben:
        assert staerken == schuesse.gemischte_staerken(training, gewichte, 0.5)["staerken"]
        assert list(gewichte.index) == list(training.index)
        assert (gewichte < 1).all()


def test_vergleichssaisons_beeinflussen_die_auswahl_nicht(monkeypatch):
    alle = kuenstliche_saisons(["2122", "2223", "2324", "2425", "2526"])
    ohne_vergleich = alle[~alle["saison"].isin(schuesse.VERGLEICHSSAISONS)]

    # Mitschreiben, welche Saisons die Vorhersage zu sehen bekommt.
    gesehen = set()
    original = schuesse.vorhersagen_mit_schuessen

    def mitschreiben(spiele, saison, anteil):
        gesehen.update(spiele["saison"])
        return original(spiele, saison, anteil)

    monkeypatch.setattr(schuesse, "vorhersagen_mit_schuessen", mitschreiben)

    bester_anteil, ergebnis = schuesse.waehle_anteil(alle)
    assert gesehen == {"2122", "2223", "2324"}
    assert (bester_anteil, ergebnis) == schuesse.waehle_anteil(ohne_vergleich)

    # Bewertet wird auf 2023/24 und nicht auf einer Trainingssaison.
    p = original(ohne_vergleich, "2324", 0.5)
    assert ergebnis[0.5] == schuesse.log_loss_mit_quoten(ohne_vergleich, "2324", p)

    # Lauter VERSCHIEDENE Werte: Der Anteil kommt wirklich im Modell an.
    assert len(set(ergebnis.values())) == len(schuesse.ANTEILE)
    assert ergebnis[bester_anteil] == min(ergebnis.values())


def test_auswahl_lehnt_die_saison_2026_27_ab():
    with pytest.raises(AssertionError):
        schuesse.waehle_anteil(pd.DataFrame({"saison": ["2526", "2627"]}))


def test_jede_vorhersage_ist_eine_verteilung():
    p = schuesse.vorhersagen_mit_schuessen(kuenstliche_saisons(["2122", "2223"]), "2223", 0.5)
    assert np.allclose(p.sum(axis=1), 1)
    assert (p > 0).all()
