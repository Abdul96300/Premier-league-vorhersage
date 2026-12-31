# Tests fuer die Backtests: Es darf nie ein Spiel ins Training gelangen, das am
# Vorhersagedatum noch nicht gespielt war (Datenleck).

import numpy as np
import pandas as pd
import pytest

import backtest_saisons
import evaluate
import zeitgewichtung

HEUTE = pd.Timestamp(2024, 1, 10)


def spiele_um_heute():
    """Je ein Spiel: vorvorige Saison, Vorsaison, gestern, heute, morgen."""
    return pd.DataFrame({
        "datum": pd.to_datetime(["2022-01-10", "2023-01-10", "2024-01-09",
                                 "2024-01-10", "2024-01-11"]),
        "saison": ["2122", "2223", "2324", "2324", "2324"],
    })


@pytest.mark.parametrize("fenster, erwartet", [("A", [1, 2]), ("B", [0, 1, 2])])
def test_trainingsspiele_liegen_strikt_vor_dem_vorhersagedatum(fenster, erwartet):
    training = backtest_saisons.trainingsspiele(spiele_um_heute(), HEUTE, "2324", fenster)
    assert list(training.index) == erwartet
    assert (training["datum"] < HEUTE).all()


def test_split_in_evaluate_trennt_nach_datum():
    # Der Stichtag ist das Datum des mittleren Spiels. Beide Spiele dieses Tages
    # gehoeren in den Test, keines ins Training.
    saison = pd.DataFrame({"datum": pd.to_datetime(
        ["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"])})
    training, test = evaluate.teile_saison(saison)
    assert list(training.index) == [0]
    assert list(test.index) == [1, 2, 3]


def test_walk_forward_in_evaluate_kennt_ergebnisse_vom_selben_tag_nicht():
    saison = pd.DataFrame({
        "datum": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "HomeTeam": ["A", "B", "A"], "AwayTeam": ["B", "A", "B"],
        "FTHG": [3, 1, 0], "FTAG": [1, 1, 0],
    })
    vorher = evaluate.poisson_walk_forward_vorhersagen(saison, saison[2:])

    # Ein anderes Ergebnis am Vorhersagetag darf die Vorhersage nicht aendern.
    saison.loc[2, ["FTHG", "FTAG"]] = [9, 0]
    nachher = evaluate.poisson_walk_forward_vorhersagen(saison, saison[2:])
    assert (vorher == nachher).all()


def test_gewicht_halbiert_sich_pro_halbwertszeit():
    training = pd.DataFrame({"datum": [HEUTE - pd.Timedelta(days=180),
                                       HEUTE - pd.Timedelta(days=360)]})
    gewichte = zeitgewichtung.berechne_gewichte(training, HEUTE, 180)
    assert list(gewichte) == [0.5, 0.25]


def test_gewichte_lehnen_spiele_vom_selben_tag_ab():
    training = pd.DataFrame({"datum": [HEUTE]})
    with pytest.raises(AssertionError, match="Datenleck"):
        zeitgewichtung.berechne_gewichte(training, HEUTE, 180)


# ---------------------------------------------------------------------------
# Die kompletten Walk-Forward-Laeufe ueber zwei Mini-Saisons. "Alt" steigt nach
# 2022/23 ab, "Neu" steigt auf.
# ---------------------------------------------------------------------------

def mini_saisons(tore_am_8_september=(2, 2)):
    zeilen = [
        ("2223", "2022-09-01", "A", "Alt", 2, 0),
        ("2223", "2022-09-08", "Alt", "B", 1, 1),
        ("2223", "2022-09-15", "B", "A", 1, 2),
        ("2324", "2023-09-01", "A", "B", 1, 0),
        ("2324", "2023-09-08", "B", "A", *tore_am_8_september),
        ("2324", "2023-09-08", "A", "Neu", 3, 1),
        ("2324", "2023-09-15", "Neu", "A", 0, 1),
    ]
    spiele = pd.DataFrame(zeilen, columns=["saison", "datum", "HomeTeam", "AwayTeam",
                                           "FTHG", "FTAG"])
    spiele["datum"] = pd.to_datetime(spiele["datum"])
    spiele["FTR"] = ["H" if h > a else "A" if h < a else "D"
                     for h, a in zip(spiele["FTHG"], spiele["FTAG"])]
    spiele[["PSH", "PSD", "PSA"]] = [2.0, 4.0, 4.0]
    return spiele


def pruefe_kein_datenleck(vorhersagen):
    """
    vorhersagen: Funktion, die aus einer Spieltabelle die Vorhersagen fuer die
    vier Spiele von 2023/24 berechnet.

    Das Ergebnis vom 8. September darf nur das Spiel danach beeinflussen. Dass es
    das wirklich tut, wird mitgeprueft: Sonst koennte der Test nie anschlagen.
    """
    vorher = vorhersagen(mini_saisons((2, 2)))
    nachher = vorhersagen(mini_saisons((9, 0)))
    assert (vorher[:3] == nachher[:3]).all()
    assert (vorher[3] != nachher[3]).any()


@pytest.mark.parametrize("modell", [backtest_saisons.BASISLINIE, backtest_saisons.POISSON_A,
                                    backtest_saisons.POISSON_B])
def test_walk_forward_saison_ohne_datenleck(modell):
    pruefe_kein_datenleck(
        lambda spiele: backtest_saisons.walk_forward_saison(spiele, "2324")[1][modell])


def test_zeitgewichtete_vorhersagen_ohne_datenleck():
    pruefe_kein_datenleck(
        lambda spiele: zeitgewichtung.zeitgewichtete_vorhersagen(spiele, "2324", 180))


def test_testsaisons_beeinflussen_die_wahl_der_halbwertszeit_nicht():
    spiele = mini_saisons()
    testsaison = spiele[spiele["saison"] == "2324"].assign(saison="2425", FTHG=9)
    testsaison["datum"] += pd.Timedelta(days=366)
    mit_testsaison = pd.concat([spiele, testsaison], ignore_index=True)
    assert (zeitgewichtung.waehle_halbwertszeit(mit_testsaison)
            == zeitgewichtung.waehle_halbwertszeit(spiele))


# ---------------------------------------------------------------------------
# Vergleichsmodelle und Zuordnung der Ausgaenge
# ---------------------------------------------------------------------------

def test_buchmacher_marge_wird_herausgerechnet():
    # 1/1.6 + 1/3.2 + 1/3.2 = 0.625 + 0.3125 + 0.3125 = 1.25, also 25 % Marge.
    spiele = pd.DataFrame({"PSH": [1.6], "PSD": [3.2], "PSA": [3.2]})
    assert evaluate.buchmacher_vorhersagen(spiele)[0] == pytest.approx([0.5, 0.25, 0.25])


def test_ausgaenge_und_basislinie_haben_dieselbe_reihenfolge():
    spiele = pd.DataFrame({"FTR": ["H", "H", "D", "A"]})
    assert evaluate.tatsaechliche_ausgaenge(spiele).tolist() == [
        [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    assert evaluate.basislinie_vorhersagen(spiele, 1).tolist() == [[0.5, 0.25, 0.25]]


def test_spiele_ohne_quoten_fallen_fuer_alle_modelle_weg():
    testspiele = pd.DataFrame({"FTR": ["H", "A"], "PSH": [2.0, None],
                               "PSD": [4.0, None], "PSA": [4.0, None]})
    p = np.array([[0.5, 0.25, 0.25], [0.2, 0.2, 0.6]])
    wahr, gefiltert, ausgelassen = backtest_saisons.nur_spiele_mit_quoten(
        testspiele, {"X": p, "Y": p}, ["X", "Y"])
    assert ausgelassen == 1
    assert wahr.tolist() == [[1, 0, 0]]
    assert gefiltert["X"].tolist() == gefiltert["Y"].tolist() == [[0.5, 0.25, 0.25]]
