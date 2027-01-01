# Tests fuer ml_modell.py, nur mit kleinen kuenstlichen Daten.

import numpy as np
import pandas as pd
import pytest
from test_backtest import mini_saisons

import ml_modell

SPALTEN = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"]


# ---------------------------------------------------------------------------
# Kein Datenleck in den Merkmalen
#
# mini_saisons() hat vier Spiele in 2023/24: Nummer 0 am 1. September, 1 und 2 am
# 8. September, 3 am 15. September.
# ---------------------------------------------------------------------------

def merkmale_2324(spiel=None, **neue_werte):
    """Merkmale der vier Spiele, wobei ein Spiel vorher geaendert werden kann."""
    spiele = mini_saisons().assign(HST=5, AST=3)
    if spiel is not None:
        nummer = spiele.index[spiele["saison"] == "2324"][spiel]
        for spalte, wert in neue_werte.items():
            spiele.loc[nummer, spalte] = wert
    return ml_modell.berechne_merkmale(spiele, "2324").to_numpy()


def test_ergebnis_vom_selben_tag_aendert_nur_spaetere_spiele():
    vorher = merkmale_2324()
    nachher = merkmale_2324(spiel=1, FTHG=9, FTAG=0, FTR="H", HST=20, AST=0)
    # Spiel 0 war frueher, Spiel 1 ist das geaenderte selbst, Spiel 2 ist am selben Tag.
    assert (vorher[:3] == nachher[:3]).all()
    # Beim Spiel danach aendern sich alle vier Merkmale. Sonst koennte der Test
    # oben nie anschlagen.
    assert (vorher[3] != nachher[3]).all()


def test_letztes_spiel_aendert_kein_merkmal():
    nachher = merkmale_2324(spiel=3, FTHG=9, FTAG=0, FTR="H", HST=20, AST=0)
    assert (merkmale_2324() == nachher).all()


def test_fehlende_schusszahl_faellt_auf():
    with pytest.raises(AssertionError, match="Fehlende"):
        merkmale_2324(spiel=1, HST=np.nan)


# ---------------------------------------------------------------------------
# Merkmale von Hand nachgerechnet
# ---------------------------------------------------------------------------

def test_poisson_merkmale():
    # Drei verschiedene Werte, sonst fiele eine Verwechslung von D und A nicht auf.
    werte = ml_modell.poisson_merkmale(np.array([[0.5, 0.2, 0.3]]))
    assert werte[0] == pytest.approx([np.log(2.5), np.log(1.5)])


def test_formwerte_mit_heim_und_auswaertsspiel():
    bisher = pd.DataFrame([
        ("A", "B", 3, 1, 6, 2),     # A zuhause:   Tore +2, Schuesse +4
        ("C", "A", 0, 1, 2, 5),     # A auswaerts: Tore +1, Schuesse +3
    ], columns=SPALTEN)
    # Nur zwei Spiele, geteilt wird trotzdem durch 10.
    assert ml_modell.formwerte(bisher, "A") == pytest.approx([0.3, 0.7])
    assert ml_modell.formwerte(bisher, "B") == pytest.approx([-0.2, -0.4])
    assert ml_modell.formwerte(bisher, "C") == pytest.approx([-0.1, -0.3])


def test_team_ohne_spiel_hat_neutrale_form():
    bisher = pd.DataFrame([("A", "B", 3, 1, 6, 2)], columns=SPALTEN)
    assert list(ml_modell.formwerte(bisher, "Neu")) == [0, 0]


def test_nur_die_letzten_10_spiele_zaehlen():
    # Das aelteste Spiel (9:0) faellt heraus, uebrig bleiben zehnmal 1:0.
    bisher = pd.DataFrame([("A", "B", 9, 0, 20, 0)] + [("A", "B", 1, 0, 4, 2)] * 10,
                          columns=SPALTEN)
    assert list(ml_modell.formwerte(bisher, "A")) == [1, 2]


def test_form_ist_heim_minus_auswaerts_und_endet_bei_der_vorsaison():
    spiele = pd.DataFrame([
        ("A", "B", 9, 0, 20, 0),    # vorvorige Saison, zaehlt nicht
        ("A", "B", 3, 1, 6, 2),     # Vorsaison: A +0.2 und +0.4, B das Gegenteil
        ("B", "A", 0, 0, 1, 1),     # dieses Spiel wird vorhergesagt
    ], columns=SPALTEN)
    spiele["saison"] = ["2122", "2223", "2324"]
    spiele["datum"] = pd.to_datetime(["2022-05-01", "2023-05-01", "2023-09-01"])
    # B minus A = -0.2 - 0.2 und -0.4 - 0.4
    assert ml_modell.form_merkmale(spiele, "2324")[0] == pytest.approx([-0.4, -0.8])


# ---------------------------------------------------------------------------
# Modell: Spaltenreihenfolge und Trainingssaisons
# ---------------------------------------------------------------------------

def test_spalten_stehen_in_der_reihenfolge_h_d_a():
    # Bei konstanten Merkmalen kann die Regression nichts ueber einzelne Spiele
    # lernen und sagt genau die Haeufigkeiten vorher: 6-mal H, 3-mal D, 1-mal A.
    spiele = pd.DataFrame({"FTR": list("HHHHHHDDDA")})
    merkmale = pd.DataFrame(1.0, index=spiele.index,
                            columns=ml_modell.MERKMALSGRUPPEN["Poisson"])
    modell = ml_modell.trainiere_regression(spiele, {"2223": merkmale}, "2324", "Poisson", 1)

    p = ml_modell.regression_vorhersagen(modell, merkmale[:1], "Poisson")
    assert p[0] == pytest.approx([0.6, 0.3, 0.1], abs=1e-3)


def test_koeffizienten_stehen_in_der_reihenfolge_h_d_a():
    # Das erste Merkmal ist bei Heimsiegen hoch und bei Auswaertssiegen niedrig.
    spiele = pd.DataFrame({"FTR": list("HHHDDDAAA")})
    merkmale = pd.DataFrame({"ln(p_H/p_D)": [1.0] * 3 + [0.0] * 3 + [-1.0] * 3,
                             "ln(p_A/p_D)": 0.0})
    modell = ml_modell.trainiere_regression(spiele, {"2223": merkmale}, "2324", "Poisson", 1)

    kopf, heim, remis, auswaerts = ml_modell.koeffizienten_als_zeilen(modell, "Poisson")
    assert kopf == ["Ausgang", "ln(p_H/p_D)", "ln(p_A/p_D)"]
    assert [heim[0], remis[0], auswaerts[0]] == ["H", "D", "A"]
    assert float(heim[1]) > 0 > float(auswaerts[1])


def test_training_enthaelt_nur_saisons_vor_der_vorhergesagten():
    assert ml_modell.trainingssaisons("2324") == ["2223"]
    assert ml_modell.trainingssaisons("2425") == ["2223", "2324"]
    assert ml_modell.trainingssaisons("2526") == ["2223", "2324", "2425"]


def kuenstliche_saisons(saisons):
    """
    Pro Saison spielen A, B, C und ein Aufsteiger je zweimal gegeneinander. Der
    feste Startwert der Zufallszahlen sorgt dafuer, dass immer dieselben Tore
    herauskommen.
    """
    zufall = np.random.default_rng(0)
    zeilen = []
    for saison in saisons:
        teams = ["A", "B", "C", f"Neu {saison}"]
        paarungen = [(heim, gast) for heim in teams for gast in teams if heim != gast]
        for tag, (heim, gast) in enumerate(paarungen):
            datum = pd.Timestamp(2000 + int(saison[:2]), 9, 1) + pd.Timedelta(days=tag)
            tore = zufall.integers(0, 4, size=2)
            schuesse = zufall.integers(1, 9, size=2)
            zeilen.append((saison, datum, heim, gast, *tore, *schuesse))
    spiele = pd.DataFrame(zeilen, columns=["saison", "datum"] + SPALTEN)
    spiele["FTR"] = np.select([spiele["FTHG"] > spiele["FTAG"], spiele["FTHG"] < spiele["FTAG"]],
                              ["H", "A"], "D")
    spiele[["PSH", "PSD", "PSA"]] = [2.0, 4.0, 4.0]
    return spiele


def vorhersagen_fuer_2425(spiele, merkmale):
    modell = ml_modell.trainiere_regression(spiele, merkmale, "2425", "Poisson + Form", 1)
    return ml_modell.regression_vorhersagen(modell, merkmale["2425"], "Poisson + Form")


def test_ausgaenge_der_vorhergesagten_saison_werden_nicht_gelernt():
    spiele = kuenstliche_saisons(["2122", "2223", "2324", "2425", "2526"])
    # Merkmale fuer ALLE Saisons bereitstellen, damit ein zu weites Training
    # moeglich waere und hier auffiele.
    merkmale = {s: ml_modell.berechne_merkmale(spiele, s) for s in ["2223", "2324", "2425", "2526"]}
    vorher = vorhersagen_fuer_2425(spiele, merkmale)

    # FTR kommt in den Merkmalen nicht vor, es wirkt nur ueber das Training.
    ab_2425 = spiele["saison"].isin(["2425", "2526"])
    geaendert = spiele.assign(FTR=spiele["FTR"].where(~ab_2425, "H"))
    assert (vorhersagen_fuer_2425(geaendert, merkmale) == vorher).all()

    # Gegenprobe: Andere Ausgaenge in einer Trainingssaison wirken sich aus.
    davor = spiele["saison"] == "2324"
    geaendert = spiele.assign(FTR=spiele["FTR"].where(~davor, "H"))
    assert (vorhersagen_fuer_2425(geaendert, merkmale) != vorher).any()


def test_merkmale_spaeterer_saisons_aendern_das_modell_nicht():
    # Der StandardScaler darf Mittelwert und Standardabweichung nur aus den
    # Trainingssaisons lernen, nicht aus der vorhergesagten oder einer spaeteren.
    spiele = kuenstliche_saisons(["2122", "2223", "2324", "2425", "2526"])
    merkmale = {s: ml_modell.berechne_merkmale(spiele, s) for s in ["2223", "2324", "2425", "2526"]}
    geaendert = {**merkmale, "2425": merkmale["2425"] + 100, "2526": merkmale["2526"] + 100}

    vorhersagen = []
    for tabellen in [merkmale, geaendert]:
        modell = ml_modell.trainiere_regression(spiele, tabellen, "2425", "Poisson + Form", 1)
        # Beide Modelle sagen dieselben, unveraenderten Spiele vorher.
        vorhersagen.append(
            ml_modell.regression_vorhersagen(modell, merkmale["2425"], "Poisson + Form"))
    assert (vorhersagen[0] == vorhersagen[1]).all()


def test_groesseres_alpha_zieht_die_koeffizienten_richtung_0():
    spiele = kuenstliche_saisons(["2122", "2223"])
    merkmale = {"2223": ml_modell.berechne_merkmale(spiele, "2223")}
    schwach, stark = [
        ml_modell.trainiere_regression(spiele, merkmale, "2324", "Poisson + Form", alpha)[-1].coef_
        for alpha in [1, 100]]
    assert np.abs(stark).sum() < np.abs(schwach).sum()


def test_einheit_eines_merkmals_aendert_die_vorhersage_nicht():
    # Ohne StandardScaler wuerde die Regularisierung ein Merkmal mit grossen
    # Zahlen anders bestrafen, und es kaemen andere Vorhersagen heraus.
    spiele = kuenstliche_saisons(["2122", "2223", "2324", "2425"])
    merkmale = {s: ml_modell.berechne_merkmale(spiele, s) for s in ["2223", "2324", "2425"]}
    mal_100 = {s: tabelle.assign(**{"Form Schuesse": tabelle["Form Schuesse"] * 100})
               for s, tabelle in merkmale.items()}
    assert vorhersagen_fuer_2425(spiele, mal_100) == pytest.approx(
        vorhersagen_fuer_2425(spiele, merkmale))


# ---------------------------------------------------------------------------
# Auswahl und unberuehrte Saison
# ---------------------------------------------------------------------------

def test_vergleichssaisons_beeinflussen_die_auswahl_nicht(monkeypatch):
    alle = kuenstliche_saisons(["2122", "2223", "2324", "2425", "2526"])
    ohne_vergleich = alle[~alle["saison"].isin(ml_modell.VERGLEICHSSAISONS)]

    # Mitschreiben, welche Saisons bei der Berechnung der Merkmale sichtbar sind.
    gesehen = set()
    original = ml_modell.berechne_merkmale

    def mitschreiben(spiele, saison):
        gesehen.update(spiele["saison"])
        return original(spiele, saison)

    monkeypatch.setattr(ml_modell, "berechne_merkmale", mitschreiben)

    beste, ergebnis = ml_modell.waehle_kombination(alle)
    assert gesehen == {"2122", "2223", "2324"}
    assert (beste, ergebnis) == ml_modell.waehle_kombination(ohne_vergleich)

    # Zehn VERSCHIEDENE Werte: Merkmalsgruppe und alpha kommen wirklich im Modell an.
    assert len(set(ergebnis.values())) == 10
    assert ergebnis[beste] == min(ergebnis.values())


def test_auswahl_bewertet_auf_2023_24_und_nicht_auf_dem_training():
    spiele = kuenstliche_saisons(["2122", "2223", "2324"])
    merkmale = {s: ml_modell.berechne_merkmale(spiele, s) for s in ["2223", "2324"]}
    modell = ml_modell.trainiere_regression(spiele, merkmale, "2324", "Poisson", 1)
    p = ml_modell.regression_vorhersagen(modell, merkmale["2324"], "Poisson")

    _, ergebnis = ml_modell.waehle_kombination(spiele)
    assert ergebnis["Poisson", 1] == ml_modell.log_loss_mit_quoten(spiele, "2324", p)


def test_saison_2026_27_wird_abgelehnt():
    spiele = pd.DataFrame({"saison": ["2526", "2627"]})
    with pytest.raises(AssertionError):
        ml_modell.pruefe_saisons(spiele)


def test_unberuehrte_saison_bleibt_gesperrt_wenn_sie_im_backtest_steht(monkeypatch):
    # Das ist im Sommer 2027 leicht passiert: 2026/27 wird als Backtest-Saison eingetragen.
    monkeypatch.setattr(ml_modell, "BACKTEST_SAISONS", ml_modell.BACKTEST_SAISONS + ["2627"])
    spiele = pd.DataFrame({"saison": ["2526", "2627"]})
    with pytest.raises(AssertionError, match="unberuehrte Testsaison"):
        ml_modell.pruefe_saisons(spiele)
