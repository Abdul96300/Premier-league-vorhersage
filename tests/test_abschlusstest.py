# Tests fuer abschlusstest.py, nur mit kuenstlichen Saisons in tmp_path. Die echten
# Daten von 2026/27 werden hier nirgends gelesen.

import numpy as np
import pandas as pd
import pytest

import abschlusstest
import daten
import ml_modell
import model

ALLE = ["2122", "2223", "2324", "2425", "2526", "2627"]
VORHERSAGEFUNKTIONEN = ["walk_forward_saison", "zeitgewichtete_vorhersagen", "berechne_merkmale",
                        "trainiere_regression", "regression_vorhersagen", "buchmacher_vorhersagen"]


# ---------------------------------------------------------------------------
# Kuenstliche Saisons
# ---------------------------------------------------------------------------

def kuenstliche_saison(saison):
    """
    Eine volle Saison: 17 feste Teams, 3 Aufsteiger, 380 Spiele an nur 10 Tagen.
    Wenige Tage halten die Tests schnell, weil pro Datum neu gerechnet wird. Der
    feste Startwert sorgt fuer immer dieselben Zufallszahlen.
    """
    zufall = np.random.default_rng(int(saison))
    teams = [f"Team {i:02}" for i in range(17)] + [f"Neu {saison} {i}" for i in range(3)]
    paarungen = [(heim, gast) for heim in teams for gast in teams if heim != gast]
    zufall.shuffle(paarungen)

    spiele = pd.DataFrame(paarungen, columns=["HomeTeam", "AwayTeam"])
    beginn = pd.Timestamp(2000 + int(saison[:2]), 9, 1)
    spiele.insert(0, "Date", [f"{beginn + pd.Timedelta(days=7 * (i // 38)):%d/%m/%Y}"
                              for i in range(len(spiele))])
    spiele["FTHG"] = zufall.poisson(1.6, len(spiele))
    spiele["FTAG"] = zufall.poisson(1.2, len(spiele))
    spiele["FTR"] = np.select([spiele["FTHG"] > spiele["FTAG"], spiele["FTHG"] < spiele["FTAG"]],
                              ["H", "A"], "D")
    spiele["HST"] = zufall.integers(1, 9, len(spiele))
    spiele["AST"] = zufall.integers(1, 9, len(spiele))
    spiele[["AvgH", "AvgD", "AvgA"]] = [1.6, 3.2, 3.2]
    # Die Schlussquoten sind absichtlich anders, damit eine Verwechslung auffaellt.
    spiele[["AvgCH", "AvgCD", "AvgCA"]] = [9.0, 9.0, 1.1]
    # Wie in den echten Dateien: 2026/27 hat gar keine Pinnacle-Spalten.
    if saison != "2627":
        spiele[["PSH", "PSD", "PSA"]] = [4.0, 4.0, 2.0]
    return spiele


@pytest.fixture
def ordner(tmp_path, monkeypatch):
    """Lenkt Daten und Ergebnisdatei nach tmp_path um und legt alle Saisons an."""
    for saison in ALLE:
        kuenstliche_saison(saison).to_csv(tmp_path / f"E0_{saison}.csv", index=False)
    monkeypatch.setattr(daten, "DATEN_ORDNER", tmp_path)
    monkeypatch.setattr(abschlusstest, "ERGEBNIS_PFAD", tmp_path / "results" / "abschlusstest.md")
    return tmp_path


def aendere_testsaison(ordner, aendern):
    """Liest die kuenstliche Testsaison, aendert sie und speichert sie wieder."""
    pfad = ordner / "E0_2627.csv"
    aendern(pd.read_csv(pfad)).to_csv(pfad, index=False)


def alle_dateien(ordner):
    """Name und Inhalt aller Dateien, um jede Aenderung zu bemerken."""
    return {pfad: pfad.read_bytes() for pfad in ordner.rglob("*") if pfad.is_file()}


# ---------------------------------------------------------------------------
# Einstellungen aus TESTPLAN.md
# ---------------------------------------------------------------------------

def test_einstellungen_entsprechen_dem_plan():
    assert abschlusstest.TESTSAISON == ml_modell.UNBERUEHRTE_SAISON == "2627"
    assert abschlusstest.PROBESAISON == "2526"
    assert model.SHRINKAGE_K == 10
    # berechne_merkmale() benutzt den Wert aus ml_modell.py, das Poisson-Modell den
    # aus abschlusstest.py. Beide muessen stimmen.
    assert abschlusstest.HALBWERTSZEIT == ml_modell.HALBWERTSZEIT == 540
    assert abschlusstest.GRUPPE == "Poisson + Form"
    assert abschlusstest.ALPHA == 1
    assert abschlusstest.DURCHSCHNITTSQUOTEN == ["AvgH", "AvgD", "AvgA"]
    assert ml_modell.trainingssaisons("2627") == ["2223", "2324", "2425", "2526"]


# ---------------------------------------------------------------------------
# Schutz vor --endgueltig
# ---------------------------------------------------------------------------

def ergebnis_existiert(ordner):
    (ordner / "results").mkdir()
    (ordner / "results" / "abschlusstest.md").write_text("altes Ergebnis")


def ein_spiel_fehlt(ordner):
    aendere_testsaison(ordner, lambda spiele: spiele[:-1])


def spiel_ohne_tore(ordner):
    def aendern(spiele):
        spiele.loc[5, ["FTHG", "FTAG"]] = np.nan
        return spiele
    aendere_testsaison(ordner, aendern)


def spiel_mit_nur_einer_torzahl(ordner):
    def aendern(spiele):
        spiele.loc[5, "FTAG"] = np.nan
        return spiele
    aendere_testsaison(ordner, aendern)


def spiel_ohne_ftr(ordner):
    def aendern(spiele):
        spiele.loc[5, "FTR"] = None
        return spiele
    aendere_testsaison(ordner, aendern)


def zusaetzliches_spiel_ohne_ergebnis(ordner):
    def aendern(spiele):
        zusatz = spiele[:1].assign(FTHG=np.nan, FTAG=np.nan, FTR=None)
        return pd.concat([spiele, zusatz.astype({"FTR": object})], ignore_index=True)
    aendere_testsaison(ordner, aendern)


def doppelte_paarung(ordner):
    # Es bleiben 380 Spiele und 20 Teams: Eine Paarung ersetzt eine andere.
    def aendern(spiele):
        spiele.loc[5, ["HomeTeam", "AwayTeam"]] = spiele.loc[6, ["HomeTeam", "AwayTeam"]]
        return spiele
    aendere_testsaison(ordner, aendern)


def falsch_geschriebenes_team(ordner):
    def aendern(spiele):
        spiele.loc[5, "HomeTeam"] += " FC"
        return spiele
    aendere_testsaison(ordner, aendern)


def fehlende_schusszahl(ordner):
    def aendern(spiele):
        spiele.loc[5, "AST"] = np.nan
        return spiele
    aendere_testsaison(ordner, aendern)


def fehlende_schusszahl_im_training(ordner):
    # Die Regression lernt auch aus den alten Saisons. Hier fehlt HST statt AST.
    pfad = ordner / "E0_2324.csv"
    spiele = pd.read_csv(pfad)
    spiele.loc[5, "HST"] = np.nan
    spiele.to_csv(pfad, index=False)


def spiel_ohne_datum(ordner):
    def aendern(spiele):
        spiele.loc[5, "Date"] = None
        return spiele
    aendere_testsaison(ordner, aendern)


def datum_aus_der_vorsaison(ordner):
    # Typischer Tippfehler im Jahr. Die kuenstliche Vorsaison endet im November 2025.
    def aendern(spiele):
        spiele.loc[5, "Date"] = "08/09/2025"
        return spiele
    aendere_testsaison(ordner, aendern)


def ftr_passt_nicht_zu_den_toren(ordner):
    def aendern(spiele):
        spiele.loc[5, ["FTHG", "FTAG", "FTR"]] = [2, 0, "A"]
        return spiele
    aendere_testsaison(ordner, aendern)


def umbenanntes_team(ordner):
    # In der ganzen Saison gleich geschrieben, aber anders als in der Vorsaison.
    aendere_testsaison(ordner, lambda spiele: spiele.replace({"Team 00": "Team 00 "}))


def fast_keine_quoten(ordner):
    def aendern(spiele):
        spiele.loc[1:, "AvgH"] = np.nan
        return spiele
    aendere_testsaison(ordner, aendern)


def quotenspalte_fehlt(ordner):
    aendere_testsaison(ordner, lambda spiele: spiele.drop(columns="AvgD"))


def unmoegliche_quote(ordner):
    def aendern(spiele):
        spiele.loc[5, "AvgA"] = 0
        return spiele
    aendere_testsaison(ordner, aendern)


@pytest.mark.parametrize("stoerung, meldung", [
    (ergebnis_existiert, "existiert schon"),
    (ein_spiel_fehlt, "379 von 380 Spielen gespielt"),
    (spiel_ohne_tore, "379 von 380 Spielen gespielt"),
    (spiel_mit_nur_einer_torzahl, "379 von 380 Spielen gespielt"),
    (spiel_ohne_ftr, "379 von 380 Spielen gespielt"),
    (zusaetzliches_spiel_ohne_ergebnis, "381 Zeilen"),
    (doppelte_paarung, "1 Paarungen fehlen"),
    (falsch_geschriebenes_team, "21 Teams"),
    (fehlende_schusszahl, "fehlen bei 1 Spielen"),
    (fehlende_schusszahl_im_training, "fehlen bei 1 Spielen"),
    (spiel_ohne_datum, "1 Spiele ohne Datum"),
    (datum_aus_der_vorsaison, "1 Spiele ohne Datum oder mit einem Datum aus der Vorsaison"),
    (ftr_passt_nicht_zu_den_toren, "Bei 1 Spielen passt FTR nicht"),
    (umbenanntes_team, "4 Aufsteiger und 4 Absteiger"),
    (fast_keine_quoten, "Nur 1 Spiele mit Durchschnittsquoten"),
    (quotenspalte_fehlt, "Nur 0 Spiele mit Durchschnittsquoten"),
    (unmoegliche_quote, "von 1 oder weniger"),
])
def test_abbruch_vor_der_ersten_vorhersage(ordner, monkeypatch, capsys, stoerung, meldung):
    stoerung(ordner)
    vorher = alle_dateien(ordner)

    def verboten(*args, **kwargs):
        raise AssertionError("Vor dem Abbruch wurde eine Vorhersage berechnet.")

    for name in VORHERSAGEFUNKTIONEN:
        monkeypatch.setattr(abschlusstest, name, verboten)

    with pytest.raises(SystemExit, match=meldung):
        abschlusstest.main(["--endgueltig"])
    assert alle_dateien(ordner) == vorher
    # Auch in der Konsole steht nichts ausser der Abbruchmeldung.
    assert capsys.readouterr().out == ""


def test_meldung_nennt_das_spiel_ohne_schusszahl(ordner):
    fehlende_schusszahl(ordner)
    spiel = pd.read_csv(ordner / "E0_2627.csv").loc[5]
    with pytest.raises(SystemExit, match=f"{spiel['HomeTeam']} - {spiel['AwayTeam']}"):
        abschlusstest.main(["--endgueltig"])


def test_abgekuerzte_option_startet_den_echten_test_nicht(ordner):
    vorher = alle_dateien(ordner)
    with pytest.raises(SystemExit):
        abschlusstest.main(["--end"])
    assert alle_dateien(ordner) == vorher


# ---------------------------------------------------------------------------
# Welche Saisons werden eingelesen?
# ---------------------------------------------------------------------------

def test_probelauf_liest_2026_27_nicht_und_schreibt_nichts(ordner, capsys):
    # Ohne die Datei wuerde jeder Versuch, 2026/27 zu lesen, mit einem Fehler enden.
    (ordner / "E0_2627.csv").unlink()
    vorher = alle_dateien(ordner)

    abschlusstest.main([])
    ausgabe = capsys.readouterr().out
    assert "PROBELAUF auf 2025/26" in ausgabe
    assert "2026/27" not in ausgabe
    assert alle_dateien(ordner) == vorher


@pytest.mark.parametrize("argumente, letzte", [([], "2526"), (["--endgueltig"], "2627")])
def test_spaetere_saisons_werden_nicht_geladen(ordner, monkeypatch, argumente, letzte):
    monkeypatch.setattr(abschlusstest, "ALLE_SAISONS", ALLE + ["2728"])

    class Geladen(Exception):
        """Beendet den Lauf direkt nach dem Laden, mehr wird hier nicht geprueft."""

    def nur_mitschreiben(saisons):
        raise Geladen(saisons)

    monkeypatch.setattr(abschlusstest, "lade_saisons", nur_mitschreiben)
    with pytest.raises(Geladen) as fehler:
        abschlusstest.main(argumente)
    assert fehler.value.args[0] == ALLE[:ALLE.index(letzte) + 1]


# ---------------------------------------------------------------------------
# Modelle und Buchmacher
# ---------------------------------------------------------------------------

def test_vorhersagen_kommen_aus_den_modellen_des_plans(ordner):
    spiele, _ = daten.lade_saisons(ALLE)
    _, vorhersagen = abschlusstest.berechne_vorhersagen(spiele, "2627")
    assert list(vorhersagen) == abschlusstest.MODELLE

    _, backtest, _ = abschlusstest.walk_forward_saison(spiele, "2627")
    for name in [abschlusstest.BASISLINIE, abschlusstest.POISSON_A]:
        assert (vorhersagen[name] == backtest[name]).all()
    zeit = abschlusstest.zeitgewichtete_vorhersagen(spiele, "2627", 540)
    assert (vorhersagen[abschlusstest.POISSON_ZEIT] == zeit).all()

    merkmale = {s: ml_modell.berechne_merkmale(spiele, s) for s in ALLE[1:]}
    modell = ml_modell.trainiere_regression(spiele, merkmale, "2627", "Poisson + Form", 1)
    regression = ml_modell.regression_vorhersagen(modell, merkmale["2627"], "Poisson + Form")
    assert (vorhersagen[abschlusstest.REGRESSION] == regression).all()

    # 1/1.6 + 1/3.2 + 1/3.2 = 1.25, ohne Marge also 0.5, 0.25, 0.25. Die Pinnacle-
    # und Schlussquoten in den kuenstlichen Daten ergaeben etwas anderes.
    buchmacher = vorhersagen[abschlusstest.BUCHMACHER]
    assert buchmacher == pytest.approx(np.tile([0.5, 0.25, 0.25], (380, 1)))


def test_buchmacher_ohne_marge_in_der_reihenfolge_h_d_a():
    # 1/2 + 1/4 + 1/2.5 = 0.5 + 0.25 + 0.4 = 1.15, also 15 % Marge. Drei verschiedene
    # Werte, damit eine vertauschte Reihenfolge auffaellt. Ohne Pinnacle-Spalten.
    spiele = pd.DataFrame({"AvgA": [2.5], "AvgH": [2.0], "AvgD": [4.0]})
    p = abschlusstest.buchmacher_vorhersagen(abschlusstest.mit_durchschnittsquoten(spiele))
    assert p[0] == pytest.approx([0.5 / 1.15, 0.25 / 1.15, 0.4 / 1.15])


def test_spiel_ohne_durchschnittsquote_faellt_fuer_alle_modelle_weg(monkeypatch):
    # Spiel 1 hat keine Durchschnittsquote. Spiel 2 hat nur keine Pinnacle-Quote und
    # muss bleiben.
    spiele = pd.DataFrame({"FTR": ["H", "D", "A"],
                           "AvgH": [2.0, np.nan, 2.0], "AvgD": [4.0, 4.0, 4.0],
                           "AvgA": [4.0, 4.0, 4.0],
                           "PSH": [3.0, 3.0, np.nan], "PSD": 3.0, "PSA": 3.0})
    testspiele = abschlusstest.mit_durchschnittsquoten(spiele)
    p = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8], [0.2, 0.2, 0.6]])
    vorhersagen = {name: p for name in abschlusstest.MODELLE}
    vorhersagen[abschlusstest.BUCHMACHER] = abschlusstest.buchmacher_vorhersagen(testspiele)

    monkeypatch.setattr(abschlusstest, "berechne_vorhersagen",
                        lambda alle_spiele, saison: (testspiele, vorhersagen))
    zeilen, antworten, bewertet, weggefallen = abschlusstest.werte_aus(None, "2627")
    assert (bewertet, weggefallen) == (2, 1)
    assert [(name, anzahl) for _, name, anzahl, *_ in zeilen] == [
        (name, 2) for name in abschlusstest.MODELLE]
    # Die Antworten muessen dieselben zwei Spiele benutzen wie die Tabelle.
    gefiltert = {name: p[[True, False, True]] for name, p in vorhersagen.items()}
    wahr = np.array([[1, 0, 0], [0, 0, 1]])
    assert antworten == abschlusstest.beantworte_fragen(gefiltert, wahr)
    # Accuracy 1.0, weil die beiden uebrigen Spiele richtig getippt sind.
    assert zeilen[0][3] == 1.0


# ---------------------------------------------------------------------------
# Deutung und Richtung der vier Differenzen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mittel, bereich, satz", [
    (-0.5, 0.25, "X ist messbar besser als Y."),
    (0.5, 0.25, "X ist messbar schlechter als Y."),
    (0.1, 0.25, "Kein messbarer Unterschied."),
    (-0.1, 0.25, "Kein messbarer Unterschied."),
    # Der Bereich endet genau bei 0 und enthaelt sie damit.
    (-0.25, 0.25, "Kein messbarer Unterschied."),
    (0.25, 0.25, "Kein messbarer Unterschied."),
])
def test_deutung(mittel, bereich, satz):
    assert abschlusstest.deutung("X", "Y", mittel, bereich) == satz


def test_die_vier_differenzen_haben_die_richtige_richtung():
    # Jedes Modell gibt dem echten Ausgang immer dieselbe Wahrscheinlichkeit. Der
    # Log-Loss pro Spiel ist dann -ln(p) und jede Differenz von Hand berechenbar.
    wahr = np.tile([1.0, 0.0, 0.0], (4, 1))
    p_echt = {abschlusstest.BASISLINIE: 0.2, abschlusstest.POISSON_A: 0.4,
              abschlusstest.POISSON_ZEIT: 0.5, abschlusstest.REGRESSION: 0.3,
              abschlusstest.BUCHMACHER: 0.8}
    vorhersagen = {name: np.tile([p, 1 - p, 0.0], (4, 1)) for name, p in p_echt.items()}

    texte = abschlusstest.beantworte_fragen(vorhersagen, wahr)
    erwartet = [
        ("Poisson A (Aktuell + Vorsaison) minus Basislinie (Haeufigkeiten)", np.log(0.2 / 0.4),
         "Poisson A ist messbar besser als die Basislinie."),
        ("Poisson A (Aktuell + Vorsaison) minus Buchmacher (Durchschnittsquoten)",
         np.log(0.8 / 0.4), "Poisson A ist messbar schlechter als der Buchmacher."),
        ("Poisson zeitgewichtet (H = 540) minus Poisson A (Aktuell + Vorsaison)",
         np.log(0.4 / 0.5), "Poisson zeitgewichtet ist messbar besser als Poisson A."),
        ("Logistische Regression minus Poisson zeitgewichtet (H = 540)", np.log(0.5 / 0.3),
         "Die logistische Regression ist messbar schlechter als Poisson zeitgewichtet."),
    ]
    assert texte == [f"{titel}: {wert:+.4f} +/- 0.0000. {satz}"
                     for titel, wert, satz in erwartet]


def test_grosse_streuung_ergibt_keinen_messbaren_unterschied():
    # Poisson A ist mal viel besser und mal viel schlechter als die Basislinie. Der
    # Mittelwert ist nicht 0, der Bereich darum herum aber viel breiter.
    wahr = np.tile([1.0, 0.0, 0.0], (4, 1))
    gleich = np.tile([0.4, 0.6, 0.0], (4, 1))
    vorhersagen = {name: gleich for name in abschlusstest.MODELLE}
    vorhersagen[abschlusstest.POISSON_A] = np.array(
        [[0.9, 0.1, 0.0], [0.2, 0.8, 0.0], [0.9, 0.1, 0.0], [0.3, 0.7, 0.0]])

    assert abschlusstest.beantworte_fragen(vorhersagen, wahr)[0].endswith(
        "Kein messbarer Unterschied.")


# ---------------------------------------------------------------------------
# Kompletter Lauf
# ---------------------------------------------------------------------------

def test_endgueltiger_lauf_schreibt_einmal_und_nie_wieder(ordner, capsys):
    def eine_quote_fehlt(spiele):
        spiele.loc[7, "AvgD"] = np.nan
        return spiele
    aendere_testsaison(ordner, eine_quote_fehlt)
    vorher = alle_dateien(ordner)

    abschlusstest.main(["--endgueltig"])
    nachher = alle_dateien(ordner)
    # Genau eine neue Datei, auch keine vergessene temporaere.
    assert set(nachher) - set(vorher) == {abschlusstest.ERGEBNIS_PFAD}

    text = abschlusstest.ERGEBNIS_PFAD.read_text(encoding="utf-8")
    assert f"Datum des Tests: {pd.Timestamp.today():%d.%m.%Y}" in text
    assert "Saison: 2026/27" in text
    assert "379 Spiele bewertet, 1 ohne Durchschnittsquoten" in text
    assert "trainiert auf 2022/23, 2023/24, 2024/25, 2025/26" in text
    assert "TESTPLAN.md" in text
    assert "nicht direkt mit den frueheren Pinnacle-Werten vergleichbar" in text
    for name in abschlusstest.MODELLE:
        assert f"| 2026/27 | {name} | 379 |" in text

    # Konsole und Datei muessen dieselben vier Antworten zeigen.
    ausgabe = capsys.readouterr().out
    assert "ABSCHLUSSTEST auf 2026/27" in ausgabe
    antworten = [zeile.strip() for zeile in ausgabe.splitlines() if " minus " in zeile]
    assert len(antworten) == 4
    for antwort in antworten:
        assert antwort in text

    with pytest.raises(SystemExit, match="existiert schon"):
        abschlusstest.main(["--endgueltig"])
    assert alle_dateien(ordner) == nachher


def test_absturz_beim_schreiben_hinterlaesst_keine_datei(tmp_path, monkeypatch):
    def kaputt(*args):
        raise OSError("Platte voll")

    monkeypatch.setattr(abschlusstest.os, "replace", kaputt)
    with pytest.raises(OSError):
        abschlusstest.schreibe_in_einem_schritt(tmp_path / "ergebnis.md", "Text")
    assert alle_dateien(tmp_path) == {}


def test_ohne_gespeicherte_datei_wird_kein_ergebnis_gezeigt(ordner, monkeypatch, capsys):
    # Sonst koennte man das Ergebnis sehen und den Test trotzdem noch einmal starten.
    def kaputt(*args):
        raise OSError("Platte voll")

    monkeypatch.setattr(abschlusstest.os, "replace", kaputt)
    with pytest.raises(OSError):
        abschlusstest.main(["--endgueltig"])
    assert capsys.readouterr().out == ""


def test_auswahl_in_ml_modell_lehnt_die_testsaison_weiter_ab(ordner):
    # berechne_merkmale() nimmt 2026/27 jetzt an. Die Auswahl darf das nie.
    spiele, _ = daten.lade_saisons(ALLE)
    with pytest.raises(AssertionError, match="Unerlaubte Saison"):
        ml_modell.waehle_kombination(spiele)
