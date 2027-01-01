# Tests fuer app_modell.py und die Flask-Routen in app.py.
# Der Import von app liest die echten Daten der laufenden Saison (nur lesend).

import pandas as pd
import pytest
from test_llm import FalscheAntwort, antwort_mit, ersetze_dienst, teams_json

import app
import app_modell


def spiele_mit_teams(anzahl):
    """Laufende Saison, in der genau so viele Teams je ein Spiel hatten."""
    namen = [f"Team {nummer}" for nummer in range(anzahl)]
    return pd.DataFrame({
        "saison": app_modell.AKTUELLE_SAISON,
        "HomeTeam": namen[::2], "AwayTeam": namen[1::2],
        "FTHG": 1, "FTAG": 0,
    })


@pytest.mark.parametrize("anzahl, meldung", [(18, "erst 18 von 20"), (22, "22 statt 20")])
def test_app_modell_bricht_bei_falscher_anzahl_teams_ab(monkeypatch, anzahl, meldung):
    monkeypatch.setattr(app_modell, "lade_app_spiele", lambda: spiele_mit_teams(anzahl))
    with pytest.raises(ValueError, match=meldung):
        app_modell.baue_app_modell()


def test_spiele_ohne_ergebnis_zaehlen_nicht(monkeypatch):
    spiele = pd.DataFrame({"HomeTeam": ["A", "B"], "FTHG": [1, None], "FTAG": [0, None]})
    monkeypatch.setattr(app_modell, "lade_saisons", lambda saisons: (spiele, {}))
    assert list(app_modell.lade_app_spiele()["HomeTeam"]) == ["A"]


# ---------------------------------------------------------------------------
# Flask. test_client() schickt Anfragen, ohne einen Server zu starten.
# ---------------------------------------------------------------------------

HEIM, AUSWAERTS = app.teams[0], app.teams[1]


def sende(**formular):
    return app.app.test_client().post("/vorhersage", data=formular)


def test_startseite():
    antwort = app.app.test_client().get("/")
    assert antwort.status_code == 200
    assert f'name="heim" value="{HEIM}" checked' in antwort.text
    assert "Datenstand:" in antwort.text


def test_gueltige_vorhersage():
    antwort = sende(heim=HEIM, auswaerts=AUSWAERTS)
    assert antwort.status_code == 200
    assert f"Heimsieg ({HEIM})" in antwort.text
    assert f"Auswärtssieg ({AUSWAERTS})" in antwort.text


@pytest.mark.parametrize("p_heim, p_remis, p_auswaerts, tipp", [
    (0.5, 0.3, 0.2, ("Heimsieg", 0.5)),
    (0.3, 0.4, 0.3, ("Unentschieden", 0.4)),
    (0.2, 0.3, 0.5, ("Auswärtssieg", 0.5)),
])
def test_tipp_ist_der_wahrscheinlichste_ausgang(p_heim, p_remis, p_auswaerts, tipp):
    ergebnis = {"p_heimsieg": p_heim, "p_remis": p_remis, "p_auswaertssieg": p_auswaerts}
    assert app.waehle_tipp(ergebnis) == tipp


# Erfundene Vorhersagen statt echter Teams: Mit neuen Spielen aendern sich die
# Zahlen, und der Test wuerde irgendwann ohne Fehler im Code rot.
@pytest.mark.parametrize("p_heim, p_remis, erstes, tipp, mit_erklaerung", [
    (0.444, 0.256, (1, 1, 0.12), "Tipp: Heimsieg (44.4 %)", True),
    (0.300, 0.256, (1, 1, 0.12), "Tipp: Auswärtssieg (44.4 %)", True),
    (0.362, 0.340, (0, 0, 0.18), "Tipp: Heimsieg (36.2 %)", True),
    (0.651, 0.207, (1, 0, 0.12), "Tipp: Heimsieg (65.1 %)", False),
    (0.300, 0.400, (0, 0, 0.30), "Tipp: Unentschieden (40.0 %)", False),
])
def test_ergebnisseite_zeigt_tipp_und_erklaerung(monkeypatch, p_heim, p_remis, erstes,
                                                 tipp, mit_erklaerung):
    vorhersage = {
        "erwartete_heimtore": 1.5, "erwartete_auswaertstore": 1.2,
        "p_heimsieg": p_heim, "p_remis": p_remis, "p_auswaertssieg": 1 - p_heim - p_remis,
        # Das 2:2 auf Platz 2 darf die Erklaerung nicht ausloesen.
        "top_ergebnisse": [erstes, (2, 2, 0.05)],
    }
    monkeypatch.setattr(app.model, "vorhersage", lambda *_: vorhersage)
    seite = sende(heim=HEIM, auswaerts=AUSWAERTS).text
    assert tipp in seite
    assert (f"Warum steht {erstes[0]} : {erstes[1]} oben" in seite) == mit_erklaerung


def test_gleiches_team():
    assert "zwei verschiedene Teams" in sende(heim=HEIM, auswaerts=HEIM).text


def test_unbekanntes_team():
    assert "Unbekanntes Team" in sende(heim=HEIM, auswaerts="FC Gibtsnicht").text


def test_absteiger_wird_abgelehnt():
    # Absteiger stehen im Modell, spielen aber nicht in der laufenden Saison.
    absteiger = sorted(set(app.modell["staerken"]) - set(app.teams))
    assert len(absteiger) == 3
    assert "Unbekanntes Team" in sende(heim=HEIM, auswaerts=absteiger[0]).text


def test_fehlendes_team():
    antwort = sende(heim=HEIM)
    assert antwort.status_code == 200
    assert "Bitte ein Heimteam und ein Auswärtsteam" in antwort.text


# ---------------------------------------------------------------------------
# Fragen in eigenen Worten. ersetze_dienst() setzt einen erfundenen Key und
# ersetzt requests.post, es geht also keine Anfrage ins Netz.
# ---------------------------------------------------------------------------

FRAGEFELD = 'name="frage"'


def stelle(frage):
    return app.app.test_client().post("/frage", data={"frage": frage})


def ab_dem_tipp(antwort):
    """Der Teil der Ergebnisseite mit den Zahlen, ohne die Zeile "Verstanden als"."""
    return antwort.text.split('<p class="tipp">')[1]


def test_ohne_key_kein_fragefeld():
    assert FRAGEFELD not in app.app.test_client().get("/").text

    antwort = stelle("Wer gewinnt Arsenal gegen Chelsea?")
    assert antwort.status_code == 200
    assert "kein API-Key" in antwort.text
    assert FRAGEFELD not in antwort.text
    assert f'name="heim" value="{HEIM}" checked' in antwort.text


def test_nach_einem_auswahl_fehler_bleibt_das_fragefeld(monkeypatch):
    ersetze_dienst(monkeypatch, antwort_mit(""))
    antwort = sende(heim=HEIM, auswaerts=HEIM)
    assert "zwei verschiedene Teams" in antwort.text
    assert FRAGEFELD in antwort.text


def test_mit_key_fragefeld_und_hinweis(monkeypatch):
    ersetze_dienst(monkeypatch, antwort_mit(""))
    seite = app.app.test_client().get("/").text
    assert FRAGEFELD in seite
    assert "wird an KI:connect.nrw geschickt" in seite


# Beide Richtungen: Waeren Heim und Auswaerts vertauscht, fiele es hier auf.
@pytest.mark.parametrize("heim, auswaerts", [("Arsenal", "Chelsea"), ("Chelsea", "Arsenal")])
def test_frage_liefert_dieselben_zahlen_wie_die_auswahl(monkeypatch, heim, auswaerts):
    ersetze_dienst(monkeypatch, antwort_mit(teams_json(heim, auswaerts)))
    antwort = stelle("Egal, die Antwort ist vorgegeben")
    assert f"Verstanden als: {heim} (Heim) gegen {auswaerts} (Auswärts)" in antwort.text

    auswahl = sende(heim=heim, auswaerts=auswaerts)
    assert ab_dem_tipp(antwort) == ab_dem_tipp(auswahl)
    assert ab_dem_tipp(antwort) != ab_dem_tipp(sende(heim=auswaerts, auswaerts=heim))
    assert "Verstanden als" not in auswahl.text


@pytest.mark.parametrize("frage, meldung", [
    ("", "Bitte eine Frage eingeben"),
    ("   ", "Bitte eine Frage eingeben"),
    ("x" * 201, "Die Frage ist zu lang"),
])
def test_leere_und_zu_lange_fragen_erreichen_das_llm_nicht(monkeypatch, frage, meldung):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    assert meldung in stelle(frage).text
    assert anfragen == []


def test_fehlendes_frage_feld():
    antwort = app.app.test_client().post("/frage", data={})
    assert antwort.status_code == 200
    assert "Bitte eine Frage eingeben" in antwort.text


def test_zu_lange_frage_bleibt_stehen(monkeypatch):
    ersetze_dienst(monkeypatch, antwort_mit(""))
    assert f'value="{"x" * 201}"' in stelle("x" * 201).text


def test_frage_mit_genau_200_zeichen_ist_erlaubt(monkeypatch):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    assert "Verstanden als" in stelle("x" * 200).text
    assert len(anfragen) == 1
    # Beim LLM kommt genau die eingetippte Frage an.
    assert anfragen[0]["json"]["messages"][1]["content"] == "x" * 200


@pytest.mark.parametrize("dienst, meldung", [
    (antwort_mit(teams_json(None, None)), "nicht verstanden"),
    (FalscheAntwort(status=429), "Limit"),
])
def test_nach_einem_fehler_bleibt_die_frage_stehen(monkeypatch, dienst, meldung):
    ersetze_dienst(monkeypatch, dienst)
    antwort = stelle("Bayern gegen Arsenal")
    assert antwort.status_code == 200
    assert meldung in antwort.text
    assert 'value="Bayern gegen Arsenal"' in antwort.text
    assert f'name="heim" value="{HEIM}" checked' in antwort.text


def test_html_in_der_frage_wird_maskiert(monkeypatch):
    ersetze_dienst(monkeypatch, antwort_mit(teams_json(None, None)))
    seite = stelle('"><script>alert(1)</script>').text
    assert "<script>" not in seite
    assert 'value="&#34;&gt;&lt;script&gt;alert(1)&lt;/script&gt;"' in seite
