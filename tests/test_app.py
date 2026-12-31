# Tests fuer app_modell.py und die Flask-Routen in app.py.
# Der Import von app liest die echten Daten der laufenden Saison (nur lesend).

import pandas as pd
import pytest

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
    assert f'<option value="{HEIM}">' in antwort.text
    assert "Datenstand:" in antwort.text


def test_gueltige_vorhersage():
    antwort = sende(heim=HEIM, auswaerts=AUSWAERTS)
    assert antwort.status_code == 200
    assert f"Heimsieg ({HEIM})" in antwort.text
    assert f"Auswärtssieg ({AUSWAERTS})" in antwort.text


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
