# Tests fuer abzeichen.py und die Anzeige der Abzeichen auf beiden Seiten.
# Der Wappen-Ordner wird immer durch einen leeren ersetzt. Sonst haengt das
# Ergebnis davon ab, ob auf dem Rechner echte Wappen liegen.

from pathlib import Path

import pytest
from markupsafe import escape

import abzeichen
import app

# Vor den Tests gemerkt, weil ordner() den Pfad gleich ersetzt.
ECHTER_ORDNER = abzeichen.WAPPEN_ORDNER


@pytest.fixture(autouse=True)
def ordner(monkeypatch, tmp_path):
    monkeypatch.setattr(abzeichen, "WAPPEN_ORDNER", tmp_path)
    return tmp_path


def test_jedes_team_der_saison_hat_ein_eigenes_kuerzel():
    # Faellt auf, wenn nach einem Saisonwechsel ein Aufsteiger fehlt.
    assert set(app.teams) <= set(abzeichen.ABZEICHEN)
    kuerzel = [eintrag[0] for eintrag in abzeichen.ABZEICHEN.values()]
    assert len(set(kuerzel)) == len(kuerzel)


@pytest.mark.parametrize("datei", ["ARS.png", "ARS.svg"])
def test_wappen_nur_wenn_die_datei_da_ist(ordner, datei):
    assert abzeichen.abzeichen_fuer("Arsenal")["wappen"] is None
    (ordner / datei).touch()
    assert abzeichen.abzeichen_fuer("Arsenal")["wappen"] == f"wappen/{datei}"
    assert abzeichen.abzeichen_fuer("Chelsea")["wappen"] is None


def test_echter_ordner_wird_ausgeliefert_und_von_git_ignoriert():
    # Flask liefert nur Dateien aus static/ aus. Laege der Ordner woanders, blieben
    # die Wappen in der App unsichtbar.
    assert ECHTER_ORDNER == Path(app.app.static_folder) / "wappen"
    gitignore = Path(app.app.root_path, ".gitignore").read_text(encoding="utf-8")
    assert "static/wappen/" in gitignore.splitlines()


def test_fehlender_ordner_und_unbekanntes_team(monkeypatch, ordner):
    monkeypatch.setattr(abzeichen, "WAPPEN_ORDNER", ordner / "gibt-es-nicht")
    neu = abzeichen.abzeichen_fuer("Neuling")
    assert neu["kuerzel"] == "NEU"
    assert neu["wappen"] is None


def test_startseite_bietet_jedes_team_in_beiden_gruppen_an():
    seite = app.app.test_client().get("/").text
    # Nach Gruppen getrennt, damit ein vertauschter Titel auffaellt.
    _, heim, auswaerts = seite.split("<fieldset>")
    for gruppe, feld, titel in [(heim, "heim", "Heimteam"),
                                (auswaerts, "auswaerts", "Auswärtsteam")]:
        assert f"<legend>{titel}</legend>" in gruppe
        assert gruppe.count('type="radio"') == len(app.teams)
        for team in app.teams:
            # escape(), weil der Apostroph in Nott'm Forest im HTML maskiert ist.
            assert gruppe.count(f'name="{feld}" value="{escape(team)}"') == 1
    # Genau eine Vorauswahl pro Gruppe, und nicht zweimal dasselbe Team.
    assert seite.count(" checked>") == 2
    assert f'name="heim" value="{app.teams[0]}" checked' in seite
    assert f'name="auswaerts" value="{app.teams[1]}" checked' in seite


def test_seiten_zeigen_wappen_oder_abzeichen(ordner):
    (ordner / "ARS.png").touch()
    client = app.app.test_client()
    formular = {"heim": "Arsenal", "auswaerts": "Chelsea"}
    for seite in [client.get("/").text, client.post("/vorhersage", data=formular).text]:
        # Je zweimal: in beiden Gruppen, auf der Ergebnisseite oben und in der Tabelle.
        # alt="" und aria-hidden, damit Screenreader kein Team doppelt vorlesen.
        assert seite.count('src="/static/wappen/ARS.png" alt=""') == 2
        assert ">ARS</span>" not in seite
        assert seite.count(">CHE</span>") == 2
        assert seite.count('class="abzeichen" aria-hidden="true"') == seite.count('class="abzeichen"')


def test_ergebnisseite_zeigt_das_abzeichen_neben_dem_richtigen_team():
    formular = {"heim": "Arsenal", "auswaerts": "Chelsea"}
    seite = app.app.test_client().post("/vorhersage", data=formular).text
    for text in ["ARS</span> Arsenal", "CHE</span> Chelsea",
                 "ARS</span> Heimsieg (Arsenal)", "CHE</span> Auswärtssieg (Chelsea)"]:
        assert text in seite
