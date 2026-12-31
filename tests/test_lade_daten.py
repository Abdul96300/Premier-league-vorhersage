# Tests fuer lade_daten.py, ohne echten Download: urlopen() wird durch eine
# eigene Funktion ersetzt, und gespeichert wird nur in tmp_path.

import io

import pytest

import lade_daten


@pytest.fixture
def ordner(tmp_path, monkeypatch):
    """Leerer Zielordner statt data/saisons/."""
    monkeypatch.setattr(lade_daten, "DATEN_ORDNER", tmp_path)
    return tmp_path


def ersetze_download(monkeypatch, inhalt):
    """Jeder Download liefert ab jetzt diesen Inhalt."""
    monkeypatch.setattr(lade_daten.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(inhalt))


def test_vorhandene_alte_saisons_werden_nicht_neu_geladen(ordner):
    for saison in lade_daten.ALLE_SAISONS:
        (ordner / f"E0_{saison}.csv").write_text("alt")
    assert lade_daten.zu_ladende_saisons() == [lade_daten.AKTUELLE_SAISON]


def test_fehlende_alte_saison_wird_geladen(ordner):
    for saison in lade_daten.ALLE_SAISONS:
        (ordner / f"E0_{saison}.csv").write_text("alt")
    (ordner / "E0_2223.csv").unlink()
    assert lade_daten.zu_ladende_saisons() == ["2223", lade_daten.AKTUELLE_SAISON]


def test_optionen_alle_und_aktuell(ordner):
    # Der Ordner ist leer, trotzdem laedt --aktuell nur die laufende Saison.
    assert lade_daten.zu_ladende_saisons(nur_aktuelle=True) == [lade_daten.AKTUELLE_SAISON]

    for saison in lade_daten.ALLE_SAISONS:
        (ordner / f"E0_{saison}.csv").write_text("alt")
    assert lade_daten.zu_ladende_saisons(alle=True) == lade_daten.ALLE_SAISONS


def test_download_ersetzt_die_datei(ordner, monkeypatch):
    (ordner / "E0_2627.csv").write_text("alt")
    ersetze_download(monkeypatch, b"Div,Date\nE0,x\n")
    lade_daten.lade_saison("2627")
    assert (ordner / "E0_2627.csv").read_bytes() == b"Div,Date\nE0,x\n"
    assert [datei.name for datei in ordner.iterdir()] == ["E0_2627.csv"]


def test_fehlender_zielordner_wird_angelegt(ordner, monkeypatch):
    monkeypatch.setattr(lade_daten, "DATEN_ORDNER", ordner / "neu")
    ersetze_download(monkeypatch, b"Div,Date\nE0,x\n")
    assert lade_daten.lade_saison("2627").exists()


@pytest.mark.parametrize("inhalt", [
    b"<html>Fehler</html>",
    b"Division by zero\nFehler\n",   # beginnt mit Div, ist aber keine CSV
    b"Div,Date\n",                   # nur die Kopfzeile, keine Spiele
])
def test_unbrauchbarer_inhalt_laesst_die_alte_datei_stehen(ordner, monkeypatch, inhalt):
    (ordner / "E0_2627.csv").write_text("alt")
    ersetze_download(monkeypatch, inhalt)
    with pytest.raises(ValueError):
        lade_daten.lade_saison("2627")
    assert (ordner / "E0_2627.csv").read_text() == "alt"


def test_abbruch_beim_speichern_laesst_die_alte_datei_stehen(ordner, monkeypatch):
    (ordner / "E0_2627.csv").write_text("alt")
    ersetze_download(monkeypatch, b"Div,Date\nE0,neu\n")

    def abbruch(quelle, ziel):
        raise OSError("Platte voll")

    monkeypatch.setattr(lade_daten.os, "replace", abbruch)
    with pytest.raises(OSError):
        lade_daten.lade_saison("2627")
    assert (ordner / "E0_2627.csv").read_text() == "alt"
    assert [datei.name for datei in ordner.iterdir()] == ["E0_2627.csv"]
