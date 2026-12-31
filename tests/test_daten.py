# Tests fuer daten.py. Eigene Mini-Dateien liegen in tmp_path, einem Ordner,
# den pytest fuer jeden Test neu ausserhalb des Projekts anlegt.

import pandas as pd
import pytest

import daten


def test_saison_name():
    assert daten.saison_name("2324") == "2023/24"


def test_vorsaison():
    assert daten.vorsaison("2324") == "2223"


def test_vorsaison_der_ersten_saison_wirft_valueerror():
    with pytest.raises(ValueError, match="2021/22"):
        daten.vorsaison("2122")


def test_lies_datum_erkennt_beide_formate():
    lang, format_lang = daten.lies_datum(pd.Series(["02/01/2024"]))
    kurz, format_kurz = daten.lies_datum(pd.Series(["02/01/24"]))
    # Der Tag steht vorne: 2. Januar, nicht 1. Februar.
    assert lang[0] == kurz[0] == pd.Timestamp(2024, 1, 2)
    assert (format_lang, format_kurz) == ("TT/MM/JJJJ", "TT/MM/JJ")


def test_lade_saisons_sortiert_und_laesst_leere_zeilen_weg(tmp_path, monkeypatch):
    kopf = "Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
    (tmp_path / "E0_2223.csv").write_text(kopf + "05/05/2023,C,A,0,0\n01/09/2022,A,C,1,0\n")
    (tmp_path / "E0_2324.csv").write_text(kopf + "01/09/2023,B,A,2,1\n,,,,\n")
    monkeypatch.setattr(daten, "DATEN_ORDNER", tmp_path)

    spiele, formate = daten.lade_saisons(["2223", "2324"])

    assert list(spiele["HomeTeam"]) == ["A", "C", "B"]
    assert list(spiele["saison"]) == ["2223", "2223", "2324"]
    assert list(spiele.index) == [0, 1, 2]
    assert formate == {"2223": "TT/MM/JJJJ", "2324": "TT/MM/JJJJ"}


def test_ins_modellformat_waehlt_und_benennt_die_spalten():
    spiele = pd.DataFrame({"Date": ["x"], "FTAG": [1], "FTHG": [2],
                           "AwayTeam": ["B"], "HomeTeam": ["A"]})
    ergebnis = daten.ins_modellformat(spiele)
    assert ergebnis.to_dict("records") == [
        {"heim": "A", "auswaerts": "B", "heimtore": 2, "auswaertstore": 1}]


def test_auf_und_absteiger():
    # Neu hatte erst ein Auswaertsspiel und muss trotzdem erkannt werden,
    # genauso wie Bleibt2 nicht als Absteiger gelten darf.
    spiele = pd.DataFrame({
        "saison":   ["2223", "2223", "2324", "2324"],
        "HomeTeam": ["Bleibt", "Bleibt2", "Bleibt", "Bleibt"],
        "AwayTeam": ["Alt", "Alt", "Neu", "Bleibt2"],
    })
    assert daten.auf_und_absteiger(spiele, "2324") == (["Neu"], ["Alt"])
