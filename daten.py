# daten.py
# Alles zum Laden und Aufbereiten der Spieldaten.
#
# Warum eine eigene Datei? Die App und die Backtests brauchen dieselben Schritte
# (CSV einlesen, Datum umwandeln, Auf- und Absteiger finden). Stehen sie nur
# einmal hier, rechnen beide garantiert auf gleich aufbereiteten Daten, und die
# App muss nichts aus den Backtest-Skripten importieren.
#
# Voraussetzung: Die Daten sind geladen (python3 lade_daten.py).

import pandas as pd

# Warum stehen Saison-Liste und Ordner in lade_daten.py und nicht hier? Das
# Download-Skript soll auch ohne pandas laufen, es darf diese Datei also nicht
# importieren.
from lade_daten import ALLE_SAISONS, DATEN_ORDNER


def saison_name(saison):
    """Macht aus dem Kurzformat "2324" die lesbare Form "2023/24"."""
    return f"20{saison[:2]}/{saison[2:]}"


def vorsaison(saison):
    """
    Gibt die Saison direkt vor der uebergebenen zurueck, z.B. "2324" -> "2223".

    Gesucht wird in ALLE_SAISONS. Das passt auch fuer die Backtests, weil ihre
    Saisons dort in derselben Reihenfolge stehen.

    Fuer die erste Saison gibt es keine. Ohne den Abbruch kaeme ALLE_SAISONS[-1]
    heraus, und das ist in Python der LETZTE Eintrag: Als "Vorsaison" wuerde
    unbemerkt eine Saison aus der Zukunft benutzt.
    """
    position = ALLE_SAISONS.index(saison)
    if position == 0:
        raise ValueError(f"Vor {saison_name(saison)} ist keine Saison geladen.")
    return ALLE_SAISONS[position - 1]


def lies_datum(datumstexte):
    """
    Wandelt die Datumsspalte in echte Daten um und gibt zusaetzlich zurueck,
    welches Format erkannt wurde.

    Warum umwandeln? Das Datum steht als Text in der CSV. Als Text sortiert
    waere "01/02/2024" vor "11/08/2023". format=... legt fest, dass der Tag
    zuerst kommt.

    Warum zwei Formate? Die meisten Dateien von football-data.co.uk benutzen
    eine vierstellige Jahreszahl (TT/MM/JJJJ), aeltere teils eine zweistellige
    (TT/MM/JJ). Deshalb wird hier zuerst das vierstellige Format probiert und
    nur, wenn das scheitert, das zweistellige. Passt keins von beiden (oder sind
    die Formate innerhalb einer Datei gemischt), bricht das Programm mit einem
    Fehler ab, statt Daten falsch zu lesen.
    """
    try:
        return pd.to_datetime(datumstexte, format="%d/%m/%Y"), "TT/MM/JJJJ"
    except ValueError:
        return pd.to_datetime(datumstexte, format="%d/%m/%y"), "TT/MM/JJ"


def lade_saisons(saisons):
    """
    Liest die Dateien der uebergebenen Saisons ein und haengt sie zu EINER
    Tabelle zusammen, nach Datum sortiert. Jedes Spiel bekommt eine Spalte
    "saison" (z.B. "2324") und "datum".

    Gibt die Tabelle und ein Dictionary mit dem erkannten Datumsformat pro
    Saison zurueck (fuer den Datencheck in backtest_saisons.py).
    """
    teile = []
    formate = {}

    for saison in saisons:
        spiele = pd.read_csv(DATEN_ORDNER / f"E0_{saison}.csv")

        # Dateien einer laufenden Saison enden manchmal mit Zeilen, die nur aus
        # Kommas bestehen. Ohne diesen Schritt gaebe es ein Team namens "nan".
        spiele = spiele.dropna(subset=["HomeTeam", "AwayTeam"])

        spiele["datum"], formate[saison] = lies_datum(spiele["Date"])
        spiele["saison"] = saison
        teile.append(spiele)

    # pd.concat haengt die Tabellen untereinander. ignore_index=True vergibt
    # neue, durchgehende Zeilennummern - wichtig, weil jede Datei wieder bei
    # 0 anfaengt und die Nummern sonst doppelt vorkaemen.
    alle_spiele = pd.concat(teile, ignore_index=True)

    # Nach Datum sortieren und neu durchnummerieren. kind="stable" behaelt bei
    # gleichem Datum die Reihenfolge aus der Datei bei, damit das Ergebnis immer
    # gleich ist.
    alle_spiele = alle_spiele.sort_values("datum", kind="stable").reset_index(drop=True)

    return alle_spiele, formate


def ins_modellformat(spiele):
    """
    Bringt Spiele in genau das Format, das model.berechne_staerken() erwartet:
    vier Spalten mit deutschen Namen.

    Die CSV hat ueber 100 Spalten - die meisten (Wettquoten, Karten, ...)
    interessieren das Modell nicht:
      HomeTeam = Heimteam
      AwayTeam = Auswaertsteam
      FTHG     = Full Time Home Goals (Endstand Heimtore)
      FTAG     = Full Time Away Goals (Endstand Auswaertstore)
    """
    spiele = spiele[["HomeTeam", "AwayTeam", "FTHG", "FTAG"]]
    spiele = spiele.rename(columns={
        "HomeTeam": "heim",
        "AwayTeam": "auswaerts",
        "FTHG": "heimtore",
        "FTAG": "auswaertstore",
    })
    return spiele


def teams_der_saison(alle_spiele, saison):
    """
    Alle Teams einer Saison als Menge (set).

    Heim- UND Auswaertsteams, weil in einer gerade begonnenen Saison manche Teams
    noch kein Heimspiel hatten. Sie wuerden sonst als Absteiger gelten.
    """
    spiele = alle_spiele[alle_spiele["saison"] == saison]
    return set(spiele["HomeTeam"]) | set(spiele["AwayTeam"])


def auf_und_absteiger(alle_spiele, saison):
    """
    Vergleicht eine Saison mit ihrer Vorsaison.
      Aufsteiger = Teams, die jetzt dabei sind, in der Vorsaison aber nicht.
      Absteiger  = Teams aus der Vorsaison, die jetzt nicht mehr dabei sind.

    Ist das ein Datenleck? Nein: Welche Teams in einer Saison spielen, steht
    vor dem ersten Spieltag fest. Es werden keine Ergebnisse benutzt.
    """
    jetzt = teams_der_saison(alle_spiele, saison)
    vorher = teams_der_saison(alle_spiele, vorsaison(saison))
    aufsteiger = sorted(jetzt - vorher)     # Mengen-Differenz: in jetzt, nicht in vorher
    absteiger = sorted(vorher - jetzt)
    return aufsteiger, absteiger
