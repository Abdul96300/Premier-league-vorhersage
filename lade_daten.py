# lade_daten.py
# Laedt die Premier-League-Ergebnisse mehrerer Saisons von football-data.co.uk
# und speichert sie als data/saisons/E0_<SAISON>.csv.
#
# Warum ein eigenes Skript? So ist nachvollziehbar und wiederholbar, woher die
# Daten kommen. Wer das Projekt neu aufsetzt, muss nur dieses Skript starten,
# statt die Dateien von Hand herunterzuladen.
#
# Start:
#   python3 lade_daten.py            laedt fehlende Saisons und die laufende
#   python3 lade_daten.py --aktuell  laedt nur die laufende Saison neu
#   python3 lade_daten.py --alle     laedt alle Saisons neu, auch vorhandene

import argparse
import os
import urllib.request
from pathlib import Path

# Saisons im Kurzformat von football-data.co.uk: "2122" = Saison 2021/22.
#
# Bewusst NICHT dabei: 2019/20 und 2020/21. In diesen Corona-Saisons wurde
# (ganz oder groesstenteils) ohne Zuschauer gespielt, und der Heimvorteil war
# fast verschwunden. Das Modell lernt den Heimvorteil aber aus den Daten
# (liga_heim_schnitt gegen liga_auswaerts_schnitt). Diese Saisons wuerden ihn
# fuer normale Spiele mit Publikum falsch einschaetzen.
#
# Zeitliche Reihenfolge, weil die "Vorsaison" einer Saison der Eintrag direkt
# davor ist (siehe vorsaison() in daten.py).
ALLE_SAISONS = ["2122", "2223", "2324", "2425", "2526", "2627"]

# Die laufende Saison ist immer der letzte Eintrag der Liste. So muss man im
# naechsten Sommer nur die Liste oben ergaenzen und nicht zwei Stellen pflegen.
AKTUELLE_SAISON = ALLE_SAISONS[-1]

# {saison} wird spaeter durch den Saison-Code ersetzt, z.B. .../2324/E0.csv.
# E0 ist bei football-data.co.uk das Kuerzel fuer die Premier League.
URL_MUSTER = "https://www.football-data.co.uk/mmz4281/{saison}/E0.csv"

# Relativ zu dieser Datei und nicht zum aktuellen Ordner. Sonst wuerden die Daten
# beim Start aus einem anderen Ordner dort landen.
DATEN_ORDNER = Path(__file__).resolve().parent / "data" / "saisons"


def zu_ladende_saisons(nur_aktuelle=False, alle=False):
    """
    Entscheidet, welche Saisons heruntergeladen werden.

    Warum werden vorhandene alte Saisons uebersprungen? Nur die laufende Saison
    bekommt jede Woche neue Spiele. Die alten Dateien sind die Grundlage der
    Backtests und sollen unberuehrt bleiben: Wuerde die Quelle dort nachtraeglich
    etwas aendern, kaemen in den Backtests ploetzlich andere Zahlen heraus. Wer
    das bewusst will, benutzt --alle.
    """
    if nur_aktuelle:
        return [AKTUELLE_SAISON]
    if alle:
        return ALLE_SAISONS

    saisons = []
    for saison in ALLE_SAISONS:
        vorhanden = (DATEN_ORDNER / f"E0_{saison}.csv").exists()
        if saison == AKTUELLE_SAISON or not vorhanden:
            saisons.append(saison)
    return saisons


def lade_saison(saison):
    """
    Laedt eine Saison herunter, prueft grob den Inhalt und speichert sie.
    Gibt den Dateipfad zurueck.
    """
    url = URL_MUSTER.format(saison=saison)
    ziel = DATEN_ORDNER / f"E0_{saison}.csv"

    # Datei herunterladen. read() liefert die rohen Bytes der Antwort.
    with urllib.request.urlopen(url, timeout=30) as antwort:
        inhalt = antwort.read()

    # Plausibilitaetscheck: Eine echte Datei von football-data.co.uk beginnt
    # mit der Spalte "Div" (Division). Kommt stattdessen z.B. eine HTML-
    # Fehlerseite zurueck, wollen wir das sofort merken - und nicht erst
    # spaeter im Backtest mit einer unverstaendlichen Fehlermeldung.
    # Manche Dateien beginnen mit einem unsichtbaren Zeichen (BOM, Byte Order
    # Mark), deshalb wird das vor dem Vergleich entfernt.
    anfang = inhalt[:20].removeprefix(b"\xef\xbb\xbf")
    if not anfang.startswith(b"Div,"):
        raise ValueError(f"{url} sieht nicht wie eine football-data-CSV aus: {anfang!r}")

    # Eine Datei nur mit Kopfzeile wuerde die vorhandenen Spiele loeschen.
    if len(inhalt.splitlines()) < 2:
        raise ValueError(f"{url} enthaelt keine Spiele.")

    # Zielordner anlegen, falls er noch nicht existiert.
    os.makedirs(DATEN_ORDNER, exist_ok=True)

    # Zuerst in eine temporaere Datei schreiben und sie erst am Ende umbenennen.
    # os.replace() ersetzt die alte Datei in einem einzigen Schritt. Bricht das
    # Programm beim Schreiben ab, ist die alte CSV deshalb noch vollstaendig da.
    # Die temporaere Datei liegt im selben Ordner, weil os.replace() nicht
    # zwischen verschiedenen Laufwerken umbenennen kann.
    temporaer = DATEN_ORDNER / f"E0_{saison}.csv.tmp"
    try:
        # "wb" = als Bytes schreiben, also genau so speichern, wie die Datei ankam.
        with open(temporaer, "wb") as datei:
            datei.write(inhalt)
        os.replace(temporaer, ziel)
    finally:
        # Nach os.replace() gibt es sie nicht mehr, nach einem Fehler schon.
        temporaer.unlink(missing_ok=True)

    return ziel


if __name__ == "__main__":
    # argparse liest die Argumente aus der Kommandozeile. Warum nicht einfach
    # selbst in sys.argv nachsehen? Bei einem Tippfehler (z.B. "--aktuel")
    # bricht argparse mit einer Meldung ab, statt dass unbemerkt etwas anderes
    # geladen wird. allow_abbrev=False, weil argparse Abkuerzungen von
    # sich aus erlaubt und "--aktuel" sonst stillschweigend durchginge.
    parser = argparse.ArgumentParser(description="Laedt Premier-League-Ergebnisse.",
                                     allow_abbrev=False)
    # Beide Optionen zusammen ergeben keinen Sinn, argparse lehnt das dann ab.
    auswahl = parser.add_mutually_exclusive_group()
    auswahl.add_argument("--aktuell", action="store_true",
                         help="nur die laufende Saison neu laden")
    auswahl.add_argument("--alle", action="store_true",
                         help="alle Saisons neu laden, auch schon vorhandene")
    argumente = parser.parse_args()

    saisons = zu_ladende_saisons(argumente.aktuell, argumente.alle)

    # Uebersprungene Saisons nennen, damit niemand glaubt, sie waeren gerade neu
    # geladen worden. Bei --aktuell ist das schon durch die Option klar.
    if not argumente.aktuell:
        for saison in ALLE_SAISONS:
            if saison not in saisons:
                print(f"{saison}: schon vorhanden, nicht neu geladen (neu laden mit --alle)")

    for saison in saisons:
        pfad = lade_saison(saison)
        groesse_kb = os.path.getsize(pfad) / 1024
        print(f"{saison}: gespeichert als {pfad} ({groesse_kb:.0f} KB)")
