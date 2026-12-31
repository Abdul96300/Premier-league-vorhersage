# app_modell.py
# Baut das Modell, mit dem die App die laufende Saison vorhersagt.
#
# Benutzt wird Fenster A aus dem Backtest: die Vorsaison plus alle bisherigen
# Spiele der laufenden Saison. Im Backtest war das genauso gut wie die
# aufwendigere Zeitgewichtung - dann nimmt man besser das einfachere Verfahren.
#
# Warum eine eigene Datei? app.py soll nur den Web-Teil enthalten, und model.py
# soll unveraendert bleiben, weil die Backtests darauf beruhen. Gerechnet wird
# hier fast nichts neu: Die Funktionen kommen aus model.py, evaluate.py und
# backtest_saisons.py. So sagt die App mit genau dem Verfahren vorher, das im
# Backtest geprueft wurde, und nicht mit einer leicht anderen Kopie.
#
# Voraussetzung: Die Daten sind geladen (python3 lade_daten.py).

import os

import pandas as pd

import model
from backtest_saisons import (
    DATEN_ORDNER,
    ergaenze_aufsteiger,
    lies_datum,
    saison_name,
    teams_der_saison,
)
from evaluate import ins_modellformat
from lade_daten import AKTUELLE_SAISON, SAISONS

# Die Vorsaison ist der Eintrag direkt vor der laufenden Saison.
#
# Warum die Liste aus lade_daten.py und nicht die aus backtest_saisons.py? Die
# Liste dort legt fest, welche Saisons in den Backtests vorkommen. Die laufende
# Saison darf da nicht hinein, sonst wuerden sich die Backtest-Ergebnisse mit
# jedem neuen Spieltag aendern.
VORSAISON = SAISONS[-2]

# So viele Teams spielen in der Premier League.
ANZAHL_TEAMS = 20


def lade_app_spiele():
    """
    Liest Vorsaison und laufende Saison ein und haengt sie zu einer Tabelle
    zusammen. Jedes Spiel bekommt die Spalten "saison" und "datum".

    Warum nicht backtest_saisons.lade_alle_saisons()? Die Funktion laedt immer
    genau die Saisons der Backtests, also ohne die laufende.
    """
    teile = []
    for saison in [VORSAISON, AKTUELLE_SAISON]:
        spiele = pd.read_csv(os.path.join(DATEN_ORDNER, f"E0_{saison}.csv"))

        # Dateien einer laufenden Saison enden manchmal mit Zeilen, die nur aus
        # Kommas bestehen. Ohne diesen Schritt gaebe es ein Team namens "nan".
        spiele = spiele.dropna(subset=["HomeTeam", "AwayTeam"])

        # lies_datum() gibt auch das erkannte Datumsformat zurueck. Das braucht
        # nur der Datencheck im Backtest, deshalb landet es hier in "_".
        spiele["datum"], _ = lies_datum(spiele["Date"])
        spiele["saison"] = saison
        teile.append(spiele)

    return pd.concat(teile, ignore_index=True)


def finde_auf_und_absteiger(alle_spiele, teams):
    """
    Vergleicht die Teams der laufenden Saison mit denen der Vorsaison.
    Gibt zwei sortierte Listen zurueck: Aufsteiger und Absteiger.

    Warum nicht backtest_saisons.auf_und_absteiger()? Die Funktion sucht die
    Vorsaison in der Saison-Liste der Backtests. Die laufende Saison steht dort
    bewusst nicht drin, der Aufruf wuerde also abbrechen.
    """
    teams_vorher = teams_der_saison(alle_spiele, VORSAISON)
    aufsteiger = sorted(set(teams) - teams_vorher)   # jetzt dabei, vorher nicht
    absteiger = sorted(teams_vorher - set(teams))    # vorher dabei, jetzt nicht
    return aufsteiger, absteiger


def baue_app_modell():
    """
    Laedt die Daten und berechnet das Modell fuer die App.

    Gibt drei Dinge zurueck:
      - das Modell (Dictionary wie aus model.berechne_staerken())
      - die alphabetische Liste der Teams der laufenden Saison
      - das Datum des letzten Spiels, das ins Modell eingeflossen ist

    Bricht mit einem ValueError ab, wenn in der laufenden Saison nicht genau 20
    Teams mit mindestens einem gespielten Spiel stehen.
    """
    # Nur Spiele mit eingetragenem Ergebnis. Ein Spiel ohne Tore in der Tabelle
    # (z.B. verlegt) wuerde sonst als gespielt mitzaehlen, ohne dass Tore
    # dazukommen - beide Teams saehen dadurch im Angriff schwaecher und in der
    # Abwehr staerker aus, als sie sind.
    # Das passiert VOR der Teamliste, damit unten nur Teams zaehlen, die wirklich
    # schon gespielt haben.
    training = lade_app_spiele().dropna(subset=["FTHG", "FTAG"])

    # Die Teamliste kommt nur aus der laufenden Saison. Im Modell stehen auch
    # die Absteiger, weil ihre Spiele aus der Vorsaison zum Training gehoeren -
    # auswaehlen soll man sie aber nicht koennen.
    # Heim- UND Auswaertsteams, weil nach dem ersten Spieltag erst die Haelfte
    # der Teams ein Heimspiel hatte.
    spiele_aktuell = training[training["saison"] == AKTUELLE_SAISON]
    teams = sorted(set(spiele_aktuell["HomeTeam"]) | set(spiele_aktuell["AwayTeam"]))

    # Warum abbrechen? Ein Team, das noch kein Spiel hatte, fehlt in dieser Liste.
    # Beim Vergleich mit der Vorsaison saehe es wie ein Absteiger aus, und sein
    # Wert wuerde den Ersatzwert fuer die Aufsteiger verfaelschen. Die App wuerde
    # trotzdem starten, aber unbemerkt falsch rechnen.
    if len(teams) < ANZAHL_TEAMS:
        raise ValueError(
            f"In den Daten der laufenden Saison {saison_name(AKTUELLE_SAISON)} stehen erst "
            f"{len(teams)} von {ANZAHL_TEAMS} Teams. Die App braucht mindestens ein Spiel "
            "von jedem Team. Bitte nach dem ersten kompletten Spieltag "
            "\"python3 lade_daten.py --aktuell\" ausfuehren und die App neu starten."
        )

    # Zu viele Teams heisst: Ein Name ist in der CSV uneinheitlich geschrieben
    # (z.B. "Arsenal " mit Leerzeichen). Er wuerde sonst als eigenes Team und als
    # zusaetzlicher Aufsteiger gelten.
    if len(teams) > ANZAHL_TEAMS:
        raise ValueError(
            f"In den Daten der laufenden Saison {saison_name(AKTUELLE_SAISON)} stehen "
            f"{len(teams)} statt {ANZAHL_TEAMS} Teams. Vermutlich ist ein Teamname "
            f"uneinheitlich geschrieben: {teams}"
        )

    modell = model.berechne_staerken(ins_modellformat(training))

    # Aufsteiger haben nur die Spiele der laufenden Saison im Training. Ihre
    # Staerke wird deshalb wie im Backtest mit dem Durchschnitt der Absteiger
    # gemischt (Shrinkage mit k = 10, Begruendung in ergaenze_aufsteiger()).
    # Die Funktion passt das Modell direkt an. Ihr Rueckgabewert (wie oft der
    # reine Ersatzwert noetig war) ist nur fuer den Backtest interessant.
    #
    # Im Backtest sind die letzten uebergebenen Spiele die des jeweiligen Tages.
    # Die App muss jede Paarung koennen, deshalb bekommt die Funktion hier alle
    # Spiele der laufenden Saison. So hat danach jedes Team eine Staerke.
    aufsteiger, absteiger = finde_auf_und_absteiger(training, teams)
    ergaenze_aufsteiger(modell, training, aufsteiger, absteiger, spiele_aktuell)

    return modell, teams, training["datum"].max()


# Dieser Block laeuft nur bei "python3 app_modell.py", nicht beim Import durch
# die App. Damit laesst sich nach dem Laden neuer Daten schnell kontrollieren,
# ob Teams und Datenstand stimmen.
if __name__ == "__main__":
    modell, teams, datenstand = baue_app_modell()
    aufsteiger, absteiger = finde_auf_und_absteiger(lade_app_spiele(), teams)

    print(f"Letztes Spiel in den Daten: {datenstand:%d.%m.%Y}")
    print(f"Teams ({len(teams)}): {', '.join(teams)}")
    print(f"Aufsteiger: {', '.join(aufsteiger)}")
    print(f"Absteiger:  {', '.join(absteiger)}")
