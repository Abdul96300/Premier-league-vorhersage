# app_modell.py
# Baut das Modell, mit dem die App die laufende Saison vorhersagt.
#
# Benutzt wird Fenster A aus dem Backtest: die Vorsaison plus alle bisherigen
# Spiele der laufenden Saison. Im Backtest war das genauso gut wie die
# aufwendigere Zeitgewichtung - dann nimmt man besser das einfachere Verfahren.
#
# Warum eine eigene Datei? app.py soll nur den Web-Teil enthalten, und model.py
# soll nicht wissen, welche Saison gerade laeuft. Gerechnet wird hier fast nichts
# neu: Die Funktionen kommen aus model.py und daten.py, die auch die Backtests
# benutzen. So sagt die App mit genau dem Verfahren vorher, das im Backtest
# geprueft wurde, und nicht mit einer leicht anderen Kopie.
#
# Voraussetzung: Die Daten sind geladen (python3 lade_daten.py).

import model
from daten import (
    auf_und_absteiger,
    ins_modellformat,
    lade_saisons,
    saison_name,
    teams_der_saison,
    vorsaison,
)
from lade_daten import AKTUELLE_SAISON

VORSAISON = vorsaison(AKTUELLE_SAISON)

# So viele Teams spielen in der Premier League.
ANZAHL_TEAMS = 20


def lade_app_spiele():
    """
    Liest Vorsaison und laufende Saison ein und behaelt nur Spiele mit
    eingetragenem Ergebnis.

    Warum? Ein Spiel ohne Tore in der Tabelle (z.B. verlegt) wuerde sonst als
    gespielt mitzaehlen, ohne dass Tore dazukommen - beide Teams saehen dadurch
    im Angriff schwaecher und in der Abwehr staerker aus, als sie sind.
    """
    # lade_saisons() gibt auch die erkannten Datumsformate zurueck. Die braucht
    # nur der Datencheck im Backtest, deshalb landen sie hier in "_".
    spiele, _ = lade_saisons([VORSAISON, AKTUELLE_SAISON])
    return spiele.dropna(subset=["FTHG", "FTAG"])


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
    # Enthaelt nur Spiele mit Ergebnis. So zaehlen unten in der Teamliste nur
    # Teams, die wirklich schon gespielt haben.
    training = lade_app_spiele()

    # Die Teamliste kommt nur aus der laufenden Saison. Im Modell stehen auch
    # die Absteiger, weil ihre Spiele aus der Vorsaison zum Training gehoeren -
    # auswaehlen soll man sie aber nicht koennen.
    spiele_aktuell = training[training["saison"] == AKTUELLE_SAISON]
    teams = sorted(teams_der_saison(training, AKTUELLE_SAISON))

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
    # gemischt (Shrinkage mit k = 10, Begruendung in model.ergaenze_aufsteiger()).
    # Die Funktion passt das Modell direkt an. Ihr Rueckgabewert (wie oft der
    # reine Ersatzwert noetig war) ist nur fuer den Backtest interessant.
    #
    # Im Backtest sind die letzten uebergebenen Spiele die des jeweiligen Tages.
    # Die App muss jede Paarung koennen, deshalb bekommt die Funktion hier alle
    # Spiele der laufenden Saison. So hat danach jedes Team eine Staerke.
    aufsteiger, absteiger = auf_und_absteiger(training, AKTUELLE_SAISON)
    model.ergaenze_aufsteiger(modell, training, aufsteiger, absteiger, spiele_aktuell)

    return modell, teams, training["datum"].max()


# Dieser Block laeuft nur bei "python3 app_modell.py", nicht beim Import durch
# die App. Damit laesst sich nach dem Laden neuer Daten schnell kontrollieren,
# ob Teams und Datenstand stimmen.
if __name__ == "__main__":
    modell, teams, datenstand = baue_app_modell()
    aufsteiger, absteiger = auf_und_absteiger(lade_app_spiele(), AKTUELLE_SAISON)

    print(f"Letztes Spiel in den Daten: {datenstand:%d.%m.%Y}")
    print(f"Teams ({len(teams)}): {', '.join(teams)}")
    print(f"Aufsteiger: {', '.join(aufsteiger)}")
    print(f"Absteiger:  {', '.join(absteiger)}")
