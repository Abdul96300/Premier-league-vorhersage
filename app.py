# app.py
# Hier liegt der WEB-Teil: der Flask-Server mit seinen Routen.
# Die ganze Mathematik holen wir uns aus model.py, das fertige Modell fuer die
# laufende Saison aus app_modell.py - app.py rechnet selbst nichts.
# Fragen in eigenen Worten versteht llm.py, gerechnet wird auch dann in model.py.

import os

from flask import Flask, render_template, request

import llm
import model
from abzeichen import abzeichen_fuer
from app_modell import AKTUELLE_SAISON, VORSAISON, baue_app_modell
from daten import saison_name
from simulation import (
    ABSTEIGER,
    PLAETZE_OBEN,
    durchlaeufe_text,
    prozent_text,
    simuliere_laufende_saison,
)

# 1. Die Flask-Anwendung erzeugen.
#    __name__ sagt Flask, wo es startet (in welcher Datei). Das braucht Flask
#    intern, um z.B. spaeter die templates/ und static/ Ordner zu finden.
app = Flask(__name__)

# Macht die Funktion in allen Templates bekannt. So muss nicht jede Route die
# Abzeichen selbst heraussuchen und uebergeben.
app.jinja_env.globals["abzeichen_fuer"] = abzeichen_fuer

# 2. Beim Start einmalig die Daten laden und das Modell berechnen.
#    Das muss nur EINMAL passieren, nicht bei jeder Anfrage - die Liga-Staerken
#    aendern sich ja nicht. Darum steht es hier oben, ausserhalb der Routen.
#    Folge davon: Nach "python3 lade_daten.py --aktuell" muss die App neu
#    gestartet werden, damit sie die neuen Spiele kennt.
#
#    teams enthaelt nur die 20 Teams der laufenden Saison. Die Schluessel von
#    modell["staerken"] waeren hier falsch: Dort stehen auch die Absteiger.
modell, teams, letztes_spiel = baue_app_modell()

# Auch die Saisonsimulation laeuft nur einmal beim Start. Sie dauert weniger als
# eine Sekunde, und ihr Ergebnis aendert sich erst mit neuen Spielen.
chancen = simuliere_laufende_saison(modell, teams)

# 3. Der Hinweis zum Datenstand, der auf allen Seiten klein angezeigt wird.
#    So sieht man sofort, ob die Vorhersage auf aktuellen Spielen beruht oder
#    ob die Daten seit Wochen nicht neu geladen wurden.
datenstand = (f"Datenstand: {letztes_spiel:%d.%m.%Y}, "
              f"Saisons {saison_name(VORSAISON)} und {saison_name(AKTUELLE_SAISON)}")

# Laengere Fragen lehnen wir ab, bevor das LLM gefragt wird. Fuer ein Spiel reicht
# das locker, und niemand kann so ganze Texte auf unser Kontingent verschicken.
MAX_FRAGE = 200


# Die beiden Seiten werden aus mehreren Routen heraus angezeigt. Darum steht das
# Anzeigen hier nur einmal, und keine Route kann einen Wert vergessen.
def zeige_startseite(fehler=None, frage=""):
    # render_template laedt die Datei templates/index.html, setzt die uebergebenen
    # Werte ein und gibt das fertige HTML an den Browser zurueck.
    # "teams=teams" heisst: im Template heisst die Variable "teams" und bekommt
    # den Wert unserer Python-Liste teams.
    return render_template(
        "index.html",
        teams=teams,
        datenstand=datenstand,
        fehler=fehler,
        frage=frage,
        max_frage=MAX_FRAGE,
        # Ohne API-Key gibt es kein Fragefeld, der Rest funktioniert wie immer.
        fragen_moeglich=llm.ist_eingerichtet(),
    )


def waehle_tipp(ergebnis):
    """Der wahrscheinlichste der drei Ausgaenge als (Name, Wahrscheinlichkeit)."""
    # Der Tipp kommt bewusst nicht aus dem wahrscheinlichsten Ergebnis. Das ist
    # oft 1:1, obwohl ein Sieg insgesamt wahrscheinlicher ist.
    ausgaenge = [
        ("Heimsieg", ergebnis["p_heimsieg"]),
        ("Unentschieden", ergebnis["p_remis"]),
        ("Auswärtssieg", ergebnis["p_auswaertssieg"]),
    ]
    return max(ausgaenge, key=lambda ausgang: ausgang[1])


def zeige_ergebnis(heim, auswaerts, aus_frage=False):
    # Die eigentliche Rechnung macht model.py - app.py reicht nur durch.
    # Beide Wege (Teamauswahl und Frage) landen hier und liefern deshalb fuer
    # dasselbe Spiel dieselben Zahlen.
    ergebnis = model.vorhersage(modell, heim, auswaerts)
    tipp, p_tipp = waehle_tipp(ergebnis)

    # Ergebnis-Template laden und alle Werte uebergeben, die es anzeigen soll.
    return render_template(
        "ergebnis.html",
        heim=heim,
        auswaerts=auswaerts,
        ergebnis=ergebnis,
        tipp=tipp,
        p_tipp=p_tipp,
        datenstand=datenstand,
        aus_frage=aus_frage,
    )


# 4. Die erste Route: der Pfad "/" (die Startseite).
#    Der Decorator @app.route("/") sagt Flask: "Wenn jemand '/' aufruft,
#    fuehre die Funktion direkt darunter aus."
@app.route("/")
def startseite():
    return zeige_startseite()


# 5. Zweite Route: /vorhersage. methods=["POST"] heisst, sie reagiert nur auf
#    abgeschickte Formulardaten (POST), nicht auf normales Seiten-Aufrufen (GET).
@app.route("/vorhersage", methods=["POST"])
def zeige_vorhersage():
    # Die zwei gewaehlten Teams aus dem Formular lesen. Die Schluessel "heim"
    # und "auswaerts" sind genau die name="..."-Attribute der Radio-Buttons.
    # .get() statt [...]: Fehlt ein Feld, kommt None zurueck, statt dass Flask
    # die Anfrage mit einer technischen Fehlerseite abbricht.
    heim = request.form.get("heim")
    auswaerts = request.form.get("auswaerts")

    # Validierung in drei Schritten, jeder mit eigener Meldung, damit man weiss,
    # was man aendern muss:
    #   1. Beide Felder muessen ausgefuellt sein (None oder leerer Text = fehlt).
    #   2. Beide Teams muessen in der Teamliste stehen. Ueber die Auswahl geht
    #      zwar nichts anderes, aber ein Formular laesst sich auch ohne unsere
    #      Seite abschicken. Ein unbekannter Name wuerde im Modell zu einem
    #      Absturz fuehren.
    #      Geprueft wird gegen teams und nicht gegen das Modell, damit auch
    #      Absteiger abgelehnt werden.
    #   3. Ein Team kann nicht gegen sich selbst spielen.
    fehler = None
    if not heim or not auswaerts:
        fehler = "Bitte ein Heimteam und ein Auswärtsteam auswählen."
    elif heim not in teams or auswaerts not in teams:
        fehler = "Unbekanntes Team. Bitte zwei Teams aus den Listen auswählen."
    elif heim == auswaerts:
        fehler = "Bitte zwei verschiedene Teams auswählen."

    # Stimmt etwas nicht, rechnen wir NICHT, sondern zeigen wieder die Startseite
    # mit einer Fehlermeldung. So bekommt der Nutzer freundlich Bescheid.
    if fehler:
        return zeige_startseite(fehler)

    return zeige_ergebnis(heim, auswaerts)


# 6. Dritte Route: /frage. Hier kommt statt zwei Teams eine Frage in eigenen
#    Worten an. Auch sie ist POST: Bei GET stuende die Frage in der Adresse und
#    damit im Server-Log.
@app.route("/frage", methods=["POST"])
def beantworte_frage():
    frage = request.form.get("frage", "").strip()

    # Beides pruefen wir vor dem LLM, weil jede Anfrage dort Zeit und Kontingent
    # kostet.
    if not frage:
        return zeige_startseite("Bitte eine Frage eingeben.")
    if len(frage) > MAX_FRAGE:
        return zeige_startseite(
            f"Die Frage ist zu lang. Erlaubt sind höchstens {MAX_FRAGE} Zeichen.", frage)

    # Das LLM erkennt nur die beiden Teams. Klappt das nicht, bleibt die Frage im
    # Feld stehen, damit man sie nicht neu tippen muss.
    try:
        heim, auswaerts = llm.erkenne_teams(frage, teams)
    except (llm.NichtVerstanden, llm.DienstNichtErreichbar) as fehler:
        return zeige_startseite(str(fehler), frage)

    return zeige_ergebnis(heim, auswaerts, aus_frage=True)


# 7. Vierte Route: /saison zeigt die Chancen auf Titel, Top 4 und Abstieg. Sie
#    braucht keine Eingabe, deshalb reicht ein normaler Seitenaufruf (GET).
@app.route("/saison")
def zeige_saison():
    return render_template(
        "saison.html",
        chancen=chancen,
        saison=saison_name(AKTUELLE_SAISON),
        durchlaeufe=durchlaeufe_text(),
        plaetze_oben=PLAETZE_OBEN,
        absteiger=ABSTEIGER,
        prozent_text=prozent_text,
        datenstand=datenstand,
    )


# 8. Dieser Block startet den Server, wenn man "python3 app.py" aufruft.
#    Debug-Modus bedeutet: bei Code-Aenderungen startet der Server automatisch
#    neu und zeigt im Browser hilfreiche Fehlermeldungen. Nur fuer Entwicklung:
#    Ueber die Fehlerseite laesst sich Python-Code auf dem Rechner ausfuehren.
#    Darum ist er normalerweise aus und muss bewusst eingeschaltet werden:
#        FLASK_DEBUG=1 python3 app.py
if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
