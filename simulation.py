# simulation.py
# Spielt den Rest der laufenden Saison viele tausend Mal durch und zaehlt, wie
# oft jedes Team Meister wird, unter die ersten vier kommt oder absteigt.
#
# Warum simulieren statt ausrechnen? Das Modell kennt nur einzelne Spiele. Ob ein
# Team Meister wird, haengt aber von rund 200 Spielen gleichzeitig ab. So viele
# Kombinationen kann niemand alle aufzaehlen, zufaellig durchspielen aber schon
# (Monte-Carlo-Simulation).
#
# Das Modell ist genau das der App, hier kommt nichts dazu. Die Simulation sagt
# nur vorher und bewertet nichts. TESTPLAN.md bleibt also eingehalten.
#
# Start: python3 simulation.py   (schreibt results/simulation.md)

from pathlib import Path

import numpy as np

import model
from app_modell import baue_app_modell, lade_app_spiele
from daten import ins_modellformat, saison_name
from lade_daten import AKTUELLE_SAISON

# Relativ zu dieser Datei, damit das Skript von ueberall aus startet.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "simulation.md"

# Mehr Durchlaeufe machen das Modell nicht besser, nur das Zufallsrauschen
# kleiner. Bei 10.000 schwankt eine Chance meist um weniger als einen Prozentpunkt.
ANZAHL_DURCHLAEUFE = 10_000

# Fester Startwert fuer den Zufall. So zeigen App und results/ dieselben Zahlen,
# und sie aendern sich nur, wenn neue Spiele dazukommen.
STARTWERT = 2627

PLAETZE_OBEN = 4
ABSTEIGER = 3


def aktuelle_tabelle(spiele, teams):
    """
    Rechnet aus den gespielten Spielen die Tabelle aus: ein Dictionary
    Team -> Spiele, Punkte, geschossene und kassierte Tore.

    spiele hat das Modellformat (heim, auswaerts, heimtore, auswaertstore).
    """
    tabelle = {team: {"spiele": 0, "punkte": 0, "tore": 0, "gegentore": 0} for team in teams}

    for spiel in spiele.itertuples():
        # Jedes Spiel zaehlt fuer beide Teams, einmal aus jeder Sicht.
        for team, tore, gegentore in [
            (spiel.heim, spiel.heimtore, spiel.auswaertstore),
            (spiel.auswaerts, spiel.auswaertstore, spiel.heimtore),
        ]:
            zeile = tabelle[team]
            zeile["spiele"] += 1
            zeile["tore"] += int(tore)
            zeile["gegentore"] += int(gegentore)
            if tore > gegentore:
                zeile["punkte"] += 3
            elif tore == gegentore:
                zeile["punkte"] += 1

    return tabelle


def restliche_spiele(spiele, teams):
    """
    Alle Paarungen (heim, auswaerts), die noch nicht gespielt sind.

    Einen Spielplan brauchen wir nicht: Jedes Team empfaengt jedes andere genau
    einmal. Was von diesen 380 Paarungen fehlt, kommt noch. Die Reihenfolge ist
    egal, weil die Staerken in der Simulation gleich bleiben.
    """
    gespielt = list(zip(spiele["heim"], spiele["auswaerts"]))

    # Eine doppelte Paarung waere ein Fehler in den Daten. Das Team haette am
    # Ende 39 Spiele, und niemand wuerde es merken.
    if len(gespielt) != len(set(gespielt)):
        raise ValueError("Mindestens eine Paarung steht doppelt in den Daten.")

    gespielt = set(gespielt)
    return [(heim, auswaerts) for heim in teams for auswaerts in teams
            if heim != auswaerts and (heim, auswaerts) not in gespielt]


def plaetze(punkte, differenz, tore, zufall):
    """
    Macht aus den Endstaenden Tabellenplaetze (1 = Erster).

    Alle Eingaben haben die Form (Durchlaeufe, Teams). Es zaehlen wie in der
    Premier League Punkte, dann Tordifferenz, dann geschossene Tore. Danach kaeme
    der direkte Vergleich. Der ist hier durch Losen ersetzt, weil dieser Fall
    sehr selten ist und die Rechnung sonst deutlich laenger waere.
    """
    # lexsort sortiert aufsteigend, und der LETZTE Schluessel ist der wichtigste.
    # Das Minus dreht die Richtung um, damit das beste Team vorne steht.
    reihenfolge = np.lexsort((zufall, -tore, -differenz, -punkte), axis=1)

    # reihenfolge sagt: "Auf Platz 1 steht Team 7." Gebraucht wird es andersherum:
    # "Team 7 steht auf Platz 1." Genau das liefert ein zweites argsort.
    return np.argsort(reihenfolge, axis=1) + 1


def simuliere_saison(modell, spiele, teams, anzahl=ANZAHL_DURCHLAEUFE, startwert=STARTWERT):
    """
    Spielt die restlichen Spiele anzahl Mal durch.

    Gibt eine Liste mit einem Dictionary pro Team zurueck, sortiert nach den
    durchschnittlichen Punkten am Saisonende. Die Chancen liegen zwischen 0 und 1.

    Die Tore jedes Spiels werden aus der Poisson-Verteilung gezogen, mit
    denselben erwarteten Toren wie in model.vorhersage().
    """
    zufall = np.random.default_rng(startwert)
    tabelle = aktuelle_tabelle(spiele, teams)
    nummer = {team: i for i, team in enumerate(teams)}

    # Jeder Durchlauf ist eine Zeile und beginnt mit der echten Tabelle. numpy
    # rechnet so alle Durchlaeufe auf einmal statt in einer langsamen Schleife.
    def startstand(spalte):
        return np.tile([tabelle[team][spalte] for team in teams], (anzahl, 1))

    punkte, tore, gegentore = startstand("punkte"), startstand("tore"), startstand("gegentore")

    for heim, auswaerts in restliche_spiele(spiele, teams):
        lam_heim, lam_auswaerts = model.erwartete_tore(modell, heim, auswaerts)
        heimtore = zufall.poisson(lam_heim, anzahl)
        auswaertstore = zufall.poisson(lam_auswaerts, anzahl)
        remis = heimtore == auswaertstore

        h, a = nummer[heim], nummer[auswaerts]
        # True zaehlt beim Rechnen als 1 und False als 0.
        punkte[:, h] += 3 * (heimtore > auswaertstore) + remis
        punkte[:, a] += 3 * (auswaertstore > heimtore) + remis
        tore[:, h] += heimtore
        tore[:, a] += auswaertstore
        gegentore[:, h] += auswaertstore
        gegentore[:, a] += heimtore

    platz = plaetze(punkte, tore - gegentore, tore, zufall.random(punkte.shape))

    ergebnis = []
    for team, i in nummer.items():
        ergebnis.append({
            "team": team,
            "spiele": tabelle[team]["spiele"],
            "punkte": tabelle[team]["punkte"],
            "punkte_am_ende": punkte[:, i].mean(),
            "platz_am_ende": platz[:, i].mean(),
            # Der Mittelwert von True/False ist der Anteil der Durchlaeufe mit True.
            "p_titel": np.mean(platz[:, i] == 1),
            "p_oben": np.mean(platz[:, i] <= PLAETZE_OBEN),
            "p_abstieg": np.mean(platz[:, i] > len(teams) - ABSTEIGER),
        })

    # Bei gleichen Punkten entscheidet der durchschnittliche Platz. Darin steckt die
    # Tordifferenz. Sonst stuenden punktgleiche Teams nach dem letzten Spieltag
    # alphabetisch statt in der Reihenfolge der Tabelle.
    return sorted(ergebnis, key=lambda zeile: (-zeile["punkte_am_ende"], zeile["platz_am_ende"]))


def durchlaeufe_text():
    """Anzahl der Durchlaeufe mit deutschem Tausenderpunkt, z.B. "10.000"."""
    return f"{ANZAHL_DURCHLAEUFE:,}".replace(",", ".")


def simuliere_laufende_saison(modell, teams):
    """Die Simulation mit den echten Daten, fuer die App und fuer results/."""
    spiele = lade_app_spiele()
    spiele = ins_modellformat(spiele[spiele["saison"] == AKTUELLE_SAISON])
    return simuliere_saison(modell, spiele, teams)


def prozent_text(p):
    """
    Chance als Text. Ganz kleine Werte heissen "< 0.1 %" statt "0.0 %": Dass etwas
    in 10.000 Durchlaeufen nie vorkam, heisst nicht, dass es unmoeglich ist.
    """
    if p < 0.001:
        return "< 0.1 %"
    if p > 0.999:
        return "> 99.9 %"
    return f"{p * 100:.1f} %"


def schreibe_markdown(pfad, ergebnis, letztes_spiel):
    md = [f"# Saisonsimulation {saison_name(AKTUELLE_SAISON)}", ""]
    md.append(f"Datenstand: {letztes_spiel:%d.%m.%Y}. Die restlichen Spiele wurden "
              f"{durchlaeufe_text()} Mal mit dem Modell der App durchgespielt, ausgehend von "
              "der aktuellen Tabelle.")
    md.append("")
    md.append(f"| Team | Spiele | Punkte jetzt | Punkte am Ende (Schnitt) | Meister | "
              f"Top {PLAETZE_OBEN} | Abstieg |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for zeile in ergebnis:
        md.append(f"| {zeile['team']} | {zeile['spiele']} | {zeile['punkte']} | "
                  f"{zeile['punkte_am_ende']:.1f} | {prozent_text(zeile['p_titel'])} | "
                  f"{prozent_text(zeile['p_oben'])} | {prozent_text(zeile['p_abstieg'])} |")
    md.append("")
    md.append("Grenzen:")
    md.append("")
    md.append("- Die Staerken bleiben in der Simulation bis zum Saisonende gleich. Verletzungen, "
              "Transfers und Formschwankungen fehlen. Die Chancen wirken deshalb eher zu sicher.")
    md.append("- Bei gleichen Punkten, gleicher Tordifferenz und gleich vielen Toren wird gelost "
              "statt nach direktem Vergleich entschieden.")
    md.append("- Punktabzuege stehen nicht in den Daten und fehlen deshalb.")
    md.append("- Das ist eine Vorhersage und keine Bewertung des Modells (siehe `TESTPLAN.md`).")
    md.append("")
    md.append("Erzeugt mit `python3 simulation.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


if __name__ == "__main__":
    modell, teams, letztes_spiel = baue_app_modell()
    ergebnis = simuliere_laufende_saison(modell, teams)
    schreibe_markdown(ERGEBNIS_PFAD, ergebnis, letztes_spiel)
    print(ERGEBNIS_PFAD.read_text(encoding="utf-8"))
