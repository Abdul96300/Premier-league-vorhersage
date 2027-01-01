# abschlusstest.py
# Fuehrt den Test aus TESTPLAN.md aus: fuenf Modelle auf der Saison 2026/27, die
# keine Entscheidung am Modell beeinflusst hat.
#
# Warum so viele Sperren? Eine Testsaison ist nur beim ersten Blick unberuehrt.
# Wer Zwischenstaende ansieht und danach noch etwas aendert, hat keinen echten Test
# mehr. Deshalb laeuft der Test nur mit allen 380 Spielen und nur ein einziges Mal.
#
# Hier wird nichts ausgewaehlt und kein Modell neu programmiert. Alle Einstellungen
# stehen im Plan, alle Vorhersagen kommen aus den Funktionen der Backtests.
#
# Start:
#   python3 abschlusstest.py               Probelauf auf 2025/26, schreibt nichts
#   python3 abschlusstest.py --endgueltig  der echte Test, schreibt
#                                          results/abschlusstest.md
# Braucht scikit-learn aus requirements-dev.txt.

import argparse
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np

import model
from backtest_saisons import (
    BASISLINIE,
    POISSON_A,
    QUOTEN_SPALTEN,
    drucke_tabelle,
    markdown_tabelle,
    nur_spiele_mit_quoten,
    tabellenzeilen,
    walk_forward_saison,
)
from daten import auf_und_absteiger, lade_saisons, saison_name, teams_der_saison, vorsaison
from evaluate import buchmacher_vorhersagen
from kennzahlen import AUSGAENGE, differenz_mit_unsicherheit
from lade_daten import ALLE_SAISONS
from ml_modell import (
    HALBWERTSZEIT,
    REGRESSION,
    berechne_merkmale,
    regression_vorhersagen,
    trainiere_regression,
    trainingssaisons,
)
from ml_modell import POISSON as POISSON_ZEIT
from zeitgewichtung import zeitgewichtete_vorhersagen

# Relativ zu dieser Datei, damit das Skript von ueberall aus startet.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "abschlusstest.md"

# --- Festgelegt in TESTPLAN.md, nicht aendern. ---
TESTSAISON = "2627"
PROBESAISON = "2526"
# Gewinner der Auswahl auf 2023/24 in ml_modell.py. Als feste Werte, damit hier
# keine neue Auswahl stattfinden kann.
GRUPPE = "Poisson + Form"
ALPHA = 1
# Durchschnitt des Markts vor dem Spiel, in der Reihenfolge H, D, A. Nicht
# verwechseln mit AvgCH, AvgCD, AvgCA, das sind die Schlussquoten.
DURCHSCHNITTSQUOTEN = ["AvgH", "AvgD", "AvgA"]

ANZAHL_TEAMS = 20
ANZAHL_SPIELE = ANZAHL_TEAMS * (ANZAHL_TEAMS - 1)   # jedes Team zuhause gegen jedes andere

BUCHMACHER = "Buchmacher (Durchschnittsquoten)"
MODELLE = [BASISLINIE, POISSON_A, POISSON_ZEIT, REGRESSION, BUCHMACHER]

# Die vier Fragen aus dem Plan. Gerechnet wird immer erstes minus zweites Modell,
# negativ heisst also: Das erste ist besser. Daneben stehen die Namen fuer die Saetze.
FRAGEN = [
    (POISSON_A, "Poisson A", BASISLINIE, "die Basislinie"),
    (POISSON_A, "Poisson A", BUCHMACHER, "der Buchmacher"),
    (POISSON_ZEIT, "Poisson zeitgewichtet", POISSON_A, "Poisson A"),
    (REGRESSION, "Die logistische Regression", POISSON_ZEIT, "Poisson zeitgewichtet"),
]


# ---------------------------------------------------------------------------
# 1. Schutz: alles hier laeuft vor der ersten Vorhersage
# ---------------------------------------------------------------------------

def pruefe_noch_kein_ergebnis():
    """Der Test laeuft nur einmal. Ein zweiter Lauf waere kein unberuehrter mehr."""
    if ERGEBNIS_PFAD.exists():
        sys.exit(f"Abbruch: {ERGEBNIS_PFAD} existiert schon. Der Test laeuft nur einmal.")


def pruefe_vollstaendig(alle_spiele, saison):
    """
    Bricht ab, wenn nicht genau die 380 Spiele einer ganzen Saison da sind.

    Die Meldungen nennen nur Anzahlen. Schon eine Kennzahl zum Zwischenstand
    waere ein vorzeitiger Blick auf die Testsaison.
    """
    spiele = alle_spiele[alle_spiele["saison"] == saison]

    gespielt = int((spiele[["FTHG", "FTAG"]].notna().all(axis=1)
                    & spiele["FTR"].isin(AUSGAENGE)).sum())
    if gespielt != ANZAHL_SPIELE:
        sys.exit(f"Abbruch: {gespielt} von {ANZAHL_SPIELE} Spielen gespielt.")

    # Auch 380 gespielte Spiele plus eine Zeile ohne Ergebnis sind keine
    # saubere Saison.
    if len(spiele) != ANZAHL_SPIELE:
        sys.exit(f"Abbruch: {len(spiele)} Zeilen in den Daten, erwartet {ANZAHL_SPIELE}.")

    # Mehr als 20 heisst meist: Ein Team ist uneinheitlich geschrieben. Das Modell
    # wuerde daraus zwei verschiedene Teams machen.
    teams = teams_der_saison(alle_spiele, saison)
    if len(teams) != ANZAHL_TEAMS:
        sys.exit(f"Abbruch: {len(teams)} Teams in den Daten, erwartet {ANZAHL_TEAMS}.")

    # Ein doppeltes Spiel verdeckt ein fehlendes, die Anzahl 380 stimmt dann
    # trotzdem. Deshalb werden die Paarungen selbst verglichen.
    erwartet = {(heim, gast) for heim in teams for gast in teams if heim != gast}
    vorhanden = set(zip(spiele["HomeTeam"], spiele["AwayTeam"]))
    if vorhanden != erwartet:
        sys.exit(f"Abbruch: {len(erwartet - vorhanden)} Paarungen fehlen, "
                 "andere sind doppelt oder ungueltig.")


def pruefe_spieldaten(alle_spiele, saison):
    """
    Bricht ab, wenn Datum, Ausgang oder Teamnamen nicht stimmen koennen.

    Solche Fehler in der CSV fallen sonst nicht auf: Der Test liefe durch und
    haette still mit falschen Daten gerechnet.
    """
    spiele = alle_spiele[alle_spiele["saison"] == saison]

    # Mit einem Datum aus der Vorsaison wuerde ein Testspiel in die Merkmale
    # rutschen, auf denen die Regression trainiert. Das waere ein Datenleck.
    ende_davor = alle_spiele.loc[alle_spiele["saison"] == vorsaison(saison), "datum"].max()
    falsches_datum = int((~(spiele["datum"] > ende_davor)).sum())   # auch leere Daten
    if falsches_datum > 0:
        sys.exit(f"Abbruch: {falsches_datum} Spiele ohne Datum oder mit einem Datum aus der "
                 "Vorsaison.")

    # FTR ist der Massstab fuer alle Modelle, die Poisson-Modelle lernen aus den Toren.
    # Widersprechen sich beide, ist eins davon falsch.
    aus_toren = np.select([spiele["FTHG"] > spiele["FTAG"], spiele["FTHG"] < spiele["FTAG"]],
                          ["H", "A"], "D")
    widerspruch = int((spiele["FTR"] != aus_toren).sum())
    if widerspruch > 0:
        sys.exit(f"Abbruch: Bei {widerspruch} Spielen passt FTR nicht zu den Toren.")

    # Es steigen immer drei Teams auf und ab. Mehr heisst: Ein Team ist anders
    # geschrieben als in der Vorsaison und wuerde wie ein Aufsteiger behandelt.
    aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)
    if len(aufsteiger) != 3 or len(absteiger) != 3:
        sys.exit(f"Abbruch: {len(aufsteiger)} Aufsteiger und {len(absteiger)} Absteiger, "
                 "erwartet je 3.")


def pruefe_schusszahlen(alle_spiele):
    """
    Bricht ab, wenn irgendwo Schuesse aufs Tor fehlen. Geprueft werden alle
    geladenen Saisons, weil die Regression auch auf den alten trainiert.
    """
    fehlend = alle_spiele[alle_spiele[["HST", "AST"]].isna().any(axis=1)]
    if len(fehlend) > 0:
        liste = "\n".join(f"  {spiel.datum:%d.%m.%Y} {spiel.HomeTeam} - {spiel.AwayTeam}"
                          for spiel in fehlend.itertuples())
        sys.exit(f"Abbruch: Schusszahlen (HST, AST) fehlen bei {len(fehlend)} Spielen:\n{liste}")


def pruefe_quoten(alle_spiele, saison):
    """
    Bricht ab, wenn die Durchschnittsquoten unbrauchbar sind.

    Einzelne Spiele ohne Quoten sind erlaubt, sie fallen laut Plan weg. Fehlen sie
    aber ueberall, wuerde der Test eine Datei voller "nan" schreiben, und die wuerde
    den echten Test sperren. Zwei Spiele braucht schon die Standardabweichung.
    """
    quoten = alle_spiele.loc[alle_spiele["saison"] == saison, DURCHSCHNITTSQUOTEN]
    vollstaendig = int(quoten.notna().all(axis=1).sum())
    if vollstaendig < 2:
        sys.exit(f"Abbruch: Nur {vollstaendig} Spiele mit Durchschnittsquoten "
                 "(AvgH, AvgD, AvgA).")
    # Eine Quote von 1 oder weniger gibt es nicht, das waere ein Fehler in der CSV.
    if (quoten <= 1).any(axis=None):
        sys.exit("Abbruch: Durchschnittsquoten von 1 oder weniger in den Daten.")


# ---------------------------------------------------------------------------
# 2. Vorhersagen
# ---------------------------------------------------------------------------

def mit_durchschnittsquoten(testspiele):
    """
    Kopie der Testspiele, in der die Durchschnittsquoten in den Pinnacle-Spalten
    stehen.

    Warum? buchmacher_vorhersagen() und nur_spiele_mit_quoten() lesen fest PSH, PSD
    und PSA. So rechnen beide unveraendert mit den Quoten aus dem Plan, und Marge und
    Filter funktionieren genau wie in den Backtests. Echte Pinnacle-Quoten spielen
    danach keine Rolle mehr. Dass sie 2026/27 fehlen, stoert auch vorher nicht: Die
    aelteren Saisons haben die Spalten, lade_saisons() fuellt den Rest mit NaN auf.
    """
    ersatz = {pinnacle: testspiele[durchschnitt]
              for pinnacle, durchschnitt in zip(QUOTEN_SPALTEN, DURCHSCHNITTSQUOTEN)}
    return testspiele.assign(**ersatz)


def berechne_vorhersagen(alle_spiele, saison):
    """
    Vorhersagen aller fuenf Modelle fuer eine Saison.

    Gibt die Testspiele (mit Durchschnittsquoten, siehe oben) und ein Dictionary
    Modellname -> Wahrscheinlichkeiten in der Reihenfolge H, D, A zurueck.
    """
    # walk_forward_saison() liefert auch Poisson B und Pinnacle. Beide stehen nicht
    # im Plan und werden deshalb nicht weitergereicht.
    testspiele, backtest, _ = walk_forward_saison(alle_spiele, saison)
    testspiele = mit_durchschnittsquoten(testspiele)

    merkmale = {s: berechne_merkmale(alle_spiele, s) for s in trainingssaisons(saison) + [saison]}
    regression = trainiere_regression(alle_spiele, merkmale, saison, GRUPPE, ALPHA)

    return testspiele, {
        BASISLINIE: backtest[BASISLINIE],
        POISSON_A: backtest[POISSON_A],
        POISSON_ZEIT: zeitgewichtete_vorhersagen(alle_spiele, saison, HALBWERTSZEIT),
        REGRESSION: regression_vorhersagen(regression, merkmale[saison], GRUPPE),
        BUCHMACHER: buchmacher_vorhersagen(testspiele),
    }


# ---------------------------------------------------------------------------
# 3. Auswertung
# ---------------------------------------------------------------------------

def deutung(name_1, name_2, mittel, bereich):
    """
    Uebersetzt eine Log-Loss-Differenz in einen von drei Saetzen.

    Warum automatisch? So steht die Deutung fest, bevor es das Ergebnis gibt, und
    ein knapper Wert laesst sich hinterher nicht schoenreden. Endet der Bereich
    genau bei 0, enthaelt er die 0: Das zaehlt laut Plan nicht als messbar.
    """
    if mittel + bereich < 0:
        return f"{name_1} ist messbar besser als {name_2}."
    if mittel - bereich > 0:
        return f"{name_1} ist messbar schlechter als {name_2}."
    return "Kein messbarer Unterschied."


def beantworte_fragen(vorhersagen, wahr):
    """Eine Textzeile pro Frage aus dem Plan, fuer Konsole und Markdown gleich."""
    texte = []
    for modell_1, name_1, modell_2, name_2 in FRAGEN:
        mittel, bereich = differenz_mit_unsicherheit(vorhersagen[modell_1],
                                                     vorhersagen[modell_2], wahr)
        texte.append(f"{modell_1} minus {modell_2}: {mittel:+.4f} +/- {bereich:.4f}. "
                     f"{deutung(name_1, name_2, mittel, bereich)}")
    return texte


def werte_aus(alle_spiele, saison):
    """
    Rechnet den kompletten Test fuer eine Saison. Gibt Tabellenzeilen, Antworten und
    die Anzahl bewerteter und weggefallener Spiele zurueck, zeigt aber nichts an.
    """
    testspiele, vorhersagen = berechne_vorhersagen(alle_spiele, saison)
    wahr, gefiltert, weggefallen = nur_spiele_mit_quoten(testspiele, vorhersagen, MODELLE)
    zeilen = tabellenzeilen(saison_name(saison), wahr, gefiltert, MODELLE)
    return zeilen, beantworte_fragen(gefiltert, wahr), len(wahr), weggefallen


# ---------------------------------------------------------------------------
# 4. Ausgabe
# ---------------------------------------------------------------------------

HINWEIS_FRAGEN = (
    "Log-Loss-Differenz pro Spiel, Mittelwert +/- 1,96 Standardfehler. Negativ = erstes "
    "Modell besser. Grobe Faustregel, kein formaler Test. Frage 1 ist die Hauptfrage.")

HINWEIS_BUCHMACHER = (
    "Der Buchmacher ist hier der Durchschnitt des Markts und nicht Pinnacle. Der Abstand zu "
    "ihm ist deshalb nicht direkt mit den frueheren Pinnacle-Werten vergleichbar.")


def spiele_text(bewertet, weggefallen):
    return (f"{bewertet} Spiele bewertet, {weggefallen} ohne Durchschnittsquoten fuer alle "
            "Modelle weggefallen")


def drucke_ergebnis(titel, zeilen, antworten, bewertet, weggefallen):
    print(titel)
    print("=" * 72)
    print(spiele_text(bewertet, weggefallen))
    print()
    drucke_tabelle(zeilen)
    print()
    print(HINWEIS_FRAGEN)
    for nummer, antwort in enumerate(antworten, start=1):
        print(f"  {nummer}. {antwort}")
    print()
    print(HINWEIS_BUCHMACHER)


def ergebnis_als_markdown(saison, zeilen, antworten, bewertet, weggefallen):
    training = ", ".join(saison_name(s) for s in trainingssaisons(saison))
    md = [f"# Abschlusstest Saison {saison_name(saison)}", ""]
    md.append("Einmaliger Test nach den Regeln in [TESTPLAN.md](../TESTPLAN.md), die vor der "
              "ersten Auswertung dieser Saison festgelegt wurden.")
    md.append("")
    md.append(f"- Datum des Tests: {date.today():%d.%m.%Y}")
    md.append(f"- Saison: {saison_name(saison)}")
    md.append(f"- {spiele_text(bewertet, weggefallen)}")
    md.append(f"- Logistische Regression: Gruppe \"{GRUPPE}\", alpha = {ALPHA}, trainiert auf "
              f"{training}")
    md.append(f"- Aufsteiger in allen Poisson-Varianten gemischt mit K = {model.SHRINKAGE_K}")
    md.append("")
    md.append("## Kennzahlen")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("## Die vier Fragen aus dem Plan")
    md.append("")
    md.append(HINWEIS_FRAGEN)
    md.append("")
    for nummer, antwort in enumerate(antworten, start=1):
        md.append(f"{nummer}. {antwort}")
    md.append("")
    md.append(HINWEIS_BUCHMACHER)
    md.append("")
    md.append("Erzeugt mit `python3 abschlusstest.py --endgueltig`.")
    return "\n".join(md) + "\n"


def schreibe_in_einem_schritt(pfad, text):
    """
    Schreibt zuerst eine temporaere Datei und benennt sie dann um, wie in
    lade_daten.py. Eine halbe Ergebnisdatei waere hier besonders schlimm: Sie
    wuerde auch noch den naechsten Lauf sperren.
    """
    os.makedirs(pfad.parent, exist_ok=True)
    temporaer = pfad.with_name(pfad.name + ".tmp")
    try:
        temporaer.write_text(text, encoding="utf-8")
        os.replace(temporaer, pfad)
    finally:
        # Nach os.replace() gibt es sie nicht mehr, nach einem Fehler schon.
        temporaer.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

def main(argumente=None):
    # allow_abbrev=False, damit "--end" nicht aus Versehen den echten Test startet.
    parser = argparse.ArgumentParser(description="Abschlusstest nach TESTPLAN.md.",
                                     allow_abbrev=False)
    parser.add_argument("--endgueltig", action="store_true",
                        help="der echte, einmalige Test auf 2026/27 (ohne: Probelauf auf 2025/26)")
    endgueltig = parser.parse_args(argumente).endgueltig

    if endgueltig:
        pruefe_noch_kein_ergebnis()
    saison = TESTSAISON if endgueltig else PROBESAISON

    # Nur bis zur bewerteten Saison laden. Beim Probelauf wird 2026/27 so nicht
    # einmal eingelesen, und spaetere Saisons stoeren den echten Test nicht.
    alle_spiele, _ = lade_saisons(ALLE_SAISONS[:ALLE_SAISONS.index(saison) + 1])

    # Auch im Probelauf, damit sich dort zeigt, dass die Pruefungen eine echte
    # vollstaendige Saison durchlassen.
    pruefe_vollstaendig(alle_spiele, saison)
    pruefe_spieldaten(alle_spiele, saison)
    pruefe_schusszahlen(alle_spiele)
    pruefe_quoten(alle_spiele, saison)

    ergebnis = werte_aus(alle_spiele, saison)

    if not endgueltig:
        drucke_ergebnis(f"PROBELAUF auf {saison_name(saison)}, NICHT der Abschlusstest",
                        *ergebnis)
        print()
        print("PROBELAUF: Es wurde keine Datei geschrieben.")
        return

    # Erst speichern, dann zeigen. Andersherum koennte man das Ergebnis sehen,
    # obwohl das Schreiben scheitert, und der Test liesse sich noch einmal starten.
    schreibe_in_einem_schritt(ERGEBNIS_PFAD, ergebnis_als_markdown(saison, *ergebnis))
    drucke_ergebnis(f"ABSCHLUSSTEST auf {saison_name(saison)}", *ergebnis)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")


if __name__ == "__main__":
    main()
