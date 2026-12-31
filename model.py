# model.py
# Hier liegt die gesamte Vorhersage-Logik (die "Mathematik").
# Diese Datei weiss NICHTS vom Web/Flask. Man kann sie alleine testen.

import math

import numpy as np
import pandas as pd

# Gewicht des Ersatzwerts beim Shrinkage fuer Aufsteiger (siehe
# ergaenze_aufsteiger). Der Ersatzwert zaehlt wie K zusaetzliche "virtuelle"
# Spiele: Nach 10 eigenen Spielen zaehlen eigene Daten und Ersatzwert je zur
# Haelfte. Der Wert wurde VOR dem Auswerten festgelegt und wird danach nicht
# mehr angepasst. Wuerde man K so lange veraendern, bis die Tabelle gut
# aussieht, haette man es unbemerkt an die Testdaten angepasst - genau die Art
# Datenleck, die der Backtest verhindern soll.
SHRINKAGE_K = 10


def berechne_staerken(spiele, gewichte=None):
    """
    Berechnet aus den Spieldaten:
      - den Liga-Durchschnitt der Heim- und der Auswaertstore
      - pro Team eine Angriffs- und eine Abwehrstaerke

    spiele:   Tabelle im Modellformat (heim, auswaerts, heimtore, auswaertstore),
              siehe daten.ins_modellformat()
    gewichte: eine Zahl pro Spiel, gleiche Reihenfolge und Zeilennummern.
              Ohne Gewichte zaehlt jedes Spiel 1. Nur zeitgewichtung.py
              uebergibt welche, die App und die anderen Backtests nicht.

    Die Idee der Gewichte: Ein Durchschnitt ist "Summe der Tore / Anzahl der
    Spiele". Daraus wird
        Summe von (Gewicht * Tore) / Summe der Gewichte.
    Ein Spiel mit Gewicht 0.5 zaehlt also wie ein halbes Spiel - im Zaehler UND
    im Nenner. Nur die Tore zu gewichten waere falsch: Dann haette ein Team mit
    vielen alten Spielen scheinbar weniger Tore geschossen.

    Warum auch die Liga-Durchschnitte? Eine Staerke ist das Verhaeltnis von
    Team-Schnitt zu Liga-Schnitt. Beide muessen sich auf denselben Zeitraum
    beziehen. Fallen in der Liga insgesamt mehr Tore als frueher, saehe sonst
    jedes Team mit aktuellen Spielen wie ein starker Angriff aus.

    Gibt alles gebuendelt in einem Dictionary zurueck, damit die
    Vorhersage-Funktion spaeter alles aus einer Hand bekommt.
    """
    # Warum abbrechen? Ein Spiel ohne Tore wuerde als gespielt mitzaehlen, ohne dass
    # Tore dazukommen, und alle Durchschnitte waeren unbemerkt zu niedrig.
    if spiele[["heimtore", "auswaertstore"]].isna().any(axis=None):
        raise ValueError("Es gibt Spiele ohne Ergebnis. Bitte vorher herausfiltern.")

    # Warum Gewicht 1 statt eines eigenen Rechenwegs ohne Gewichte? Zwei
    # Rechenwege koennten auseinanderlaufen, und der Unterschied saehe im
    # Backtest wie ein Effekt der Zeitgewichtung aus.
    if gewichte is None:
        gewichte = pd.Series(1.0, index=spiele.index)

    # Gewichtete Tore einmal ausrechnen, danach werden sie nur noch summiert.
    heimtore = spiele["heimtore"] * gewichte
    auswaertstore = spiele["auswaertstore"] * gewichte
    summe_gewichte = gewichte.sum()      # ohne Gewichte: die Anzahl der Spiele

    # --- 1. Liga-Durchschnitte (Heim und Auswaerts getrennt) ---
    # liga_heim_schnitt = "Was schiesst ein durchschnittliches Heimteam?"
    liga_heim_schnitt = heimtore.sum() / summe_gewichte
    # liga_auswaerts_schnitt = "Was schiesst ein durchschnittliches Auswaertsteam?"
    liga_auswaerts_schnitt = auswaertstore.sum() / summe_gewichte

    # Fuer die EINE Angriffs-/Abwehrstaerke pro Team brauchen wir einen
    # gemeinsamen Vergleichswert: die durchschnittlichen Tore PRO TEAM PRO SPIEL.
    # Insgesamt fallen (Heimtore + Auswaertstore) Tore, verteilt auf
    # 2 Teams pro Spiel -> deshalb durch (2 * Anzahl Spiele) teilen.
    alle_tore = heimtore.sum() + auswaertstore.sum()
    liga_schnitt_pro_team = alle_tore / (2 * summe_gewichte)

    # --- 2. Angriffs- und Abwehrstaerke pro Team ---
    # Wir sammeln die Ergebnisse in einem Dictionary:
    #   staerken["Arsenal"] = {"angriff": 1.4, "abwehr": 0.7}
    staerken = {}

    # Heim- UND Auswaertsteams, weil am Saisonanfang manche Teams erst auswaerts
    # gespielt haben. Nur mit der Spalte "heim" wuerden sie fehlen.
    # set() = ohne Doppelte, | = beide Mengen vereinigen. Jedes Team in der Liste
    # hat dadurch mindestens ein Spiel, unten wird also nie durch 0 geteilt.
    teams = sorted(set(spiele["heim"]) | set(spiele["auswaerts"]))

    for team in teams:
        # True/False pro Spiel: War das Team Heim- bzw. Auswaertsteam?
        ist_heim = spiele["heim"] == team
        ist_auswaerts = spiele["auswaerts"] == team

        # Geschossene Tore = zuhause geschossen + auswaerts geschossen.
        geschossen = heimtore[ist_heim].sum() + auswaertstore[ist_auswaerts].sum()
        # Kassierte Tore = zuhause kassiert (das sind die Auswaertstore des Gegners)
        #                  + auswaerts kassiert (die Heimtore des Gegners).
        kassiert = auswaertstore[ist_heim].sum() + heimtore[ist_auswaerts].sum()

        # Wie viele Spiele hat das Team insgesamt bestritten? (38 pro voller Saison)
        # Mit Gewichten ist das die Summe der Gewichte dieser Spiele.
        gespielt = gewichte[ist_heim].sum() + gewichte[ist_auswaerts].sum()

        # Durchschnitt pro Spiel fuer dieses Team.
        schnitt_geschossen = geschossen / gespielt
        schnitt_kassiert = kassiert / gespielt

        # Staerke = Team-Schnitt im Verhaeltnis zum Liga-Schnitt.
        # angriff > 1 -> schiesst mehr als der Schnitt (gut)
        # abwehr  < 1 -> kassiert weniger als der Schnitt (gut)
        angriff = schnitt_geschossen / liga_schnitt_pro_team
        abwehr = schnitt_kassiert / liga_schnitt_pro_team

        staerken[team] = {"angriff": angriff, "abwehr": abwehr}

    # Alles gebuendelt zurueckgeben.
    return {
        "liga_heim_schnitt": liga_heim_schnitt,
        "liga_auswaerts_schnitt": liga_auswaerts_schnitt,
        "staerken": staerken,
    }


def anzahl_spiele_im_training(training, team, gewichte=None):
    """
    Wie viele Spiele (heim und auswaerts) hat ein Team im Trainingsfenster?

    Mit gewichte wird stattdessen die Summe der Gewichte dieser Spiele
    zurueckgegeben: Zwei Spiele mit Gewicht 0.5 zaehlen wie eines.
    """
    spielt_mit = (training["HomeTeam"] == team) | (training["AwayTeam"] == team)
    if gewichte is None:
        return int(spielt_mit.sum())
    return gewichte[spielt_mit].sum()


def ergaenze_aufsteiger(modell_heute, training, aufsteiger, absteiger, spiele_heute,
                        gewichte=None):
    """
    Passt die Staerken der Aufsteiger im Staerke-Dictionary an. Gibt zurueck,
    wie oft ein Team ganz ohne eigene Staerke den reinen Ersatzwert bekam
    (pro Team und Spiel).

    Das Problem: Ein Aufsteiger hat am Saisonanfang im Training keine oder nur
    sehr wenige Spiele - er hat ja in der zweiten Liga gespielt.
      - Ganz ohne Spiel fehlt er im Dictionary, und model.vorhersage() wuerde
        mit einem Fehler abbrechen.
      - Nach EINEM Spiel ist seine Staerke reiner Zufall. Ein Spiel ohne
        Gegentor ergibt Abwehrstaerke 0. Dann erwartet das Modell fuer den
        Gegner 0 Tore und gibt dessen Sieg exakt 0 % - der erste Lauf von
        backtest_saisons.py hatte genau solche Prognosen.

    Der Ersatzwert: der Durchschnitt der drei Absteiger der Vorsaison, aus
    demselben Trainingsmodell. Begruendung: Aufsteiger ersetzen die Absteiger
    und sind meist ungefaehr so stark wie sie - deutlich schwaecher als der
    Liga-Schnitt. Den Liga-Schnitt (Staerke 1.0) zu nehmen, wuerde Aufsteiger
    systematisch ueberschaetzen.

    Shrinkage ("Schrumpfen" in Richtung des Ersatzwerts): Statt hart von
    Ersatzwert auf eigene Staerke umzuschalten, wird gleitend gemischt:

        staerke = (n * eigene_staerke + K * ersatzwert) / (n + K)

    n = Spiele des Teams im Trainingsfenster, K = SHRINKAGE_K = 10.
    Das ist ein gewichteter Durchschnitt, der Ersatzwert zaehlt wie K Spiele:
        n = 0  -> reiner Ersatzwert
        n = 1  -> 1/11 eigene Staerke, 10/11 Ersatzwert
        n = 10 -> je zur Haelfte
        n = 38 -> etwa 80 % eigene Staerke
    Je mehr eigene Spiele, desto mehr vertraut man den eigenen Daten. Eine
    einzelne Ausnahme-Partie kann die Staerke so nicht mehr auf 0 druecken.

    Das gilt nur fuer Aufsteiger der laufenden Saison (in der Vorsaison nicht
    in der Liga), getrennt fuer Angriff und Abwehr. Alle anderen Teams haben
    mindestens die volle Vorsaison im Training, bei ihnen ist das Problem
    nicht vorhanden. In Fenster B kann ein Aufsteiger auch Spiele aus
    frueheren Erstliga-Jahren haben (z.B. Leeds 2021-23); die zaehlen bei n mit.

    Mit gewichte (nur bei der Zeitgewichtung) ist n die Summe der Gewichte statt
    der Anzahl Spiele. Begruendung: n steht dafuer, wie viel man ueber das Team
    WEISS. Leeds hat 2025 zwar 76 alte Spiele im Training, aber wenn die kaum noch
    Gewicht haben, beruht die eigene Staerke in Wahrheit auf wenigen neuen
    Spielen. Mit n = 76 wuerde man ihr trotzdem fast voll vertrauen, und der
    Schutz gegen Zufallswerte am Saisonanfang waere ausgehebelt.

    training und spiele_heute haben hier noch die Spaltennamen der CSV
    (HomeTeam, AwayTeam), nicht die des Modellformats.
    """
    staerken = modell_heute["staerken"]

    # Die Absteiger haben in der Vorsaison eine volle Saison gespielt und sind
    # in beiden Fenstern im Training. Fehlen sie trotzdem, stimmt etwas nicht.
    for team in absteiger:
        assert team in staerken, f"Absteiger {team} fehlt im Trainingsmodell"

    ersatzwert = {
        "angriff": np.mean([staerken[team]["angriff"] for team in absteiger]),
        "abwehr": np.mean([staerken[team]["abwehr"] for team in absteiger]),
    }

    # Shrinkage fuer Aufsteiger, die schon eine eigene Staerke haben.
    for team in aufsteiger:
        if team in staerken:
            n = anzahl_spiele_im_training(training, team, gewichte)
            for art in ["angriff", "abwehr"]:
                eigene_staerke = staerken[team][art]
                staerken[team][art] = ((n * eigene_staerke + SHRINKAGE_K * ersatzwert[art])
                                       / (n + SHRINKAGE_K))

    # Teams, die heute spielen, aber gar keine eigene Staerke haben, bekommen
    # den reinen Ersatzwert - das entspricht der Formel mit n = 0.
    # Kein Sonderfall ist ein Team, das bisher NUR auswaerts (oder nur zuhause)
    # gespielt hat: berechne_staerken() bildet die Teamliste aus Heim- und
    # Auswaertsteams. Es hat also schon eine eigene Staerke und wurde oben
    # gemischt. Hier landen nur Teams ganz ohne Spiel im Training.
    anzahl_ersetzt = 0
    teams_heute = list(spiele_heute["HomeTeam"]) + list(spiele_heute["AwayTeam"])
    for team in teams_heute:
        if team not in staerken:
            staerken[team] = dict(ersatzwert)   # dict(...) = eigene Kopie pro Team
            anzahl_ersetzt += 1

    return anzahl_ersetzt


def poisson_wahrscheinlichkeit(k, lam):
    """
    Die Poisson-Formel: Wahrscheinlichkeit fuer GENAU k Tore,
    wenn im Schnitt lam (Lambda) Tore erwartet werden.

        P(k) = (lam^k * e^(-lam)) / k!

    k:   die konkrete Toranzahl (0, 1, 2, ...)
    lam: der erwartete Durchschnitt (z.B. 1.7)
    """
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def erwartete_tore(modell, heim, auswaerts):
    """
    Berechnet die erwarteten Tore beider Teams fuer ein Spiel.
    Formel:
        erwartete Heimtore   = Angriff(Heim)   * Abwehr(Auswaerts) * Liga-Heim-Schnitt
        erwartete Auswaertst.= Angriff(Auswaerts) * Abwehr(Heim)   * Liga-Auswaerts-Schnitt
    """
    staerken = modell["staerken"]

    # Die vier benoetigten Staerkewerte herausholen.
    angriff_heim = staerken[heim]["angriff"]
    abwehr_heim = staerken[heim]["abwehr"]
    angriff_auswaerts = staerken[auswaerts]["angriff"]
    abwehr_auswaerts = staerken[auswaerts]["abwehr"]

    erwartete_heimtore = angriff_heim * abwehr_auswaerts * modell["liga_heim_schnitt"]
    erwartete_auswaertstore = angriff_auswaerts * abwehr_heim * modell["liga_auswaerts_schnitt"]

    return erwartete_heimtore, erwartete_auswaertstore


def vorhersage(modell, heim, auswaerts, max_tore=10):
    """
    Die Hauptfunktion: berechnet fuer ein Spiel
      - die Wahrscheinlichkeit fuer Heimsieg / Remis / Auswaertssieg
      - die wahrscheinlichsten Ergebnisse (Top 4)

    max_tore: bis zu wie vielen Toren pro Team wir rechnen.
              Je hoeher, desto naeher summieren sich die Wahrscheinlichkeiten
              an 100 %. 10 ist ein guter Kompromiss: hoehere Ergebnisse sind
              so unwahrscheinlich, dass sie praktisch nichts mehr aendern.
    """

    # 1. Erwartete Tore (Lambda) fuer beide Teams.
    lam_heim, lam_auswaerts = erwartete_tore(modell, heim, auswaerts)

    # 2. Wir laufen ueber das Raster aller Ergebnisse und summieren auf.
    p_heimsieg = 0.0
    p_remis = 0.0
    p_auswaertssieg = 0.0
    ergebnisse = []  # Liste von (heimtore, auswaertstore, wahrscheinlichkeit)

    for i in range(max_tore + 1):          # i = Tore des Heimteams
        for j in range(max_tore + 1):      # j = Tore des Auswaertsteams
            # Wahrscheinlichkeit fuer genau dieses Ergebnis i:j.
            # Beide Teams als unabhaengig angenommen -> multiplizieren.
            p = poisson_wahrscheinlichkeit(i, lam_heim) * poisson_wahrscheinlichkeit(j, lam_auswaerts)

            ergebnisse.append((i, j, p))

            # Je nach Ausgang in den passenden Topf addieren.
            if i > j:
                p_heimsieg += p
            elif i == j:
                p_remis += p
            else:
                p_auswaertssieg += p

    # 3. Die wahrscheinlichsten Ergebnisse herausfinden:
    #    nach der Wahrscheinlichkeit (3. Element, Index 2) absteigend sortieren.
    ergebnisse.sort(key=lambda eintrag: eintrag[2], reverse=True)
    top_ergebnisse = ergebnisse[:4]

    return {
        "erwartete_heimtore": lam_heim,
        "erwartete_auswaertstore": lam_auswaerts,
        "p_heimsieg": p_heimsieg,
        "p_remis": p_remis,
        "p_auswaertssieg": p_auswaertssieg,
        "top_ergebnisse": top_ergebnisse,
    }


# Dieser Block laeuft NUR, wenn man die Datei direkt startet
# (also "python model.py"). Wenn Flask spaeter model.py importiert,
# wird dieser Block NICHT ausgefuehrt. Praktisch zum Ausprobieren.
if __name__ == "__main__":
    # Warum erst hier importieren? Das Modell selbst soll nicht wissen, woher
    # die Spiele kommen. Nur dieses Beispiel braucht echte Daten.
    from daten import ins_modellformat, lade_saisons

    spiele, _ = lade_saisons(["2324"])
    modell = berechne_staerken(ins_modellformat(spiele))

    heim = "Man City"
    auswaerts = "Burnley"
    ergebnis = vorhersage(modell, heim, auswaerts)

    print(f"Vorhersage: {heim} (Heim) gegen {auswaerts} (Auswaerts)")
    print(f"  Erwartete Tore: {ergebnis['erwartete_heimtore']:.2f} : {ergebnis['erwartete_auswaertstore']:.2f}")
    print()
    print(f"  Heimsieg:       {ergebnis['p_heimsieg'] * 100:5.1f} %")
    print(f"  Unentschieden:  {ergebnis['p_remis'] * 100:5.1f} %")
    print(f"  Auswaertssieg:  {ergebnis['p_auswaertssieg'] * 100:5.1f} %")
    print()
    print("  Wahrscheinlichste Ergebnisse:")
    for heimtore, auswaertstore, p in ergebnis["top_ergebnisse"]:
        print(f"    {heimtore}:{auswaertstore}  ({p * 100:.1f} %)")
