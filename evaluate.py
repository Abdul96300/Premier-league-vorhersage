# evaluate.py
# Backtest fuer das Poisson-Modell aus model.py.
#
# Die Frage: Wie gut sagt das Modell Spiele vorher, die es beim Berechnen der
# Staerken NICHT gesehen hat? Wuerde man die Staerken aus der ganzen Saison
# berechnen und damit Spiele derselben Saison "vorhersagen", kennt das Modell
# die Ergebnisse schon - das waere wie eine Klausur, deren Loesungen man vorher
# gesehen hat. Deshalb trennen wir hier streng nach Zeit.
#
# Vorgehen:
#   1. Saison nach Datum sortieren und in der Mitte teilen.
#        Hinrunde   = Training (nur daraus werden die Staerken berechnet)
#        Rueckrunde = Test     (diese Spiele werden vorhergesagt)
#   2. Fuer jedes Testspiel vier Vorhersagen (Heimsieg / Remis / Auswaertssieg):
#        a)  Basislinie: die Ergebnis-Haeufigkeiten der Hinrunde
#        b)  das Poisson-Modell aus model.py, nur auf der Hinrunde berechnet
#        b2) dasselbe Poisson-Modell, aber vor jedem Spieltag mit allen bis
#            dahin gespielten Spielen neu berechnet (Walk-Forward)
#        c)  der Buchmacher Pinnacle als Vergleichsmassstab
#   3. Alle mit denselben drei Kennzahlen bewerten.
#
# Diese Datei aendert nichts an model.py oder app.py, sie benutzt model.py nur.
# Start:  python3 evaluate.py

import os
from pathlib import Path

import numpy as np

import model
from daten import ins_modellformat, lade_saisons
from kennzahlen import (
    AUSGAENGE,
    accuracy,
    brier_score,
    differenz_mit_unsicherheit,
    log_loss,
)

# Dieser Backtest benutzt nur die Saison 2023/24.
SAISON = "2324"

# Relativ zu dieser Datei und nicht zum aktuellen Ordner, damit das Skript von
# ueberall aus gestartet werden kann.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "backtest.md"


# ---------------------------------------------------------------------------
# 1. Daten zeitlich teilen
# ---------------------------------------------------------------------------

def teile_saison(saison):
    """
    Teilt die Saison zeitlich in Hinrunde (Training) und Rueckrunde (Test).

    Warum kein zufaelliger Split? In der Realitaet kennt man vor einem Spiel
    nur die Vergangenheit. Ein zufaelliger Split wuerde Spiele aus dem Mai ins
    Training mischen, um Spiele aus dem Januar vorherzusagen - das Modell
    wuerde also in die Zukunft schauen und zu gut aussehen.

    Warum am Datum schneiden und nicht genau bei Spiel Nummer 190? Die
    Saisonmitte faellt auf einen Spieltag, an dem mehrere Spiele stattfinden.
    Wir nehmen das Datum des mittleren Spiels als Stichtag: alles VOR diesem
    Tag ist Training, alles AB diesem Tag ist Test. So liegt jedes Testspiel
    zeitlich nach jedem Trainingsspiel. Die Haelften sind dadurch nicht exakt
    gleich gross, aber sauber getrennt.
    """
    mitte = len(saison) // 2
    stichtag = saison["datum"].iloc[mitte]

    hinrunde = saison[saison["datum"] < stichtag]
    rueckrunde = saison[saison["datum"] >= stichtag]

    return hinrunde, rueckrunde


def tatsaechliche_ausgaenge(rueckrunde):
    """
    Wandelt die echten Ergebnisse der Testspiele in eine Tabelle aus 0 und 1
    um (sogenanntes One-Hot-Encoding). Jede Zeile ist ein Spiel, in genau einer
    der drei Spalten steht eine 1 - beim Ausgang, der wirklich passiert ist.

        Heimsieg      -> [1, 0, 0]
        Remis         -> [0, 1, 0]
        Auswaertssieg -> [0, 0, 1]

    Warum diese Form? Dann haben echte Ergebnisse und Vorhersagen dieselbe
    Form (Zeilen = Spiele, 3 Spalten), und die Kennzahlen lassen sich direkt
    Spalte fuer Spalte vergleichen.
    """
    anzahl_spiele = len(rueckrunde)
    wahr = np.zeros((anzahl_spiele, 3))

    for zeile, ergebnis in enumerate(rueckrunde["FTR"]):
        spalte = AUSGAENGE.index(ergebnis)   # "H" -> 0, "D" -> 1, "A" -> 2
        wahr[zeile, spalte] = 1.0

    return wahr


# ---------------------------------------------------------------------------
# 2. Die vier Vorhersage-Varianten
#    Jede gibt ein Array zurueck: eine Zeile pro Testspiel, drei Spalten
#    (P(Heimsieg), P(Remis), P(Auswaertssieg)), jede Zeile summiert sich zu 1.
# ---------------------------------------------------------------------------

def basislinie_vorhersagen(hinrunde, anzahl_testspiele):
    """
    a) Basislinie: Wie oft gab es in der Hinrunde Heimsieg, Remis und
       Auswaertssieg? Genau diese Anteile sagen wir fuer JEDES Testspiel
       voraus - egal wer spielt.

    Warum so ein "dummes" Modell? Es ist die Messlatte. Ein Modell, das die
    Teams kennt, muss mindestens besser sein als eines, das nur weiss, dass
    Heimteams oft gewinnen. Sonst bringt die ganze Staerke-Berechnung nichts.
    """
    anteile = []
    for ausgang in AUSGAENGE:
        # (hinrunde["FTR"] == ausgang) ist eine Spalte aus True/False.
        # mean() davon ist der Anteil der True-Werte, also die Haeufigkeit.
        anteile.append((hinrunde["FTR"] == ausgang).mean())

    # Dieselbe Zeile fuer jedes Testspiel wiederholen.
    return np.array([anteile] * anzahl_testspiele)


def poisson_fuer_spiele(staerken_modell, spiele):
    """
    Sagt fuer die uebergebenen Spiele mit einem fertig berechneten Modell
    Heimsieg / Remis / Auswaertssieg vorher. Gibt eine Liste von Zeilen
    zurueck, eine Zeile [p_H, p_D, p_A] pro Spiel.

    Warum eine eigene Funktion? Beide Poisson-Varianten (b und b2) benutzen
    genau diesen Code. Sie unterscheiden sich NUR darin, aus welchen Spielen
    das Modell berechnet wird. So ist sichergestellt, dass ein Unterschied in
    der Tabelle wirklich vom Neuberechnen kommt und nicht von abweichendem Code.
    """
    zeilen = []
    for heim, auswaerts in zip(spiele["HomeTeam"], spiele["AwayTeam"]):
        ergebnis = model.vorhersage(staerken_modell, heim, auswaerts)
        p = [ergebnis["p_heimsieg"], ergebnis["p_remis"], ergebnis["p_auswaertssieg"]]

        # Normalisieren: model.vorhersage() rechnet nur bis max_tore=10 Tore pro
        # Team, deshalb ist die Summe minimal kleiner als 1 (siehe README).
        # Damit alle Varianten fair verglichen werden, teilen wir durch
        # die Summe. An den Verhaeltnissen aendert das praktisch nichts.
        summe = sum(p)
        zeilen.append([wert / summe for wert in p])

    return zeilen


def poisson_vorhersagen(hinrunde, rueckrunde):
    """
    b) Das eigene Poisson-Modell. Die Staerken werden NUR aus der Hinrunde
       berechnet - das ist der entscheidende Punkt gegen ein Datenleck.
       Danach wird fuer jedes Testspiel model.vorhersage() aufgerufen,
       also exakt dieselbe Funktion, die auch die App benutzt.
    """
    modell_hinrunde = model.berechne_staerken(ins_modellformat(hinrunde))
    return np.array(poisson_fuer_spiele(modell_hinrunde, rueckrunde))


def poisson_walk_forward_vorhersagen(saison, rueckrunde):
    """
    b2) Poisson-Modell mit Walk-Forward.

    Das Problem von b): Die Staerken sind ab dem Stichtag eingefroren. Ein
    Spiel im Mai wird nur mit Wissen aus der Hinrunde vorhergesagt, obwohl bis
    dahin schon viele weitere Spiele gespielt wurden.

    Walk-Forward macht es so, wie man es in der Realitaet tun wuerde: Vor
    jedem Datum werden die Staerken aus ALLEN Spielen neu berechnet, die bis
    dahin stattgefunden haben - und nur aus diesen. Damit werden die Spiele
    dieses Datums vorhergesagt. Dann "geht man einen Schritt weiter" zum
    naechsten Datum, und die gerade vorhergesagten Spiele wandern ins Training.

    Getestet werden dieselben Spiele wie bei b) (gleicher Stichtag), damit
    die Zeilen der Tabelle direkt vergleichbar sind.
    """
    zeilen = []
    # Merkt sich die Zeilennummern der Spiele in der Reihenfolge, in der sie
    # vorhergesagt wurden - fuer den Reihenfolge-Check am Ende.
    vorhergesagte_spiele = []

    # groupby("datum") fasst die Testspiele nach Datum zusammen: Pro Durchlauf
    # bekommen wir EIN Datum und alle Spiele, die an diesem Tag stattfanden.
    # So wird pro Datum nur einmal neu berechnet, nicht fuer jedes Spiel.
    # Die Daten kommen dabei aufsteigend sortiert, also in zeitlicher Folge.
    for datum, spiele_an_diesem_tag in rueckrunde.groupby("datum"):
        # Training = alle Spiele STRIKT vor diesem Datum. Auch Spiele vom
        # selben Tag gehoeren nicht dazu: Deren Ergebnis kennt man vor dem
        # Anpfiff noch nicht (oder nur teilweise, je nach Anstosszeit).
        bisher_gespielt = saison[saison["datum"] < datum]

        # Sicherheitscheck gegen ein Datenleck, fuer jedes Datum einzeln.
        assert bisher_gespielt["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

        modell_bis_heute = model.berechne_staerken(ins_modellformat(bisher_gespielt))
        zeilen.extend(poisson_fuer_spiele(modell_bis_heute, spiele_an_diesem_tag))
        vorhergesagte_spiele.extend(spiele_an_diesem_tag.index)

    # Die Kennzahlen vergleichen Zeile fuer Zeile mit den echten Ergebnissen
    # aus tatsaechliche_ausgaenge(). Deshalb muss die Reihenfolge exakt der von
    # rueckrunde entsprechen - sonst wuerde Spiel A mit dem Ergebnis von
    # Spiel B verglichen, und die Zahlen waeren unbemerkt falsch.
    assert vorhergesagte_spiele == list(rueckrunde.index), "Reihenfolge der Spiele stimmt nicht!"

    return np.array(zeilen)


def buchmacher_vorhersagen(rueckrunde):
    """
    c) Buchmacher Pinnacle. Die Spalten PSH, PSD, PSA sind die Quoten fuer
       Heimsieg, Remis und Auswaertssieg, erhoben VOR dem Spiel - also kein
       Datenleck, diese Information war vor dem Anpfiff oeffentlich.

    Von der Quote zur Wahrscheinlichkeit: Eine Quote von 2.0 bedeutet
    "fuer 1 Euro Einsatz gibt es 2 Euro zurueck", das entspricht 1/2.0 = 50 %.
    Addiert man 1/Quote fuer alle drei Ausgaenge, kommt aber etwas ueber 100 %
    heraus (z.B. 102 %). Dieser Ueberschuss ist die Marge des Buchmachers,
    sein eingebauter Gewinn. Teilt man jede Zeile durch ihre Summe, faellt die
    Marge heraus und es bleiben echte Wahrscheinlichkeiten, die zu 1 summieren.

    Warum Pinnacle? Pinnacle gilt als besonders scharfer Buchmacher mit kleiner
    Marge. Seine Quoten sind ein realistischer Massstab dafuer, was mit sehr
    viel mehr Information (Verletzungen, Form) moeglich ist.
    """
    quoten = rueckrunde[["PSH", "PSD", "PSA"]].to_numpy()
    roh = 1 / quoten

    # sum(axis=1) = Summe pro Zeile (pro Spiel). keepdims=True sorgt dafuer,
    # dass numpy jede Zeile durch IHRE eigene Summe teilt.
    return roh / roh.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 3. Zusatzauswertung (die Kennzahlen selbst stehen in kennzahlen.py)
# ---------------------------------------------------------------------------

def anzahl_remis_tipps(p):
    """
    Bei wie vielen Spielen ist Remis der wahrscheinlichste Ausgang?

    Warum interessant? Remis kommt oft vor, ist aber selten der wahrscheinlichste
    der drei Ausgaenge. Tippt ein Modell nie Remis, liegt es bei jedem echten
    Remis falsch - das begrenzt die Accuracy, egal wie gut die Prozente sind.
    """
    return int(np.sum(np.argmax(p, axis=1) == AUSGAENGE.index("D")))


def anzahl_unterschiedlicher_tipps(p_a, p_b):
    """
    Zaehlt, bei wie vielen Spielen zwei Modelle einen ANDEREN Ausgang als
    wahrscheinlichsten nennen.

    Warum interessant? Die Accuracy zweier Modelle kann sich nur bei genau
    diesen Spielen unterscheiden - bei allen anderen tippen beide gleich und
    liegen gemeinsam richtig oder gemeinsam falsch. Ist die Zahl klein,
    aendert Walk-Forward vor allem die Prozentzahlen, kaum aber die Tipps.
    """
    tipp_a = np.argmax(p_a, axis=1)
    tipp_b = np.argmax(p_b, axis=1)
    return int(np.sum(tipp_a != tipp_b))


# ---------------------------------------------------------------------------
# 4. Ausgabe
# ---------------------------------------------------------------------------

def beschreibe_split(hinrunde, rueckrunde):
    """
    Erzeugt die Textzeilen, die den Split beschreiben. Wird fuer Konsole und
    Markdown-Datei gleichermassen benutzt, damit beide dasselbe zeigen.
    """
    zaehler = rueckrunde["FTR"].value_counts()
    return [
        f"Training (Hinrunde):  {len(hinrunde)} Spiele, "
        f"{hinrunde['datum'].min():%d.%m.%Y} bis {hinrunde['datum'].max():%d.%m.%Y}",
        f"Test (Rueckrunde):    {len(rueckrunde)} Spiele, "
        f"{rueckrunde['datum'].min():%d.%m.%Y} bis {rueckrunde['datum'].max():%d.%m.%Y}",
        f"Echte Ausgaenge im Test: Heimsieg {zaehler.get('H', 0)}, "
        f"Remis {zaehler.get('D', 0)}, Auswaertssieg {zaehler.get('A', 0)}",
    ]


def drucke_tabelle(split_zeilen, ergebnisse):
    """Gibt den Split und die Ergebnistabelle in der Konsole aus."""
    print("Backtest Saison 2023/24")
    print()
    for zeile in split_zeilen:
        print(zeile)
    print()

    print(f"{'Modell':<38}{'Accuracy':>10}{'Log-Loss':>11}{'Brier-Score':>13}")
    print("-" * 72)
    for name, acc, ll, bs in ergebnisse:
        print(f"{name:<38}{acc * 100:>8.1f} %{ll:>11.3f}{bs:>13.3f}")
    print()
    print("Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser.")


def schreibe_markdown(pfad, split_zeilen, ergebnisse, zusatz_zeilen):
    """Schreibt dieselben Ergebnisse als Markdown-Tabelle in eine Datei."""
    # Den Ordner results/ anlegen, falls es ihn noch nicht gibt.
    # exist_ok=True: kein Fehler, wenn er schon existiert.
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    zeilen = ["# Backtest Saison 2023/24", ""]
    for zeile in split_zeilen:
        # Zwei Leerzeichen am Zeilenende = Zeilenumbruch in Markdown.
        zeilen.append(zeile + "  ")
    zeilen.append("")
    zeilen.append("| Modell | Accuracy | Log-Loss | Brier-Score |")
    zeilen.append("|---|---:|---:|---:|")
    for name, acc, ll, bs in ergebnisse:
        zeilen.append(f"| {name} | {acc * 100:.1f} % | {ll:.3f} | {bs:.3f} |")
    zeilen.append("")
    zeilen.append("Die beiden Poisson-Zeilen unterscheiden sich nur darin, woraus die "
                  "Staerken berechnet werden: einmal aus der Hinrunde (model.py) oder vor "
                  "jedem Spieltag neu aus allen bis dahin gespielten Spielen (Walk-Forward).")
    zeilen.append("")
    zeilen.append("- **Accuracy:** Anteil der Spiele, bei denen der wahrscheinlichste "
                  "Ausgang eingetreten ist. Hoeher ist besser.")
    zeilen.append("- **Log-Loss:** Durchschnitt von -ln(Wahrscheinlichkeit des echten "
                  "Ausgangs). Bestraft sichere Fehlprognosen stark. Niedriger ist besser.")
    zeilen.append("- **Brier-Score:** Quadrierter Abstand zwischen Vorhersage und "
                  "Ergebnis ueber Heimsieg/Remis/Auswaertssieg (0 bis 2). Niedriger ist besser.")
    zeilen.append("")
    zeilen.append("## Zusatzauswertung")
    zeilen.append("")
    for zeile in zusatz_zeilen:
        zeilen.append(f"- {zeile}")
    zeilen.append("")
    zeilen.append("Log-Loss-Differenz: Mittelwert pro Spiel +/- 1,96 Standardfehler. Negativ = "
                  "Walk-Forward besser. Enthaelt der Bereich die 0, ist der Unterschied nicht "
                  "von Zufall zu unterscheiden. Grobe Faustregel, kein formaler Test.")
    zeilen.append("")
    zeilen.append("Erzeugt mit `python3 evaluate.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(zeilen) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    saison, _ = lade_saisons([SAISON])
    hinrunde, rueckrunde = teile_saison(saison)

    # Sicherheitscheck gegen ein Datenleck: Das letzte Trainingsspiel muss vor
    # dem ersten Testspiel liegen. Wenn nicht, bricht das Programm hier ab,
    # statt stillschweigend geschoente Zahlen zu liefern.
    assert hinrunde["datum"].max() < rueckrunde["datum"].min(), "Datenleck im Split!"

    wahr = tatsaechliche_ausgaenge(rueckrunde)

    # Die beiden Poisson-Varianten bekommen eigene Variablen, weil wir sie
    # unten in der Zusatzauswertung noch einmal direkt vergleichen.
    p_statisch = poisson_vorhersagen(hinrunde, rueckrunde)
    p_walk_forward = poisson_walk_forward_vorhersagen(saison, rueckrunde)

    vorhersagen = {
        "Basislinie (Haeufigkeiten Hinrunde)": basislinie_vorhersagen(hinrunde, len(rueckrunde)),
        "Poisson-Modell (model.py)": p_statisch,
        "Poisson-Modell (Walk-Forward)": p_walk_forward,
        "Buchmacher (Pinnacle)": buchmacher_vorhersagen(rueckrunde),
    }

    ergebnisse = []
    for name, p in vorhersagen.items():
        # Die Kennzahlen setzen voraus, dass jede Zeile eine vollstaendige
        # Wahrscheinlichkeitsverteilung ist (Summe 1). Lieber hier pruefen,
        # als mit falschen Eingaben scheinbar gueltige Zahlen zu berechnen.
        assert np.allclose(p.sum(axis=1), 1.0), f"{name}: Zeilen summieren nicht zu 1"

        ergebnisse.append((name, accuracy(p, wahr), log_loss(p, wahr), brier_score(p, wahr)))

    split_zeilen = beschreibe_split(hinrunde, rueckrunde)
    drucke_tabelle(split_zeilen, ergebnisse)

    # Zusatzauswertung: Wie oft wird Remis getippt, und wie stark aendert
    # Walk-Forward die Vorhersagen gegenueber dem statischen Modell?
    # Als Liste von Texten, damit Konsole und Markdown dasselbe zeigen.
    # Neuberechnungen = Anzahl verschiedener Daten in der Rueckrunde, weil
    # poisson_walk_forward_vorhersagen() pro Datum genau einmal rechnet.
    anzahl = len(rueckrunde)
    zusatz_zeilen = []
    for name, p in vorhersagen.items():
        zusatz_zeilen.append(f"Remis-Tipps {name}: {anzahl_remis_tipps(p)} von {anzahl}")

    unterschiede = anzahl_unterschiedlicher_tipps(p_statisch, p_walk_forward)
    mittel, bereich = differenz_mit_unsicherheit(p_walk_forward, p_statisch, wahr)
    zusatz_zeilen.append(f"Walk-Forward: Staerken neu berechnet an "
                         f"{rueckrunde['datum'].nunique()} verschiedenen Tagen")
    zusatz_zeilen.append(f"Walk-Forward: Tipp (wahrscheinlichster Ausgang) anders als beim "
                         f"statischen Modell bei {unterschiede} von {anzahl} Spielen")
    zusatz_zeilen.append(f"Log-Loss-Differenz Walk-Forward minus statisch: "
                         f"{mittel:+.4f} +/- {bereich:.4f}")

    print()
    print("Zusatzauswertung:")
    for zeile in zusatz_zeilen:
        print(f"  {zeile}")

    schreibe_markdown(ERGEBNIS_PFAD, split_zeilen, ergebnisse, zusatz_zeilen)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
