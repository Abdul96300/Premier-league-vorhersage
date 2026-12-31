# kennzahlen.py
# Die Kennzahlen, mit denen alle Backtests ihre Vorhersagen bewerten, alle mit
# numpy selbst berechnet.
#
# Warum eine eigene Datei? evaluate.py, backtest_saisons.py und zeitgewichtung.py
# sollen mit genau demselben Code bewerten. Sonst koennte ein Unterschied
# zwischen zwei Tabellen auch von einer leicht anderen Formel kommen.
#
# In allen Funktionen gilt:
#    p    = Vorhersagen, Form (Anzahl Spiele, 3)
#    wahr = echte Ergebnisse als 0/1-Tabelle, gleiche Form

import numpy as np

# Die feste Reihenfolge der drei Ausgaenge. Sie gilt fuer ALLE Arrays mit
# Vorhersagen oder Ergebnissen: Spalte 0 = Heimsieg (H), Spalte 1 = Remis
# (D, "draw"), Spalte 2 = Auswaertssieg (A). Die Buchstaben sind die aus der CSV-Spalte FTR.
AUSGAENGE = ["H", "D", "A"]


def accuracy(p, wahr):
    """
    Accuracy (Trefferquote): Wie oft war der wahrscheinlichste Ausgang
    auch der, der wirklich passiert ist?

        Accuracy = Anzahl richtiger Tipps / Anzahl Spiele

    argmax liefert pro Zeile die Spalte mit dem groessten Wert, also den
    "Tipp" des Modells (0 = Heimsieg, 1 = Remis, 2 = Auswaertssieg).

    Schwaeche: Es zaehlt nur richtig oder falsch. Ob das Modell 34 % oder 90 %
    fuer den Heimsieg gesagt hat, ist egal - Hauptsache, er war der groesste
    Wert. Wie sicher sich ein Modell war, geht verloren.
    """
    tipp = np.argmax(p, axis=1)
    ergebnis = np.argmax(wahr, axis=1)
    return np.mean(tipp == ergebnis)


def log_loss_pro_spiel(p, wahr):
    """
    Log-Loss fuer jedes Spiel einzeln, statt als Durchschnitt.

    log_loss() bildet daraus den Durchschnitt. Fuer die Unsicherheit in
    differenz_mit_unsicherheit() brauchen wir aber den Wert jedes einzelnen
    Spiels.
    """
    # p * wahr laesst pro Zeile nur den Wert beim echten Ausgang uebrig
    # (die anderen werden mit 0 multipliziert), sum(axis=1) holt ihn heraus.
    p_wahrer_ausgang = np.sum(p * wahr, axis=1)

    # Schutz: ln(0) waere minus unendlich. Wir setzen eine winzige Untergrenze,
    # damit ein einzelner Wert von exakt 0 nicht die ganze Rechnung sprengt.
    p_wahrer_ausgang = np.clip(p_wahrer_ausgang, 1e-15, 1.0)

    return -np.log(p_wahrer_ausgang)


def log_loss(p, wahr):
    """
    Log-Loss: Wie viel Wahrscheinlichkeit hat das Modell dem Ausgang gegeben,
    der wirklich passiert ist? Niedriger ist besser.

        Log-Loss = - Durchschnitt ueber alle Spiele von ln(p_wahrer_Ausgang)

    Beispiele fuer ein einzelnes Spiel:
        dem echten Ausgang 90 % gegeben -> -ln(0.90) = 0.11  (kleine Strafe)
        dem echten Ausgang 33 % gegeben -> -ln(0.33) = 1.11
        dem echten Ausgang  5 % gegeben -> -ln(0.05) = 3.00  (grosse Strafe)

    Warum der Logarithmus? Er bestraft ueberhebliche Fehler besonders hart:
    Wer sich sehr sicher ist und falsch liegt, verliert viel. So belohnt die
    Kennzahl Modelle, deren Prozentzahlen ehrlich sind.
    """
    return np.mean(log_loss_pro_spiel(p, wahr))


def brier_score(p, wahr):
    """
    Brier-Score (Mehrklassen-Version): der quadrierte Abstand zwischen
    Vorhersage und echtem Ergebnis, ueber alle drei Ausgaenge. Niedriger ist
    besser, 0 waere perfekt, 2 das schlechtestmoegliche Ergebnis.

        Brier = Durchschnitt ueber alle Spiele von
                (p_H - wahr_H)^2 + (p_D - wahr_D)^2 + (p_A - wahr_A)^2

    Beispiel: Vorhersage [0.6, 0.25, 0.15], echt war Heimsieg [1, 0, 0]
        (0.6 - 1)^2 + (0.25 - 0)^2 + (0.15 - 0)^2 = 0.16 + 0.0625 + 0.0225 = 0.245

    Unterschied zum Log-Loss: Auch hier zaehlt, wie sicher das Modell war,
    aber Fehler werden durch das Quadrat milder bestraft als durch den
    Logarithmus. Ein einzelner grober Ausreisser faellt weniger ins Gewicht.
    """
    return np.mean(np.sum((p - wahr) ** 2, axis=1))


def differenz_mit_unsicherheit(p_1, p_2, wahr):
    """
    Wie sicher ist ein Unterschied im Log-Loss zwischen zwei Modellen?

    Vorgehen: Fuer jedes Spiel die Differenz Log-Loss(Modell 1) minus
    Log-Loss(Modell 2) bilden. Davon den Mittelwert und den Standardfehler:

        Standardfehler = Standardabweichung der Differenzen / Wurzel(Anzahl Spiele)
        Bereich        = Mittelwert +/- 1.96 * Standardfehler

    Warum gepaart (Spiel fuer Spiel)? Beide Modelle sagen dieselben Spiele
    vorher. Manche Spiele sind fuer jedes Modell schwer (Ueberraschungen).
    Vergleicht man pro Spiel, faellt diese gemeinsame Schwierigkeit heraus und
    uebrig bleibt der echte Unterschied zwischen den Modellen.

    Lesart: negativ = Modell 1 besser, positiv = Modell 2 besser. Enthaelt der
    Bereich die 0, ist der Unterschied nicht von Zufall zu unterscheiden.

    ACHTUNG, grobe Faustregel und kein formaler Test: Die 1.96 stammen aus der
    Normalverteilung (ca. 95 %), und es wird angenommen, dass die Spiele
    voneinander unabhaengig sind. Das stimmt nur ungefaehr - dieselben Teams
    spielen immer wieder. Der echte Unsicherheitsbereich ist eher etwas breiter.
    """
    werte_1 = log_loss_pro_spiel(p_1, wahr)
    werte_2 = log_loss_pro_spiel(p_2, wahr)

    differenzen = werte_1 - werte_2
    standardfehler = np.std(differenzen, ddof=1) / np.sqrt(len(differenzen))
    return np.mean(differenzen), 1.96 * standardfehler
