# Tests fuer kennzahlen.py. Alle erwarteten Werte sind von Hand gerechnet.

import math

import numpy as np
import pytest

import kennzahlen

# Spiel 1: Heimsieg mit 50 % vorhergesagt. Spiel 2: Auswaertssieg mit 25 %.
P = np.array([[0.5, 0.25, 0.25], [0.5, 0.25, 0.25]])
WAHR = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_accuracy():
    # Beide Male ist Heimsieg der Tipp, nur im ersten Spiel stimmt er.
    assert kennzahlen.accuracy(P, WAHR) == 0.5


def test_log_loss():
    # -ln(1/2) = ln 2 und -ln(1/4) = 2 * ln 2, Durchschnitt 1.5 * ln 2
    assert kennzahlen.log_loss_pro_spiel(P, WAHR) == pytest.approx([math.log(2), 2 * math.log(2)])
    assert kennzahlen.log_loss(P, WAHR) == pytest.approx(1.5 * math.log(2))


def test_log_loss_bleibt_bei_0_prozent_endlich():
    p = np.array([[0.0, 0.5, 0.5]])
    wahr = np.array([[1.0, 0.0, 0.0]])
    assert kennzahlen.log_loss(p, wahr) == pytest.approx(-math.log(1e-15))


def test_brier_score():
    # Spiel 1: 0.5^2  + 0.25^2 + 0.25^2 = 0.375
    # Spiel 2: 0.5^2  + 0.25^2 + 0.75^2 = 0.875
    assert kennzahlen.brier_score(P, WAHR) == pytest.approx(0.625)


def test_differenz_mit_unsicherheit():
    # Modell 2 gibt immer 1/4, 1/4, 1/2. Log-Loss pro Spiel in Einheiten von ln 2:
    #   Modell 1: 1, 2    Modell 2: 2, 1    Differenzen: -1, +1
    # Mittelwert 0, Standardabweichung Wurzel(2), Standardfehler Wurzel(2)/Wurzel(2) = 1
    p_2 = np.array([[0.25, 0.25, 0.5], [0.25, 0.25, 0.5]])
    mittel, bereich = kennzahlen.differenz_mit_unsicherheit(P, p_2, WAHR)
    assert mittel == pytest.approx(0)
    assert bereich == pytest.approx(1.96 * math.log(2))


def test_differenz_ist_negativ_wenn_modell_1_besser_ist():
    # Modell 1 gibt dem echten Ausgang 1/2 und 1/2, Modell 2 nur 1/4 und 1/2.
    # Differenzen: ln 2 - 2 * ln 2 = -ln 2 und 0, Mittelwert -0.5 * ln 2
    p_1 = np.array([[0.5, 0.25, 0.25], [0.25, 0.25, 0.5]])
    p_2 = np.array([[0.25, 0.25, 0.5], [0.25, 0.25, 0.5]])
    mittel, _ = kennzahlen.differenz_mit_unsicherheit(p_1, p_2, WAHR)
    assert mittel == pytest.approx(-0.5 * math.log(2))
