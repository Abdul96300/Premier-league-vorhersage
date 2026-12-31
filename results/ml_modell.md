# Logistische Regression gegen Poisson-Modell

Frage: Sagt eine logistische Regression besser vorher als das Poisson-Modell, wenn sie zusaetzlich Form und Schuesse aufs Tor kennt?

**Wichtig:** 2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist deshalb kein unberuehrter Test. Der echte Test mit der Saison 2026/27 kommt noch, sie wurde hier weder geladen noch ausgewertet.

Merkmale, alle nur aus Spielen strikt vor dem Datum:

- **Poisson:** ln(p_H/p_D) und ln(p_A/p_D) aus dem zeitgewichteten Poisson-Modell (H = 540 Tage)
- **Form:** Tordifferenz und Differenz der Schuesse aufs Tor aus den letzten 10 Spielen (laufende und vorige Saison), geteilt durch 10, Heimteam minus Auswaertsteam

## 1. Auswahl (Training 2022/23, Log-Loss auf 2023/24)

```
Poisson        alpha =    0.1: 0.9528
Poisson        alpha =      1: 0.9530
Poisson        alpha =     10: 0.9558
Poisson        alpha =    100: 0.9757
Poisson        alpha =   1000: 1.0287
Poisson + Form alpha =    0.1: 0.9435
Poisson + Form alpha =      1: 0.9434  <- gewaehlt
Poisson + Form alpha =     10: 0.9437
Poisson + Form alpha =    100: 0.9552
Poisson + Form alpha =   1000: 1.0081
```

Zum Vergleich, Poisson zeitgewichtet (H = 540) auf denselben Spielen: 0.9275. Dieser Wert ist etwas geschoent, weil H auf derselben Saison gewaehlt wurde.

## 2. Vergleich mit Poisson + Form, alpha = 1

- 2024/25: Training 2022/23, 2023/24; 380 Spiele bewertet, 0 ohne Pinnacle-Quoten ausgelassen
- 2025/26: Training 2022/23, 2023/24, 2024/25; 210 Spiele bewertet, 170 ohne Pinnacle-Quoten ausgelassen

| Saison | Modell | Spiele | Accuracy | Log-Loss | Brier-Score | P(echt) < 1 % |
|---|---|---:|---:|---:|---:|---:|
| 2024/25 | Basislinie (Haeufigkeiten) | 380 | 40.8 % | 1.082 | 0.656 | 0 |
| 2024/25 | Poisson zeitgewichtet (H = 540) | 380 | 52.6 % | 0.987 | 0.590 | 0 |
| 2024/25 | Logistische Regression | 380 | 52.4 % | 0.994 | 0.594 | 0 |
| 2024/25 | Buchmacher (Pinnacle) | 380 | 53.9 % | 0.970 | 0.579 | 0 |
| 2025/26 | Basislinie (Haeufigkeiten) | 210 | 45.2 % | 1.072 | 0.648 | 0 |
| 2025/26 | Poisson zeitgewichtet (H = 540) | 210 | 48.6 % | 1.000 | 0.598 | 0 |
| 2025/26 | Logistische Regression | 210 | 51.4 % | 0.995 | 0.595 | 0 |
| 2025/26 | Buchmacher (Pinnacle) | 210 | 52.4 % | 0.989 | 0.592 | 0 |
| Gesamt | Basislinie (Haeufigkeiten) | 590 | 42.4 % | 1.079 | 0.653 | 0 |
| Gesamt | Poisson zeitgewichtet (H = 540) | 590 | 51.2 % | 0.991 | 0.593 | 0 |
| Gesamt | Logistische Regression | 590 | 52.0 % | 0.995 | 0.594 | 0 |
| Gesamt | Buchmacher (Pinnacle) | 590 | 53.4 % | 0.977 | 0.583 | 0 |

Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser. P(echt) < 1 %: Anzahl Spiele, bei denen das Modell dem echten Ausgang weniger als 1 % gab.

**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 Standardfehler. Negativ = Regression besser. Grobe Faustregel, kein formaler Test.

- Regression minus Poisson zeitgewichtet: +0.0034 +/- 0.0146 (nicht von Zufall zu unterscheiden)
- Regression minus Pinnacle: +0.0177 +/- 0.0147 (Bereich enthaelt die 0 nicht)

## 3. Koeffizienten des Modells fuer 2025/26

| Ausgang | ln(p_H/p_D) | ln(p_A/p_D) | Form Tore | Form Schuesse |
|---|---:|---:|---:|---:|
| H | +0.410 | +0.021 | -0.090 | +0.337 |
| D | -0.206 | -0.179 | +0.012 | -0.008 |
| A | -0.204 | +0.158 | +0.078 | -0.329 |

Lesart: Steigt ein Merkmal um eine Standardabweichung (aus den Trainingsspielen) und bleiben die anderen gleich, aendert sich ln(p_H / p_D) um den Wert in Zeile H minus den Wert in Zeile D (fuer A genauso). Ein positiver Unterschied macht den Ausgang also im Verhaeltnis zum Remis wahrscheinlicher.

Erzeugt mit `python3 lade_daten.py` und `python3 ml_modell.py`.
