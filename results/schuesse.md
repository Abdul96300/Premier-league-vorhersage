# Schuesse aufs Tor: Staerken aus Toren und Schuessen

Frage: Sagt das Poisson-Modell besser vorher, wenn Angriff und Abwehr auch aus Schuessen aufs Tor berechnet werden statt nur aus Toren?

**Wichtig:** 2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist deshalb kein unberuehrter Test. 2026/27 wurde weder geladen noch ausgewertet. Das Modell tritt auch nicht im Abschlusstest an, ein sauberer Test braeuchte die Saison 2027/28.

Nach Zeitgewichtung, logistischer Regression und Gegnerstaerke ist das schon das vierte Experiment auf denselben beiden Saisons. Mit jedem weiteren steigt das Risiko, dass eines nur durch Zufall gut aussieht.

Modell: `Staerke = (1 - Anteil) * Staerke aus Toren + Anteil * Staerke aus Schuessen aufs Tor`. Beide Staerken kommen aus derselben Formel. Trainingsspiele, Gewichte (H = 540 Tage), Aufsteiger-Mischung (K = 10) und Liga-Schnitte sind dieselben wie beim zeitgewichteten Poisson-Modell.

## 1. Auswahl des Anteils (nur 2023/24, Log-Loss)

- Anteil der Schuesse  25 %: 0.9264  <- gewaehlt
- Anteil der Schuesse  50 %: 0.9272
- Anteil der Schuesse  75 %: 0.9301
- Anteil der Schuesse 100 %: 0.9349

Zum Vergleich, Poisson zeitgewichtet (H = 540) auf denselben Spielen: 0.9275. Das entspricht einem Anteil von 0 %. Alle Werte sind etwas geschoent, weil H auf dieser Saison gewaehlt wurde. Der gewaehlte Anteil ist es zusaetzlich, weil er der beste von vier ist.

Gewaehlt wurde der kleinste Kandidat. Ob ein noch kleinerer Anteil besser waere, ist offen. Die Kandidaten wurden nach dem Lauf bewusst nicht erweitert.

## 2. Vergleich mit 25 % Schuessen

- 2024/25: 380 Spiele bewertet, 0 ohne Pinnacle-Quoten ausgelassen
- 2025/26: 210 Spiele bewertet, 170 ohne Pinnacle-Quoten ausgelassen

| Saison | Modell | Spiele | Accuracy | Log-Loss | Brier-Score | P(echt) < 1 % |
|---|---|---:|---:|---:|---:|---:|
| 2024/25 | Basislinie (Haeufigkeiten) | 380 | 40.8 % | 1.082 | 0.656 | 0 |
| 2024/25 | Poisson A (Aktuell + Vorsaison) | 380 | 53.2 % | 0.975 | 0.583 | 0 |
| 2024/25 | Poisson zeitgewichtet (H = 540) | 380 | 52.6 % | 0.987 | 0.590 | 0 |
| 2024/25 | Poisson mit Schuessen aufs Tor | 380 | 52.6 % | 0.986 | 0.589 | 0 |
| 2024/25 | Buchmacher (Pinnacle) | 380 | 53.9 % | 0.970 | 0.579 | 0 |
| 2025/26 | Basislinie (Haeufigkeiten) | 210 | 45.2 % | 1.072 | 0.648 | 0 |
| 2025/26 | Poisson A (Aktuell + Vorsaison) | 210 | 50.0 % | 1.022 | 0.613 | 0 |
| 2025/26 | Poisson zeitgewichtet (H = 540) | 210 | 48.6 % | 1.000 | 0.598 | 0 |
| 2025/26 | Poisson mit Schuessen aufs Tor | 210 | 50.5 % | 0.999 | 0.597 | 0 |
| 2025/26 | Buchmacher (Pinnacle) | 210 | 52.4 % | 0.989 | 0.592 | 0 |
| Gesamt | Basislinie (Haeufigkeiten) | 590 | 42.4 % | 1.079 | 0.653 | 0 |
| Gesamt | Poisson A (Aktuell + Vorsaison) | 590 | 52.0 % | 0.992 | 0.594 | 0 |
| Gesamt | Poisson zeitgewichtet (H = 540) | 590 | 51.2 % | 0.991 | 0.593 | 0 |
| Gesamt | Poisson mit Schuessen aufs Tor | 590 | 51.9 % | 0.991 | 0.592 | 0 |
| Gesamt | Buchmacher (Pinnacle) | 590 | 53.4 % | 0.977 | 0.583 | 0 |

Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser. P(echt) < 1 %: Anzahl Spiele, bei denen das Modell dem echten Ausgang weniger als 1 % gab.

**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 Standardfehler. Negativ = Modell mit Schuessen besser. Grobe Faustregel, kein formaler Test.

- Mit Schuessen minus Poisson zeitgewichtet: -0.0003 +/- 0.0030 (nicht von Zufall zu unterscheiden)
- Mit Schuessen minus Poisson A: -0.0006 +/- 0.0101 (nicht von Zufall zu unterscheiden)
- Mit Schuessen minus Basislinie: -0.0878 +/- 0.0302 (Bereich enthaelt die 0 nicht)
- Mit Schuessen minus Pinnacle: +0.0140 +/- 0.0127 (Bereich enthaelt die 0 nicht)

Die Chance auf einen Heimsieg unterscheidet sich zwischen dem Modell mit Schuessen und dem zeitgewichteten Modell im Mittel um 1.3 Prozentpunkte, hoechstens um 4.3.

Erzeugt mit `python3 lade_daten.py` und `python3 schuesse.py`.
