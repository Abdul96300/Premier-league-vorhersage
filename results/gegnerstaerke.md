# Gegnerstaerke: Angriff und Abwehr gemeinsam schaetzen

Frage: Sagt das Poisson-Modell besser vorher, wenn ein Tor gegen eine starke Abwehr mehr zaehlt als eines gegen eine schwache?

**Wichtig:** 2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist deshalb kein unberuehrter Test. 2026/27 wurde weder geladen noch ausgewertet. Das Modell tritt auch nicht im Abschlusstest an, ein sauberer Test braeuchte die Saison 2027/28.

Modell: `ln(erwartete Tore) = Grundwert + Heimvorteil + Angriff(Team) + Abwehr(Gegner)`, geschaetzt mit `PoissonRegressor`. Der Heimvorteil zaehlt nur fuer das Heimteam. Trainingsspiele, Gewichte (H = 540 Tage) und Aufsteiger-Mischung (K = 10) sind dieselben wie beim zeitgewichteten Poisson-Modell.

Gegenueber dem zeitgewichteten Modell aendern sich zwei Dinge: Die Gegnerstaerke zaehlt mit, und alpha zieht alle Teams etwas zum Durchschnitt. Ein Unterschied laesst sich deshalb nicht allein der Gegnerstaerke zuschreiben.

## 1. Auswahl von alpha (nur 2023/24, Log-Loss)

- alpha = 0.001: 0.9284  <- gewaehlt
- alpha = 0.003: 0.9299
- alpha = 0.01 : 0.9349
- alpha = 0.03 : 0.9488
- alpha = 0.1  : 0.9827

Zum Vergleich, Poisson zeitgewichtet (H = 540) auf denselben Spielen: 0.9275. Beide Werte sind etwas geschoent, weil H und alpha auf dieser Saison gewaehlt wurden.

Gewaehlt wurde der kleinste Kandidat. Ob ein noch kleinerer besser waere, ist offen. Die Kandidaten wurden nach dem Lauf bewusst nicht erweitert.

## 2. Vergleich mit alpha = 0.001

- 2024/25: 380 Spiele bewertet, 0 ohne Pinnacle-Quoten ausgelassen
- 2025/26: 210 Spiele bewertet, 170 ohne Pinnacle-Quoten ausgelassen

| Saison | Modell | Spiele | Accuracy | Log-Loss | Brier-Score | P(echt) < 1 % |
|---|---|---:|---:|---:|---:|---:|
| 2024/25 | Basislinie (Haeufigkeiten) | 380 | 40.8 % | 1.082 | 0.656 | 0 |
| 2024/25 | Poisson A (Aktuell + Vorsaison) | 380 | 53.2 % | 0.975 | 0.583 | 0 |
| 2024/25 | Poisson zeitgewichtet (H = 540) | 380 | 52.6 % | 0.987 | 0.590 | 0 |
| 2024/25 | Poisson gemeinsam geschaetzt | 380 | 52.4 % | 0.986 | 0.589 | 0 |
| 2024/25 | Buchmacher (Pinnacle) | 380 | 53.9 % | 0.970 | 0.579 | 0 |
| 2025/26 | Basislinie (Haeufigkeiten) | 210 | 45.2 % | 1.072 | 0.648 | 0 |
| 2025/26 | Poisson A (Aktuell + Vorsaison) | 210 | 50.0 % | 1.022 | 0.613 | 0 |
| 2025/26 | Poisson zeitgewichtet (H = 540) | 210 | 48.6 % | 1.000 | 0.598 | 0 |
| 2025/26 | Poisson gemeinsam geschaetzt | 210 | 49.5 % | 1.000 | 0.598 | 0 |
| 2025/26 | Buchmacher (Pinnacle) | 210 | 52.4 % | 0.989 | 0.592 | 0 |
| Gesamt | Basislinie (Haeufigkeiten) | 590 | 42.4 % | 1.079 | 0.653 | 0 |
| Gesamt | Poisson A (Aktuell + Vorsaison) | 590 | 52.0 % | 0.992 | 0.594 | 0 |
| Gesamt | Poisson zeitgewichtet (H = 540) | 590 | 51.2 % | 0.991 | 0.593 | 0 |
| Gesamt | Poisson gemeinsam geschaetzt | 590 | 51.4 % | 0.991 | 0.592 | 0 |
| Gesamt | Buchmacher (Pinnacle) | 590 | 53.4 % | 0.977 | 0.583 | 0 |

Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser. P(echt) < 1 %: Anzahl Spiele, bei denen das Modell dem echten Ausgang weniger als 1 % gab.

**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 Standardfehler. Negativ = gemeinsame Schaetzung besser. Grobe Faustregel, kein formaler Test.

- Gemeinsam minus Poisson zeitgewichtet: -0.0002 +/- 0.0022 (nicht von Zufall zu unterscheiden)
- Gemeinsam minus Poisson A: -0.0005 +/- 0.0097 (nicht von Zufall zu unterscheiden)
- Gemeinsam minus Pinnacle: +0.0141 +/- 0.0129 (Bereich enthaelt die 0 nicht)

Die Chance auf einen Heimsieg unterscheidet sich zwischen gemeinsamer Schaetzung und zeitgewichtetem Modell im Mittel um 0.9 Prozentpunkte, hoechstens um 4.9.

Erzeugt mit `python3 lade_daten.py` und `python3 gegnerstaerke.py`.
