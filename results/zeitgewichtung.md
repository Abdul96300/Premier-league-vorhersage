# Zeitgewichtung: Sollen neuere Spiele staerker zaehlen?

Gewicht eines Trainingsspiels: `0.5 ** (tage_vor_dem_vorhersagedatum / H)`. Ein Spiel, das H Tage zurueckliegt, zaehlt halb so viel. Benutzt werden alle Spiele ab 2021/22 strikt vor dem Vorhersagedatum (Walk-Forward).

Aufsteiger: Shrinkage mit k = 10 wie in `backtest_saisons.py`, aber n ist die Summe der Gewichte des Teams statt der Anzahl Spiele.

## 1. Auswahl von H (nur 2023/24, Log-Loss)

- H =  60 Tage: 0.9522
- H = 120 Tage: 0.9393
- H = 180 Tage: 0.9346
- H = 270 Tage: 0.9310
- H = 365 Tage: 0.9291
- H = 540 Tage: 0.9275  <- gewaehlt

## 2. Test mit H = 540 Tage

- 2024/25: 380 Spiele bewertet, 0 ohne Pinnacle-Quoten ausgelassen
- 2025/26: 210 Spiele bewertet, 170 ohne Pinnacle-Quoten ausgelassen

| Saison | Modell | Spiele | Accuracy | Log-Loss | Brier-Score | P(echt) < 1 % |
|---|---|---:|---:|---:|---:|---:|
| 2024/25 | Basislinie (Haeufigkeiten) | 380 | 40.8 % | 1.082 | 0.656 | 0 |
| 2024/25 | Poisson A (Aktuell + Vorsaison) | 380 | 53.2 % | 0.975 | 0.583 | 0 |
| 2024/25 | Poisson B (Alle bisherigen) | 380 | 51.3 % | 1.002 | 0.600 | 0 |
| 2024/25 | Poisson zeitgewichtet (H = 540) | 380 | 52.6 % | 0.987 | 0.590 | 0 |
| 2024/25 | Buchmacher (Pinnacle) | 380 | 53.9 % | 0.970 | 0.579 | 0 |
| 2025/26 | Basislinie (Haeufigkeiten) | 210 | 45.2 % | 1.072 | 0.648 | 0 |
| 2025/26 | Poisson A (Aktuell + Vorsaison) | 210 | 50.0 % | 1.022 | 0.613 | 0 |
| 2025/26 | Poisson B (Alle bisherigen) | 210 | 47.6 % | 1.001 | 0.598 | 0 |
| 2025/26 | Poisson zeitgewichtet (H = 540) | 210 | 48.6 % | 1.000 | 0.598 | 0 |
| 2025/26 | Buchmacher (Pinnacle) | 210 | 52.4 % | 0.989 | 0.592 | 0 |
| Gesamt | Basislinie (Haeufigkeiten) | 590 | 42.4 % | 1.079 | 0.653 | 0 |
| Gesamt | Poisson A (Aktuell + Vorsaison) | 590 | 52.0 % | 0.992 | 0.594 | 0 |
| Gesamt | Poisson B (Alle bisherigen) | 590 | 50.0 % | 1.002 | 0.600 | 0 |
| Gesamt | Poisson zeitgewichtet (H = 540) | 590 | 51.2 % | 0.991 | 0.593 | 0 |
| Gesamt | Buchmacher (Pinnacle) | 590 | 53.4 % | 0.977 | 0.583 | 0 |

Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser. P(echt) < 1 %: Anzahl Spiele, bei denen das Modell dem echten Ausgang weniger als 1 % gab.

**Log-Loss-Differenz pro Spiel** auf den Testsaisons, Mittelwert +/- 1,96 Standardfehler. Negativ = Zeitgewichtung besser. Grobe Faustregel, kein formaler Test.

- Zeitgewichtet minus Poisson A: -0.0003 +/- 0.0092 (nicht von Zufall zu unterscheiden)
- Zeitgewichtet minus Poisson B: -0.0107 +/- 0.0061 (Bereich enthaelt die 0 nicht)
- Zeitgewichtet minus Pinnacle: +0.0143 +/- 0.0136 (Bereich enthaelt die 0 nicht)

## 3. Alle H fuer alle Saisons (Log-Loss)

**Nur zur Information, nicht zur Auswahl benutzt.**

| H | 2023/24 (Validierung) | 2024/25 | 2025/26 |
|---:|---:|---:|---:|
| 60 | 0.9522 | 0.9891 | 1.0397 |
| 120 | 0.9393 | 0.9765 | 1.0202 |
| 180 | 0.9346 | 0.9754 | 1.0128 |
| 270 | 0.9310 | 0.9781 | 1.0059 |
| 365 | 0.9291 | 0.9817 | 1.0022 |
| 540 | 0.9275 | 0.9866 | 0.9997 |

Erzeugt mit `python3 lade_daten.py` und `python3 zeitgewichtung.py`.
