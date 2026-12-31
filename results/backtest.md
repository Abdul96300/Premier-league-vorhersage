# Backtest Saison 2023/24

Training (Hinrunde):  188 Spiele, 11.08.2023 bis 28.12.2023  
Test (Rueckrunde):    192 Spiele, 30.12.2023 bis 19.05.2024  
Echte Ausgaenge im Test: Heimsieg 88, Remis 46, Auswaertssieg 58  

| Modell | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie (Haeufigkeiten Hinrunde) | 45.8 % | 1.070 | 0.646 |
| Poisson-Modell (model.py) | 56.2 % | 0.917 | 0.540 |
| Poisson-Modell (Walk-Forward) | 56.8 % | 0.914 | 0.537 |
| Buchmacher (Pinnacle) | 61.5 % | 0.879 | 0.512 |

Die beiden Poisson-Zeilen unterscheiden sich nur darin, woraus die Staerken berechnet werden: einmal aus der Hinrunde (model.py) oder vor jedem Spieltag neu aus allen bis dahin gespielten Spielen (Walk-Forward).

- **Accuracy:** Anteil der Spiele, bei denen der wahrscheinlichste Ausgang eingetreten ist. Hoeher ist besser.
- **Log-Loss:** Durchschnitt von -ln(Wahrscheinlichkeit des echten Ausgangs). Bestraft sichere Fehlprognosen stark. Niedriger ist besser.
- **Brier-Score:** Quadrierter Abstand zwischen Vorhersage und Ergebnis ueber Heimsieg/Remis/Auswaertssieg (0 bis 2). Niedriger ist besser.

## Zusatzauswertung

- Remis-Tipps Basislinie (Haeufigkeiten Hinrunde): 0 von 192
- Remis-Tipps Poisson-Modell (model.py): 0 von 192
- Remis-Tipps Poisson-Modell (Walk-Forward): 0 von 192
- Remis-Tipps Buchmacher (Pinnacle): 0 von 192
- Walk-Forward: Staerken neu berechnet an 64 verschiedenen Tagen
- Walk-Forward: Tipp (wahrscheinlichster Ausgang) anders als beim statischen Modell bei 11 von 192 Spielen
- Log-Loss-Differenz Walk-Forward minus statisch: -0.0033 +/- 0.0201

Log-Loss-Differenz: Mittelwert pro Spiel +/- 1,96 Standardfehler. Negativ = Walk-Forward besser. Enthaelt der Bereich die 0, ist der Unterschied nicht von Zufall zu unterscheiden. Grobe Faustregel, kein formaler Test.

Erzeugt mit `python3 evaluate.py`.
