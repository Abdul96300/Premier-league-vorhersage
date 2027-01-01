# Testplan für die Saison 2026/27

Festgelegt am 01.01.2027, bevor eines der Modelle auf dieser Saison bewertet
wurde. Die Regeln stehen vorher fest, damit ich sie nicht nachträglich so
auslegen kann, dass das Ergebnis besser aussieht.

## Warum dieser Test?

Die Saisons 2023/24 bis 2025/26 habe ich beim Entwickeln immer wieder benutzt.
Ergebnisse darauf können deshalb etwas zu gut ausfallen. 2026/27 ist die erste
Saison, die keine Entscheidung am Modell beeinflusst hat.

## Wann?

Einmal, nach dem letzten Spiel der Saison (Mai 2027), mit allen 380 Spielen.
Bis dahin berechne ich für 2026/27 keine Kennzahlen, auch nicht für einzelne
Modelle oder Spieltage. Die App darf die Saison weiter vorhersagen.

## Welche Modelle treten an?

| Modell | Einstellungen |
|---|---|
| Basislinie | Ergebnis-Häufigkeiten aller Spiele ab 2021/22 vor dem Datum |
| Poisson A | laufende Saison und Vorsaison, das Verfahren der App |
| Poisson zeitgewichtet | alle Spiele ab 2021/22, Halbwertszeit 540 Tage |
| Logistische Regression | Gruppe „Poisson + Form“, alpha = 1, trainiert auf 2022/23 bis 2025/26 |
| Buchmacher | Durchschnittsquoten des Markts (`AvgH`, `AvgD`, `AvgA`), ohne Marge |

Alle Poisson-Varianten mischen Aufsteiger wie bisher mit K = 10. Jede Vorhersage
benutzt nur Spiele strikt vor dem Datum (Walk-Forward).

**Warum nicht Pinnacle?** Für 2026/27 enthalten die Daten bisher keine
Pinnacle-Quoten. Die Durchschnittsquoten sind für alle bisherigen Spiele da. Der
Abstand zum Buchmacher ist deshalb nicht direkt mit den früheren Backtests
vergleichbar.

## Was wird gemessen?

Entscheidend ist der **Log-Loss**. Accuracy und Brier-Score stehen zur
Information dabei. Für jeden Vergleich berechne ich die Differenz pro Spiel mit
Mittelwert ± 1,96 Standardfehler. Nur wenn dieser Bereich die 0 nicht enthält,
nenne ich einen Unterschied messbar. Das ist eine grobe Faustregel, kein
formaler Test.

1. **Hauptfrage:** Ist Poisson A, also die App, besser als die Basislinie?
2. Wie groß ist der Abstand von Poisson A zum Buchmacher?
3. Ist die Zeitgewichtung besser als Poisson A?
4. Ist die logistische Regression besser als das zeitgewichtete Poisson-Modell?

Bei Frage 3 und 4 erwarte ich keinen messbaren Unterschied, weil die Modelle in
den bisherigen Backtests fast gleichauf lagen.

## Regeln

- Merkmale, Einstellungen und Kandidaten bleiben bis zum Test unverändert.
- Fehler im Code darf ich beheben. Ändern sich dadurch Ergebnisse in `results/`,
  schreibe ich das zum Testergebnis dazu.
- Das Testskript probiere ich vorher nur auf 2025/26 aus.
- Spiele ohne Durchschnittsquoten fallen für alle Modelle weg. Ihre Anzahl wird
  genannt.
- Das Ergebnis kommt ins README, egal wie es ausfällt.
- Ideen, die danach entstehen, brauchen eine neue Testsaison.
