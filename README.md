# Premier-League-Spielvorhersage

Eine Python-Webapp, die Ergebnisse von Premier-League-Spielen mit einem
**Poisson-Modell** vorhersagt. Man wählt Heim- und Auswärtsteam, und die App
berechnet die Wahrscheinlichkeiten für Sieg, Unentschieden und Niederlage
sowie die wahrscheinlichsten Endergebnisse.

Es ist mein erstes eigenständiges Python-Projekt. Mir ging es vor allem
darum, jeden Teil selbst zu verstehen, statt eine fertige Bibliothek
aufzurufen.

| Startseite | Ergebnisseite |
|---|---|
| ![Startseite mit der Auswahl von Heim- und Auswärtsteam](bilder/startseite.png) | ![Ergebnisseite mit der Vorhersage für Arsenal gegen Aston Villa](bilder/ergebnis.png) |

Die Bilder zeigen die App ohne das [optionale Fragefeld](#fragen-in-eigenen-worten-optional),
Datenstand 30.12.2026.

## Funktionsweise

Aus den Toren der Vorsaison und der bisherigen Spiele der laufenden Saison
schätzt das Modell für jedes Team eine **Angriffsstärke** und eine
**Abwehrstärke**, jeweils relativ zum Liga-Durchschnitt. Daraus ergeben sich
die erwarteten Tore eines Spiels. Die Poisson-Verteilung rechnet diese
erwarteten Tore dann in eine Wahrscheinlichkeit für jedes mögliche Ergebnis um.

Aufsteiger haben am Saisonanfang kaum Spiele in den Daten. Ihre Stärke wird
deshalb mit dem Durchschnitt der Absteiger gemischt, genau wie im
[Backtest über mehrere Saisons](#backtest-über-mehrere-saisons).

Für die App benutze ich **bewusst kein scikit-learn** oder ML-Framework. Tore
sind Zähldaten, und die Poisson-Verteilung ist genau dafür gemacht. Außerdem
kann ich so jede Zahl bis zur Formel zurückverfolgen und erklären. Ob eine
logistische Regression besser wäre, habe ich
[getestet](#hilft-machine-learning-scikit-learn).

### Modellannahmen

- **Nur Tore:** Schüsse aufs Tor fließen nicht in die Stärken ein. Ob sie helfen,
  habe ich [getestet](#helfen-schüsse-aufs-tor).
- **Keine Korrektur für die Gegnerstärke:** Ein Tor gegen den Tabellenletzten
  zählt genauso viel wie eines gegen den Meister. Ob eine Korrektur hilft, habe
  ich [getestet](#zählt-ein-tor-gegen-starke-gegner-mehr).
- **Eine gemeinsame Stärke für Heim und Auswärts:** Der Heimvorteil steckt nur
  im Liga-Durchschnitt und ist damit für alle Teams gleich groß.
- **Tore beider Teams sind unabhängig:** Wie viele Tore ein Team schießt,
  beeinflusst im Modell nicht, wie viele das andere schießt.

## Saisonsimulation

Die Seite `/saison` zeigt für jedes Team die Chance auf Titel, Top 4 und
Abstieg. Dafür spielt `simulation.py` alle restlichen Spiele der Saison 10.000
Mal mit dem Modell der App durch, ausgehend von der aktuellen Tabelle. Die
Stärken bleiben dabei bis zum Saisonende gleich, Verletzungen und Transfers
fehlen also. Die Chancen wirken deshalb eher zu sicher.

Die Tabelle steht auch in
[results/simulation.md](results/simulation.md). Nach neuen Spieldaten erzeugt
`python3 simulation.py` sie neu.

## Tech-Stack

- **Python 3**
- **Flask** für Server und Routing
- **pandas** und **numpy** für die Daten
- **requests** und **python-dotenv** für die optionale Anfrage an KI:connect.nrw
- **scikit-learn** nur für Modellvergleiche, die App braucht es nicht
- **Jinja-Templates** mit handgeschriebenem CSS, ohne Tailwind oder Bootstrap
- **pytest** für die Tests

## Projektaufbau

| Datei | Aufgabe |
|---|---|
| `app.py` | Flask-Server mit allen Seiten |
| `app_modell.py` | baut das Modell für die laufende Saison |
| `simulation.py` | spielt den Rest der Saison 10.000 Mal durch |
| `abzeichen.py` | Abzeichen oder Wappen neben den Teamnamen |
| `model.py` | Stärken, Aufsteiger-Mischung und Poisson-Vorhersage |
| `daten.py` | liest die CSV-Dateien ein und bereitet sie auf |
| `kennzahlen.py` | Accuracy, Log-Loss und Brier-Score |
| `lade_daten.py` | lädt die Daten herunter |
| `evaluate.py`, `backtest_saisons.py`, `zeitgewichtung.py` | die drei Backtests |
| `grafiken.py` | zeichnet die Bilder zu den Backtest-Ergebnissen |
| `ml_modell.py` | vergleicht eine logistische Regression mit dem Poisson-Modell |
| `gegnerstaerke.py` | testet ein Poisson-Modell, das die Gegnerstärke berücksichtigt |
| `schuesse.py` | testet Stärken aus Toren und Schüssen aufs Tor |
| `abschlusstest.py` | einmaliger Test auf der Saison 2026/27 nach `TESTPLAN.md` |
| `llm.py` | erkennt aus einer Frage die beiden Teams (optional) |
| `pruefe_fragen.py` | misst, wie oft die Teams richtig erkannt werden |
| `tests/` | automatische Tests |
| `.github/workflows/tests.yml` | startet die Tests bei jedem Push auf GitHub |
| `bilder/` | Screenshots und Grafiken für dieses README |

Das Modell weiß nichts von Flask und lässt sich allein testen. App und Backtests
rechnen mit denselben Funktionen aus `model.py` und `daten.py`. Die App benutzt
also genau das Verfahren, das im Backtest geprüft wurde.

## Daten

Alle Daten kommen als CSV von
[football-data.co.uk](https://www.football-data.co.uk/). Sie sind öffentlich,
ein API-Key ist nicht nötig.

- **App:** Vorsaison 2025/26 und laufende Saison 2026/27. Den Datenstand zeigt
  die App unten auf der Seite an.
- **Erster Backtest (`evaluate.py`):** weiterhin die Saison 2023/24.
- **Backtest über mehrere Saisons, Zeitgewichtung, logistische Regression,
  Gegnerstärke und Schüsse aufs Tor:** 2021/22 bis 2025/26.

## Lokal starten

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Dann im Browser öffnen: http://localhost:5000

Neue Ergebnisse der laufenden Saison laden:

```bash
python3 lade_daten.py --aktuell
```

Das lädt nur die Saison 2026/27 neu. Ohne `--aktuell` werden zusätzlich fehlende
alte Saisons geladen. Schon vorhandene bleiben unberührt, damit sich die
Backtest-Ergebnisse nicht ändern. Nur `python3 lade_daten.py --alle` lädt
wirklich alles neu. Danach die App neu starten, weil sie die Daten nur beim
Start einliest. Am Saisonanfang startet sie erst, wenn alle 20 Teams mindestens
ein Spiel in den Daten haben.

Der Debug-Modus ist normalerweise aus. Für die Entwicklung:
`FLASK_DEBUG=1 python3 app.py`

## Abzeichen und Wappen

Neben jedem Team steht ein selbst gestaltetes Abzeichen mit Kürzel und
Vereinsfarben. Die echten Wappen sind geschützte Marken der Vereine und deshalb
nicht im Repo. Wer eigene Dateien hat, kann den Ordner `static/wappen/`
anlegen und sie dort ablegen, benannt nach dem Kürzel und genau so geschrieben
(zum Beispiel `ARS.png` oder `ARS.svg`). Git ignoriert den Ordner. Fehlt eine
Datei, erscheint das Abzeichen.

## Fragen in eigenen Worten (optional)

Statt zwei Teams auszuwählen, kann man auch eine Frage stellen, zum Beispiel
„Wer gewinnt Arsenal gegen Chelsea?“. Ein Sprachmodell (LLM) erkennt daraus nur
das Heim- und das Auswärtsteam. Die Vorhersage rechnet weiterhin allein das
Poisson-Modell, vom LLM kommen keine Zahlen und keine Texte. Auf der
Ergebnisseite steht, wie die Frage verstanden wurde.

Dafür braucht man einen API-Key von [KI:connect.nrw](https://chat.kiconnect.nrw).
Ohne Key fehlt nur das Fragefeld, alles andere funktioniert genauso.

```bash
cp -n .env.example .env
```

Danach in `.env` den Key bei `LLM_API_KEY=` eintragen und die App neu starten.
`.env` steht in `.gitignore` und darf nie ins Repo.

**Datenschutz:** Die eingegebene Frage wird an KI:connect.nrw geschickt. Bitte
keine persönlichen Daten eingeben. Die App selbst speichert die Fragen nicht.

Wie oft die richtigen Teams erkannt werden, misst `python3 pruefe_fragen.py` mit
20 festen Fragen. Gemessen wird das LLM zusammen mit der Prüfung seiner Antwort
gegen die Teamliste, so wie es auch in der App läuft. Beim Lauf am 31.12.2026 mit
`openai-gpt-oss-120b` waren alle 20 richtig (Ergebnis in `results/llm_fragen.md`).
Das ist eine kleine Stichprobe, einzelne Fragen können trotzdem falsch verstanden
werden.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

Die Tests rechnen kleine, von Hand nachrechenbare Beispiele durch und
kontrollieren unter anderem, dass kein Backtest Spiele aus der Zukunft benutzt.
Sie laden nichts herunter, fragen kein LLM und ändern nichts in `data/` oder
`results/`.

Bei jedem Push führt GitHub Actions dieselben Tests automatisch aus.

## Bekannte Eigenschaft

Die Wahrscheinlichkeiten summieren sich auf etwa 99 bis 100 Prozent, nicht
auf exakt 100. Sehr hohe Ergebnisse mit mehr als 10 Toren pro Team werden
abgeschnitten. Bei `max_tore=10` ist die Abweichung vernachlässigbar.


## Die Ergebnisse in vier Bildern

Alle Bilder zeigen den [Backtest über mehrere Saisons](#backtest-über-mehrere-saisons)
mit 970 Spielen aus 2023/24 bis 2025/26. Die laufende Saison ist bewusst nicht
dabei, sie wird erst [am Ende einmal ausgewertet](#abschlusstest-auf-202627-steht-noch-aus).
„Mein Modell“ ist das Poisson-Modell der App, im Backtest „Fenster A“ genannt. Die
Basislinie sagt für jedes Spiel nur voraus, wie oft Heimsieg, Remis und
Auswärtssieg bisher vorkamen.

![Log-Loss pro Saison: Mein Modell liegt in allen drei Saisons zwischen Buchmacher und Basislinie](bilder/grafik_vergleich.svg)

Der Log-Loss misst, wie weit die Prozentzahlen danebenliegen. Kleiner ist besser.
2024/25 war der Abstand zum Buchmacher sehr klein, über alle drei Saisons liegt er
messbar vorne. 2025/26 zählen nur 210 Spiele, weil für die anderen die
Pinnacle-Quoten fehlen.

![Kalibrierung: Die vorhergesagten Wahrscheinlichkeiten liegen nah an den echten Häufigkeiten](bilder/grafik_kalibrierung.svg)

Gibt das Modell einem Ausgang zum Beispiel 30 bis 40 %, tritt er in etwa 35 % der
Fälle ein. Zwischen 60 und 80 % ist es etwas zu optimistisch, allerdings mit
großer Unsicherheit. Heimsieg, Remis und Auswärtssieg sind hier zusammengefasst, und
die Striche sind nur eine grobe Faustregel.

![Trefferquote im Verlauf: am Ende Buchmacher 55,6 %, mein Modell 53,2 %, Basislinie 43,8 %](bilder/grafik_verlauf.svg)

Am Anfang springt die Linie, weil erst wenige Spiele zählen. Pro Saison einzeln
waren es 55,0 %, 53,2 % und 50,0 %, die Trefferquote ist also gesunken.

![Erkannte Ausgänge: 322 von 425 Heimsiegen, 0 von 230 Remis, 194 von 315 Auswärtssiegen](bilder/grafik_ausgaenge.svg)

Ein Remis kam in 24 % der Spiele vor, war aber nie der wahrscheinlichste Ausgang.
Das liegt nicht nur an meinem Modell, beim Buchmacher ist es genauso. Die Chance auf
ein Remis steckt trotzdem in den Prozentzahlen.

Reproduzieren: `python3 grafiken.py`.

## Wie gut ist das Modell? (Backtest)

Um das Modell ehrlich zu prüfen, berechne ich die Teamstärken nur aus der
Hinrunde 2023/24 (188 Spiele bis 28.12.2023) und sage damit die 192 Spiele
der Rückrunde vorher. Zum Vergleich dienen eine Basislinie, die für jedes
Spiel nur die Ergebnis-Häufigkeiten der Hinrunde ansetzt, und die Quoten des
Buchmachers Pinnacle (ohne Marge).

| Modell | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 45,8 % | 1,070 | 0,646 |
| Poisson-Modell | 56,2 % | 0,917 | 0,540 |
| Poisson-Modell (Walk-Forward) | 56,8 % | 0,914 | 0,537 |
| Buchmacher (Pinnacle) | 61,5 % | 0,879 | 0,512 |

Zusätzlich gibt es eine Walk-Forward-Variante: Vor jedem Spieltag werden die
Stärken aus allen bis dahin gespielten Spielen neu berechnet, so wie man es in
der Praxis tun würde. Die Kennzahlen ändern sich dadurch kaum, der Unterschied
liegt im Bereich des Zufalls (der wahrscheinlichste Ausgang ändert sich bei 11
von 192 Spielen). Der Abstand zum Buchmacher liegt also kaum an veralteten
Stärken, sondern eher daran, dass das Modell nur Tore kennt.

Das Poisson-Modell schlägt die Basislinie deutlich, liegt aber messbar hinter
dem Buchmacher. Das ist erwartbar: Pinnacle berücksichtigt zum Beispiel
Verletzungen und aktuelle Form, mein Modell nur die Tore.

Einschränkungen: nur eine Saison und 192 Testspiele, alle Spiele zählen gleich
stark, egal wie lange sie zurückliegen, und keins der Modelle sagt je ein
Unentschieden als wahrscheinlichsten Ausgang voraus.

Reproduzieren: `python3 evaluate.py` (Ergebnis in `results/backtest.md`).

## Backtest über mehrere Saisons

Mit `backtest_saisons.py` sage ich drei Saisons vorher: 2023/24, 2024/25
und 2025/26. Vor jedem Spieltag werden die Teamstärken aus allen Spielen strikt
vor diesem Datum neu berechnet (Walk-Forward). Dabei vergleiche ich zwei
Trainingsfenster:

- **Fenster A:** nur laufende und vorige Saison
- **Fenster B:** alle Spiele ab 2021/22

Zum Vergleich dienen eine Basislinie (Ergebnis-Häufigkeiten aller bisherigen
Spiele) und die Quoten des Buchmachers Pinnacle (ohne Marge).

**Daten:** Premier League 2021/22 bis 2025/26 von
[football-data.co.uk](https://www.football-data.co.uk/), geladen mit
`python3 lade_daten.py`. Die Corona-Saisons 2019/20 und 2020/21 fehlen bewusst,
weil ohne Zuschauer kaum Heimvorteil bestand. Für 2025/26 liefert die Quelle
ab dem 17.01.2026 keine Pinnacle-Quoten. Diese 170 Spiele sind für alle
Modelle aus der Bewertung genommen, 2025/26 zählt also nur bis Anfang Januar.

**Aufsteiger:** Ein erster Lauf zeigte einen Fehler: Nach nur einem Spiel ohne
Gegentor bekam ein Aufsteiger die Abwehrstärke 0, und das Modell gab dem
Gegner 0 % Siegchance. Deshalb mische ich die Stärke von Aufsteigern mit dem
Durchschnitt der Absteiger der Vorsaison:
`(n · eigene Stärke + 10 · Ersatzwert) / (n + 10)`, mit n = eigene Spiele im
Training. Den Wert 10 habe ich vor der Auswertung festgelegt und danach nicht
mehr angepasst.

| Modell (970 Spiele) | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 43,8 % | 1,069 | 0,647 |
| Poisson, Fenster A | 53,2 % | 0,972 | 0,578 |
| Poisson, Fenster B | 53,0 % | 0,972 | 0,579 |
| Buchmacher (Pinnacle) | 55,6 % | 0,950 | 0,563 |

Log-Loss pro Saison:

| Saison | Spiele | Basislinie | Fenster A | Fenster B | Pinnacle |
|---|---:|---:|---:|---:|---:|
| 2023/24 | 380 | 1,055 | 0,941 | 0,925 | 0,909 |
| 2024/25 | 380 | 1,082 | 0,975 | 1,002 | 0,970 |
| 2025/26 | 210 | 1,072 | 1,022 | 1,001 | 0,989 |

**Ergebnis:** Beide Fenster schlagen die Basislinie in jeder Saison. Mehr
Geschichte (B) hilft im Mittel weder, noch schadet sie: Der Unterschied im
Log-Loss (A minus B) beträgt −0,0002 ± 0,0112, und der bessere Wert wechselt von
Saison zu Saison. Hinter Pinnacle liegen dagegen beide Fenster messbar zurück: A um
+0,0217 ± 0,0132 und B um +0,0219 ± 0,0118 im Log-Loss (Mittelwert der
Differenzen pro Spiel ± 1,96 Standardfehler, eine grobe Faustregel und kein
formaler Test). In keinem Testspiel gibt ein Modell dem echten Ausgang weniger
als 1 %.

Reproduzieren: `python3 backtest_saisons.py` (Ergebnis in
`results/backtest_saisons.md`). Die Daten liegen schon im Repo.

## Zeitgewichtung: Sollen neuere Spiele stärker zählen?

Mit `zeitgewichtung.py` teste ich, ob es hilft, ältere Spiele schwächer zu
gewichten: `0.5 ** (Tage / H)`. Ein Spiel, das H Tage zurückliegt, zählt also
halb so viel. H habe ich nur auf der Saison 2023/24 ausgewählt (aus sechs vorab
festgelegten Werten von 60 bis 540 Tagen, gewählt: 540) und danach auf 2024/25
und 2025/26 getestet.

| Modell (590 Spiele) | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 42,4 % | 1,079 | 0,653 |
| Poisson, Fenster A | 52,0 % | 0,992 | 0,594 |
| Poisson, Fenster B | 50,0 % | 1,002 | 0,600 |
| Poisson, zeitgewichtet (H = 540) | 51,2 % | 0,991 | 0,593 |
| Buchmacher (Pinnacle) | 53,4 % | 0,977 | 0,583 |

**Ergebnis:** Die Zeitgewichtung ist auf den Testsaisons besser als Fenster B
(−0,0107 ± 0,0061 im Log-Loss), aber nicht messbar besser als das einfachere
Fenster A (−0,0003 ± 0,0092). Hinter Pinnacle bleibt sie zurück (+0,0143 ±
0,0136). Gewählt wurde außerdem der größte getestete Wert für H, also die schwächste
Gewichtung. Dem Modell fehlen vermutlich eher Informationen jenseits der Tore
als eine bessere Gewichtung.

Reproduzieren: `python3 zeitgewichtung.py` (Ergebnis in
`results/zeitgewichtung.md`).

## Hilft Machine Learning? (scikit-learn)

Mit `ml_modell.py` teste ich, ob eine logistische Regression besser vorhersagt
als mein Poisson-Modell. Sie bekommt dessen Wahrscheinlichkeiten und zusätzlich
die Form beider Teams: Tordifferenz und Differenz der Schüsse aufs Tor aus den
letzten 10 Spielen. Merkmalsgruppe und Regularisierung habe ich nur auf der
Saison 2023/24 ausgewählt, aus zehn vorab festgelegten Kombinationen. Die
gewählte Kombination sagt dann 2024/25 und 2025/26 vorher.

| Modell (590 Spiele) | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 42,4 % | 1,079 | 0,653 |
| Poisson, zeitgewichtet (H = 540) | 51,2 % | 0,991 | 0,593 |
| Logistische Regression | 52,0 % | 0,995 | 0,594 |
| Buchmacher (Pinnacle) | 53,4 % | 0,977 | 0,583 |

**Ergebnis:** Die Regression ist nicht besser als das Poisson-Modell. Ihr
Log-Loss ist im Mittel um 0,0034 ± 0,0146 höher, also minimal schlechter und im
Bereich des Zufalls. Hinter Pinnacle liegt sie messbar zurück (0,0177 ± 0,0147
höher). Die Bereiche sind ± 1,96 Standardfehler, eine grobe Faustregel und kein
formaler Test. Auch bei der Auswahl auf 2023/24 lag sie hinter dem
Poisson-Modell (0,9434 gegen 0,9275), das dort allerdings einen kleinen Vorteil
hat, weil ich seine Halbwertszeit auf derselben Saison gewählt habe. Die App
benutzt deshalb weiter das Poisson-Modell.

**Einschränkung:** 2024/25 und 2025/26 kannte ich schon aus den früheren
Backtests. Der echte Test steht noch aus: Die Saison 2026/27 werte ich erst am
Ende einmal aus.

Reproduzieren: `pip install -r requirements.txt -r requirements-dev.txt`, dann
`python3 ml_modell.py` (Ergebnis in `results/ml_modell.md`).

## Zählt ein Tor gegen starke Gegner mehr?

In meinem Modell zählt ein Tor gegen jeden Gegner gleich viel. Mit
`gegnerstaerke.py` teste ich eine Variante, die das korrigiert: Ein
`PoissonRegressor` aus scikit-learn schätzt Angriff und Abwehr aller Teams
gemeinsam. Wer seine Tore gegen starke Abwehrreihen schießt, bekommt dadurch einen
höheren Angriffswert. Trainingsspiele, Zeitgewichtung (H = 540) und
Aufsteiger-Mischung sind dieselben wie beim zeitgewichteten Modell. Die
Regularisierung habe ich nur auf 2023/24 ausgewählt, aus fünf vorab festgelegten
Werten (gewählt: alpha = 0,001), und danach einmal auf 2024/25 und 2025/26
verglichen.

| Modell (590 Spiele) | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 42,4 % | 1,079 | 0,653 |
| Poisson, Fenster A | 52,0 % | 0,992 | 0,594 |
| Poisson, zeitgewichtet (H = 540) | 51,2 % | 0,991 | 0,593 |
| Poisson, gemeinsam geschätzt | 51,4 % | 0,991 | 0,592 |
| Buchmacher (Pinnacle) | 53,4 % | 0,977 | 0,583 |

**Ergebnis:** Die Korrektur macht die Vorhersagen nicht messbar besser. Der
Unterschied im Log-Loss zum zeitgewichteten Modell beträgt −0,0002 ± 0,0022, zu
Fenster A −0,0005 ± 0,0097. Hinter Pinnacle liegt auch diese Variante messbar
zurück (+0,0141 ± 0,0129). Die Bereiche sind ± 1,96 Standardfehler, eine grobe
Faustregel und kein formaler Test.

Gegenüber dem zeitgewichteten Modell ändert sich die Chance auf einen Heimsieg im
Mittel nur um 0,9 Prozentpunkte. Das liegt vermutlich am Spielplan: In einer ganzen
Saison spielt jedes Team zweimal gegen jedes andere, und im Training stecken immer
mehrere ganze Saisons. Über so viele Spiele sind die Gegner für alle fast gleich
stark, und es gibt wenig zu korrigieren.

**Einschränkungen:** 2024/25 und 2025/26 kannte ich schon aus den früheren
Backtests. Auch bei der Auswahl auf 2023/24 war die Variante nicht besser (0,9284
gegen 0,9275). Gewählt wurde außerdem der kleinste getestete Wert, also die schwächste
Regularisierung. Die Werte habe ich danach nicht mehr erweitert. Die App bleibt
beim bisherigen Modell, und im Abschlusstest auf 2026/27 tritt diese Variante nicht
an, weil sie erst nach dem Testplan entstanden ist. Ein sauberer Test bräuchte die
Saison 2027/28.

Reproduzieren: `pip install -r requirements.txt -r requirements-dev.txt`, dann
`python3 gegnerstaerke.py` (Ergebnis in `results/gegnerstaerke.md`).

## Helfen Schüsse aufs Tor?

Mein Modell kennt nur Tore, und die sind selten und stark vom Zufall geprägt.
Schüsse aufs Tor gibt es rund dreimal so oft. Mit `schuesse.py` teste ich deshalb
eine Variante, die jede Stärke zweimal berechnet, einmal aus Toren und einmal mit
derselben Formel aus Schüssen aufs Tor, und beide mischt:
`(1 − Anteil) · Stärke aus Toren + Anteil · Stärke aus Schüssen`.
Trainingsspiele, Zeitgewichtung (H = 540) und Aufsteiger-Mischung sind dieselben wie
beim zeitgewichteten Modell. Den Anteil habe ich nur auf 2023/24 ausgewählt, aus
vier vorab festgelegten Werten von 25 bis 100 % (gewählt: 25 %), und danach einmal
auf 2024/25 und 2025/26 verglichen.

| Modell (590 Spiele) | Accuracy | Log-Loss | Brier-Score |
|---|---:|---:|---:|
| Basislinie | 42,4 % | 1,079 | 0,653 |
| Poisson, Fenster A | 52,0 % | 0,992 | 0,594 |
| Poisson, zeitgewichtet (H = 540) | 51,2 % | 0,991 | 0,593 |
| Poisson, mit Schüssen aufs Tor | 51,9 % | 0,991 | 0,592 |
| Buchmacher (Pinnacle) | 53,4 % | 0,977 | 0,583 |

**Ergebnis:** Die Schüsse machen die Vorhersagen nicht messbar besser. Der
Unterschied im Log-Loss zum zeitgewichteten Modell beträgt −0,0003 ± 0,0030, zu
Fenster A −0,0006 ± 0,0101. Die Basislinie schlägt auch diese Variante deutlich
(−0,0878 ± 0,0302), hinter Pinnacle liegt sie messbar zurück (+0,0140 ± 0,0127). Die
Bereiche sind ± 1,96 Standardfehler, eine grobe Faustregel und kein formaler Test.

Gegenüber dem zeitgewichteten Modell ändert sich die Chance auf einen Heimsieg im
Mittel nur um 1,3 Prozentpunkte. Ein Grund ist der kleine Anteil: Drei Viertel jeder
Stärke kommen weiterhin aus Toren. Mehr Schüsse halfen bei der Auswahl aber auch
nicht, mit 100 % war der Log-Loss am höchsten (0,9349). Vermutlich gleicht sich das
Glück bei den Toren über mehrere Trainingssaisons schon weitgehend aus. Außerdem
zählt ein harmloser Schuss aufs Tor hier genauso viel wie eine Großchance.

**Einschränkungen:** 2024/25 und 2025/26 kannte ich schon aus den früheren
Backtests. Nach Zeitgewichtung, logistischer Regression und Gegnerstärke ist das
schon das vierte Experiment auf diesen Saisons, und mit jedem weiteren steigt das
Risiko, dass eines nur durch Zufall gut aussieht. Auch bei der Auswahl auf 2023/24
war der Vorsprung winzig (0,9264 gegen 0,9275), und gewählt wurde der kleinste
getestete Anteil. Die Werte habe ich danach nicht mehr erweitert. Die App bleibt
beim bisherigen Modell, und im Abschlusstest auf 2026/27 tritt diese Variante nicht
an, weil sie erst nach dem Testplan entstanden ist. Ein sauberer Test bräuchte die
Saison 2027/28.

Reproduzieren: `pip install -r requirements.txt -r requirements-dev.txt`, dann
`python3 schuesse.py` (Ergebnis in `results/schuesse.md`).

## Abschlusstest auf 2026/27 (steht noch aus)

Die bisherigen Testsaisons habe ich beim Entwickeln mehrfach benutzt. Deshalb
gibt es einen letzten Test auf 2026/27. Modelle, Kennzahlen und Regeln stehen
seit dem 01.01.2027 in [TESTPLAN.md](TESTPLAN.md) fest.

`python3 abschlusstest.py` ist nur ein Probelauf auf 2025/26. Der echte Test
(`--endgueltig`) startet erst, wenn alle 380 Spiele gespielt sind, und läuft nur
einmal. Das Ergebnis kommt hierher, egal wie es ausfällt.
