# grafiken.py
# Zeichnet vier Grafiken dazu, wie gut das Modell in den Backtests war, und
# speichert sie in bilder/.
#
# Benutzt werden nur die Testsaisons aus backtest_saisons.py (2023/24 bis
# 2025/26). Die laufende Saison fehlt bewusst: TESTPLAN.md verbietet bis zum
# Saisonende jede Kennzahl auf 2026/27.
#
# Warum SVG und keine Plot-Bibliothek? SVG ist Text, den Python direkt schreiben
# kann. Die Bilder bleiben in jeder Groesse scharf, und das Projekt braucht kein
# weiteres Paket.
#
# Start: python3 grafiken.py

from html import escape
from pathlib import Path

import numpy as np

from backtest_saisons import (
    BACKTEST_SAISONS,
    BASISLINIE,
    PINNACLE,
    POISSON_A,
    TESTSAISONS,
    nur_spiele_mit_quoten,
    walk_forward_saison,
)
from daten import lade_saisons, saison_name
from kennzahlen import log_loss

BILDER_ORDNER = Path(__file__).resolve().parent / "bilder"

# Dieselben Farben wie in static/css/style.css. Jedes Modell behaelt in allen
# Grafiken seine Farbe. Gruen und Blau bleiben auch bei Farbenblindheit
# unterscheidbar, die Basislinie ist grau, weil sie nur der Vergleichswert ist.
GRUEN = "#2f7d4f"
BLAU = "#3b5bb5"
GRAU = "#6b7177"
ANTHRAZIT = "#1f2328"
OFFWHITE = "#f7f6f3"
LINIE = "#dcdcd6"

# Reihenfolge wie in den Legenden.
MODELLE = [
    (POISSON_A, "Mein Modell", GRUEN),
    (PINNACLE, "Buchmacher", BLAU),
    (BASISLINIE, "Basislinie", GRAU),
]

BREITE = 640

# Grenzen der Gruppen fuer die Kalibrierung. Ueber 80 % gibt es nur wenige
# Vorhersagen, deshalb ist die letzte Gruppe breiter.
GRUPPEN = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1]

# Die Trefferquote im Verlauf beginnt erst nach so vielen Spielen. Vorher springt
# sie nach jedem Spiel um viele Prozentpunkte und sagt noch nichts aus.
ERSTES_SPIEL_IM_VERLAUF = 20


# ---------------------------------------------------------------------------
# 1. Zahlen berechnen
# ---------------------------------------------------------------------------

def lade_backtest():
    """
    Gibt pro Testsaison (Saison, echte Ausgaenge, Vorhersagen) zurueck. Es sind
    dieselben Spiele wie in results/backtest_saisons.md, also nur die mit
    Pinnacle-Quoten.
    """
    alle_spiele, _ = lade_saisons(BACKTEST_SAISONS)
    saisons = []
    for saison in TESTSAISONS:
        testspiele, vorhersagen, _ = walk_forward_saison(alle_spiele, saison)
        wahr, gefiltert, _ = nur_spiele_mit_quoten(testspiele, vorhersagen)
        saisons.append((saison, wahr, gefiltert))
    return saisons


def trefferquote_im_verlauf(p, wahr):
    """Trefferquote nach dem 1., 2., 3., ... Spiel, jeweils ueber alle bisherigen."""
    richtig = np.argmax(p, axis=1) == np.argmax(wahr, axis=1)
    return np.cumsum(richtig) / np.arange(1, len(richtig) + 1)


def kalibrierung(p, wahr, grenzen=GRUPPEN):
    """
    Prueft, ob die Prozentzahlen stimmen: Von allen Ausgaengen, denen das Modell
    zum Beispiel 60 bis 70 % gab, sollten auch etwa 60 bis 70 % eintreten.

    Jedes Spiel liefert drei Vorhersagen (Heimsieg, Remis, Auswaertssieg), alle
    drei zaehlen mit.

    Gibt pro Gruppe zurueck: mittlere Vorhersage, Anteil eingetreten, Unsicherheit
    (1,96 Standardfehler) und Anzahl Vorhersagen. Leere Gruppen fehlen.
    """
    p, eingetreten = p.ravel(), wahr.ravel()
    # Nur die inneren Grenzen: So landet auch eine Vorhersage von genau 1 noch in
    # der letzten Gruppe.
    gruppe = np.digitize(p, grenzen[1:-1])

    ergebnis = []
    for nummer in range(len(grenzen) - 1):
        in_gruppe = gruppe == nummer
        anzahl = int(in_gruppe.sum())
        if anzahl == 0:
            continue
        anteil = eingetreten[in_gruppe].mean()
        unsicherheit = 1.96 * np.sqrt(anteil * (1 - anteil) / anzahl)
        ergebnis.append((p[in_gruppe].mean(), anteil, unsicherheit, anzahl))
    return ergebnis


def erkannte_ausgaenge(p, wahr):
    """
    Pro Ausgang (Heimsieg, Remis, Auswaertssieg): Wie oft kam er vor, und wie oft
    war er dann auch der Tipp des Modells? Gibt Paare (erkannt, vorgekommen) zurueck.
    """
    tipp, echt = np.argmax(p, axis=1), np.argmax(wahr, axis=1)
    return [(int(np.sum((tipp == i) & (echt == i))), int(np.sum(echt == i)))
            for i in range(wahr.shape[1])]


# ---------------------------------------------------------------------------
# 2. Bausteine zum Zeichnen. Jede Funktion gibt ein Stueck SVG als Text zurueck.
#    In SVG liegt der Nullpunkt oben links, y waechst nach unten.
# ---------------------------------------------------------------------------

def skala(wert, von, bis, start, ende):
    """Rechnet einen Wert zwischen von und bis in eine Pixelposition um."""
    return start + (wert - von) / (bis - von) * (ende - start)


def zahl(wert, stellen=1):
    """Zahl mit deutschem Komma."""
    return f"{wert:.{stellen}f}".replace(".", ",")


def text(x, y, inhalt, groesse=13, farbe=GRAU, anker="start", fett=False):
    gewicht = 600 if fett else 400
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{groesse}" fill="{farbe}" '
            f'text-anchor="{anker}" font-weight="{gewicht}">{escape(inhalt)}</text>')


def strich(x1, y1, x2, y2, farbe=LINIE, dicke=1, gestrichelt=False):
    muster = ' stroke-dasharray="6 4"' if gestrichelt else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{farbe}" stroke-width="{dicke}"{muster}/>')


def punkt(x, y, farbe):
    # Der Rand in der Hintergrundfarbe trennt Punkte, die sich ueberdecken.
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{farbe}" '
            f'stroke="{OFFWHITE}" stroke-width="2"/>')


def balken(x, y, breite, farbe):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{breite:.1f}" height="22" fill="{farbe}"/>'


def legende(y):
    teile = []
    for i, (_, name, farbe) in enumerate(MODELLE):
        teile += [punkt(30 + i * 130, y - 4, farbe), text(42 + i * 130, y, name, farbe=ANTHRAZIT)]
    return teile


def als_svg(titel, untertitel, fusszeile, hoehe, teile):
    """
    Setzt Hintergrund, Ueberschrift und die gezeichneten Teile zusammen. Der feste
    Hintergrund ist noetig, weil GitHub auch ein dunkles Design hat: Dort waere
    dunkle Schrift auf durchsichtigem Grund unlesbar.

    Die Fusszeile nennt Modell und Spiele, damit jedes Bild auch allein
    verstaendlich ist, zum Beispiel auf einer Projektseite.
    """
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {BREITE} {hoehe}" '
        f'width="{BREITE}" height="{hoehe}" role="img" aria-label="{escape(titel)}" '
        'font-family="-apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
        f'<rect width="{BREITE}" height="{hoehe}" rx="8" fill="{OFFWHITE}"/>',
        text(24, 38, titel, groesse=20, farbe=ANTHRAZIT, fett=True),
        text(24, 60, untertitel),
        *teile,
        text(24, hoehe - 16, fusszeile, groesse=12),
        "</svg>",
    ]) + "\n"


# ---------------------------------------------------------------------------
# 3. Die vier Grafiken
# ---------------------------------------------------------------------------

def fusszeile(anzahl_spiele):
    return (f"Mein Modell: Poisson, Fenster A. {anzahl_spiele} Testspiele aus "
            f"{saison_name(TESTSAISONS[0])} bis {saison_name(TESTSAISONS[-1])}.")


def zeichne_vergleich(saisons):
    """Log-Loss pro Saison, eine Zeile pro Saison und ein Punkt pro Modell."""
    von, bis, links, rechts = 0.90, 1.10, 110, 610
    teile = legende(92)

    for wert in [0.90, 0.95, 1.00, 1.05, 1.10]:
        x = skala(wert, von, bis, links, rechts)
        teile += [strich(x, 112, x, 282), text(x, 302, zahl(wert, 2), anker="middle")]

    for i, (saison, wahr, vorhersagen) in enumerate(saisons):
        y = 142 + i * 56
        werte = [(log_loss(vorhersagen[modell], wahr), farbe) for modell, _, farbe in MODELLE]
        nur_werte = [wert for wert, _ in werte]
        teile.append(text(24, y + 1, saison_name(saison), farbe=ANTHRAZIT, fett=True))
        teile.append(text(24, y + 17, f"{len(wahr)} Spiele", groesse=12))
        teile.append(strich(skala(min(nur_werte), von, bis, links, rechts), y,
                            skala(max(nur_werte), von, bis, links, rechts), y, dicke=3))
        for wert, farbe in werte:
            teile.append(punkt(skala(wert, von, bis, links, rechts), y, farbe))

    teile.append(text((links + rechts) / 2, 326, "Log-Loss (weiter links ist besser)",
                      anker="middle"))
    return als_svg("Besser als die Basislinie, hinter dem Buchmacher",
                   "Fehler der Vorhersagen pro Saison. Basislinie = immer die üblichen Häufigkeiten.",
                   fusszeile(sum(len(wahr) for _, wahr, _ in saisons)), 376, teile)


def zeichne_kalibrierung(p, wahr):
    """Vorhergesagte gegen echte Haeufigkeit. Auf der Diagonale stimmt beides."""
    links, rechts, oben, unten = 76, 606, 86, 406
    teile = []
    for wert in [0, 0.2, 0.4, 0.6, 0.8, 1]:
        x, y = skala(wert, 0, 1, links, rechts), skala(wert, 0, 1, unten, oben)
        teile += [strich(links, y, rechts, y),
                  text(links - 10, y + 4, f"{wert * 100:.0f} %", anker="end"),
                  text(x, unten + 20, f"{wert * 100:.0f} %", anker="middle")]

    teile.append(strich(links, unten, rechts, oben, farbe=GRAU, dicke=1.5, gestrichelt=True))
    teile.append(text(skala(0.93, 0, 1, links, rechts), skala(0.80, 0, 1, unten, oben),
                      "perfekt", anker="middle"))

    for vorhergesagt, anteil, unsicherheit, _ in kalibrierung(p, wahr):
        x = skala(vorhergesagt, 0, 1, links, rechts)
        teile.append(strich(x, skala(max(anteil - unsicherheit, 0), 0, 1, unten, oben),
                            x, skala(min(anteil + unsicherheit, 1), 0, 1, unten, oben),
                            farbe=GRUEN, dicke=2))
        teile.append(punkt(x, skala(anteil, 0, 1, unten, oben), GRUEN))

    teile.append(text((links + rechts) / 2, unten + 46, "So wahrscheinlich war es laut Modell",
                      anker="middle"))
    return als_svg("Die Prozentzahlen stimmen ungefähr",
                   "So oft trat es wirklich ein. Senkrechte Striche: Unsicherheit (± 1,96 Standardfehler).",
                   fusszeile(len(wahr)), 502, teile)


def zeichne_verlauf(saisons):
    """Trefferquote ueber alle Testspiele hinweg, eine Linie pro Modell."""
    links, rechts, oben, unten = 64, 500, 112, 432
    von, bis = 0.3, 0.8
    wahr = np.concatenate([wahr for _, wahr, _ in saisons])
    teile = legende(92)

    for wert in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        y = skala(wert, von, bis, unten, oben)
        teile += [strich(links, y, rechts, y),
                  text(links - 10, y + 4, f"{wert * 100:.0f} %", anker="end")]

    # Beschriftet wird jede Saison in der Mitte ihres Abschnitts.
    beginn = 0
    for saison, wahr_saison, _ in saisons:
        ende = beginn + len(wahr_saison)
        x = skala(ende, 0, len(wahr), links, rechts)
        mitte = skala((beginn + ende) / 2, 0, len(wahr), links, rechts)
        teile += [strich(x, oben, x, unten), text(mitte, unten + 20, saison_name(saison), anker="middle")]
        beginn = ende

    for modell, name, farbe in MODELLE:
        p = np.concatenate([vorhersagen[modell] for _, _, vorhersagen in saisons])
        quote = trefferquote_im_verlauf(p, wahr)
        punkte = " ".join(
            f"{skala(spiel, 0, len(wahr), links, rechts):.1f},{skala(quote[spiel - 1], von, bis, unten, oben):.1f}"
            for spiel in range(ERSTES_SPIEL_IM_VERLAUF, len(wahr) + 1))
        teile.append(f'<polyline points="{punkte}" fill="none" stroke="{farbe}" '
                     'stroke-width="2" stroke-linejoin="round"/>')
        y = skala(quote[-1], von, bis, unten, oben)
        teile += [punkt(rechts, y, farbe),
                  text(rechts + 12, y + 5, f"{zahl(quote[-1] * 100)} % {name}", farbe=ANTHRAZIT)]

    return als_svg("Gut die Hälfte der Tipps ist richtig",
                   f"Trefferquote über alle bisherigen Spiele, ab dem {ERSTES_SPIEL_IM_VERLAUF}. Spiel.",
                   fusszeile(len(wahr)), 492, teile)


def zeichne_ausgaenge(p, p_buchmacher, wahr):
    """Wie viele Heimsiege, Remis und Auswaertssiege hat das Modell erkannt?"""
    # Die Ueberschrift behauptet etwas ueber Remis. Stimmt es nicht mehr, soll das
    # Skript abbrechen, statt ein falsches Bild zu speichern. Geprueft werden alle
    # Tipps und nicht nur die richtigen: Auch ein falscher Remis-Tipp ist einer.
    for tipps in [np.argmax(p, axis=1), np.argmax(p_buchmacher, axis=1)]:
        assert not np.any(tipps == 1), "Es gibt Tipps auf Remis, Ueberschrift anpassen!"

    links, rechts = 130, 610
    werte = erkannte_ausgaenge(p, wahr)
    groesster = max(vorgekommen for _, vorgekommen in werte)
    teile = [balken(24, 80, 14, GRUEN), text(46, 96, "richtig getippt", farbe=ANTHRAZIT),
             balken(194, 80, 14, LINIE), text(216, 96, "anders getippt", farbe=ANTHRAZIT)]

    for i, (name, (erkannt, vorgekommen)) in enumerate(
            zip(["Heimsieg", "Remis", "Auswärtssieg"], werte)):
        y = 124 + i * 62
        teile.append(text(24, y + 16, name, farbe=ANTHRAZIT, fett=True))
        teile.append(balken(links, y, skala(vorgekommen, 0, groesster, 0, rechts - links), LINIE))
        teile.append(balken(links, y, skala(erkannt, 0, groesster, 0, rechts - links), GRUEN))
        teile.append(text(links, y + 38, f"{erkannt} von {vorgekommen} erkannt "
                                         f"({erkannt / vorgekommen * 100:.0f} %)"))

    return als_svg("Nie ein Tipp auf Remis, auch nicht vom Buchmacher",
                   "So endeten die Spiele wirklich. Grün: Der wahrscheinlichste Ausgang laut Modell traf ein.",
                   fusszeile(len(wahr)), 342, teile)


if __name__ == "__main__":
    saisons = lade_backtest()
    wahr = np.concatenate([wahr for _, wahr, _ in saisons])
    p = np.concatenate([vorhersagen[POISSON_A] for _, _, vorhersagen in saisons])
    p_buchmacher = np.concatenate([vorhersagen[PINNACLE] for _, _, vorhersagen in saisons])

    for dateiname, svg in [
        ("grafik_vergleich.svg", zeichne_vergleich(saisons)),
        ("grafik_kalibrierung.svg", zeichne_kalibrierung(p, wahr)),
        ("grafik_verlauf.svg", zeichne_verlauf(saisons)),
        ("grafik_ausgaenge.svg", zeichne_ausgaenge(p, p_buchmacher, wahr)),
    ]:
        (BILDER_ORDNER / dateiname).write_text(svg, encoding="utf-8")
        print(f"Gespeichert: bilder/{dateiname}")
