# backtest_saisons.py
# Walk-Forward-Backtest des Poisson-Modells ueber mehrere Saisons.
#
# Warum zusaetzlich zu evaluate.py? Dort werden nur 192 Spiele einer Saison
# getestet. Bei so wenigen Spielen sind kleine Unterschiede zwischen Modellen
# nicht von Zufall zu unterscheiden. Hier werden drei komplette Saisons
# vorhergesagt (2023/24, 2024/25, 2025/26), mit Training aus bis zu fuenf
# Saisons (ab 2021/22).
#
# Vorgehen fuer jedes Datum einer Testsaison:
#   1. Staerken mit model.berechne_staerken() aus Spielen STRIKT VOR diesem
#      Datum berechnen - und zwar mit zwei verschiedenen Trainingsfenstern:
#        A) "Aktuell + Vorsaison": nur laufende und vorige Saison
#        B) "Alle bisherigen":     alle geladenen Spiele ab 2021/22
#   2. Aufsteiger: Ihre Staerke wird mit einem Ersatzwert gemischt, solange
#      sie im Training erst wenige Spiele haben (Shrinkage, siehe
#      ergaenze_aufsteiger() in model.py).
#   3. Die Spiele dieses Datums vorhersagen.
# Zum Vergleich: Basislinie (Ergebnis-Haeufigkeiten) und Pinnacle-Quoten.
#
# Daten: football-data.co.uk, geladen mit lade_daten.py nach data/saisons/.
# Start:  python3 backtest_saisons.py

import os
from pathlib import Path

import numpy as np

import model
from daten import (
    auf_und_absteiger,
    ins_modellformat,
    lade_saisons,
    saison_name,
    teams_der_saison,
    vorsaison,
)
from evaluate import (
    basislinie_vorhersagen,
    buchmacher_vorhersagen,
    poisson_fuer_spiele,
    tatsaechliche_ausgaenge,
)
from kennzahlen import accuracy, brier_score, differenz_mit_unsicherheit, log_loss

# Relativ zu dieser Datei, damit das Skript von ueberall aus startet.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "backtest_saisons.md"

# Alle Saisons der Backtests in zeitlicher Reihenfolge. Die laufende Saison aus
# ALLE_SAISONS (lade_daten.py) fehlt bewusst: Sonst wuerden sich die Ergebnisse
# mit jedem neuen Spieltag aendern.
# 2019/20 und 2020/21 fehlen bewusst (Corona, kaum Heimvorteil - siehe
# Begruendung in lade_daten.py).
BACKTEST_SAISONS = ["2122", "2223", "2324", "2425", "2526"]

# Diese Saisons werden vorhergesagt. 2021/22 und 2022/23 dienen nur als
# Training, damit schon das erste Testspiel genug Vorgeschichte hat.
TESTSAISONS = ["2324", "2425", "2526"]

QUOTEN_SPALTEN = ["PSH", "PSD", "PSA"]

# Namen der Modelle, wie sie in den Tabellen stehen. Als Konstanten, damit
# Tippfehler sofort als Fehler auffallen statt als leere Tabellenzeile.
BASISLINIE = "Basislinie (Haeufigkeiten)"
POISSON_A = "Poisson A (Aktuell + Vorsaison)"
POISSON_B = "Poisson B (Alle bisherigen)"
PINNACLE = "Buchmacher (Pinnacle)"
MODELLE = [BASISLINIE, POISSON_A, POISSON_B, PINNACLE]


# ---------------------------------------------------------------------------
# 1. Datencheck
# ---------------------------------------------------------------------------

def hat_quoten(spiele):
    """True/False pro Spiel: Sind alle drei Pinnacle-Quoten vorhanden?"""
    return spiele[QUOTEN_SPALTEN].notna().all(axis=1).to_numpy()


def pruefe_daten(alle_spiele, formate):
    """
    Gibt einen Datencheck in der Konsole aus, BEVOR gerechnet wird.

    Warum? Fehler in den Daten fallen sonst erst als seltsame Ergebnisse auf -
    oder gar nicht. Typische Fallen bei mehreren Saisons: unvollstaendige
    Dateien, unterschiedliche Datumsformate, uneinheitlich geschriebene
    Teamnamen ("Man United" in einer Saison, "Man Utd" in einer anderen waeren
    fuer das Modell zwei verschiedene Teams) und fehlende Quoten.
    """
    print("Datencheck")
    print("=" * 72)

    # --- Spiele, Datumsformat, Zeitraum, fehlende Quoten pro Saison ---
    print(f"{'Saison':<9}{'Spiele':>7}  {'Datumsformat':<14}{'Zeitraum':<27}{'ohne Pinnacle':>13}")
    for saison in BACKTEST_SAISONS:
        spiele = alle_spiele[alle_spiele["saison"] == saison]
        # Eine Saison hat 20 Teams, jedes spielt 2x gegen jedes andere: 20*19 = 380.
        hinweis = "" if len(spiele) == 380 else "  <- erwartet 380!"
        zeitraum = f"{spiele['datum'].min():%d.%m.%Y} - {spiele['datum'].max():%d.%m.%Y}"
        ohne_quoten = int((~hat_quoten(spiele)).sum())
        print(f"{saison_name(saison):<9}{len(spiele):>7}  {formate[saison]:<14}"
              f"{zeitraum:<27}{ohne_quoten:>13}{hinweis}")
    print()

    # --- Teamnamen ---
    # Zwei Pruefungen, die ein Computer gut kann:
    #   1. Leerzeichen am Anfang/Ende ("Arsenal " waere ein anderes Team)
    #   2. Namen, die sich nur in Gross-/Kleinschreibung oder Satzzeichen
    #      unterscheiden ("Nott'm Forest" gegen "Nottm Forest")
    # Abkuerzungen ("Man Utd" gegen "Man United") findet das nicht - deshalb
    # wird die komplette Liste zusaetzlich zum Ansehen ausgegeben.
    alle_namen = sorted(set(alle_spiele["HomeTeam"]) | set(alle_spiele["AwayTeam"]))
    mit_leerzeichen = [name for name in alle_namen if name != name.strip()]

    nach_vereinfachtem_namen = {}
    for name in alle_namen:
        vereinfacht = "".join(zeichen for zeichen in name.lower() if zeichen.isalnum())
        nach_vereinfachtem_namen.setdefault(vereinfacht, []).append(name)
    doppelt = [namen for namen in nach_vereinfachtem_namen.values() if len(namen) > 1]

    print(f"Teamnamen: {len(alle_namen)} verschiedene ueber alle Saisons")
    if not mit_leerzeichen and not doppelt:
        print("  Keine Leerzeichen-Fehler, keine Doppelschreibungen gefunden.")
    for name in mit_leerzeichen:
        print(f"  AUFFAELLIG: Leerzeichen in '{name}'")
    for namen in doppelt:
        print(f"  AUFFAELLIG: vermutlich dasselbe Team: {namen}")

    # Pro Team: in wie vielen der geladenen Saisons dabei?
    eintraege = []
    for name in alle_namen:
        anzahl = sum(name in teams_der_saison(alle_spiele, saison) for saison in BACKTEST_SAISONS)
        eintraege.append(f"{name} ({anzahl})")
    print("  Alle Namen (Anzahl Saisons):")
    for start in range(0, len(eintraege), 5):
        print("    " + ", ".join(eintraege[start:start + 5]))
    print()

    # --- Auf- und Absteiger ---
    print("Auf- und Absteiger (gegenueber der Vorsaison):")
    for saison in BACKTEST_SAISONS[1:]:
        aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)
        print(f"  {saison_name(saison)}: Aufsteiger {', '.join(aufsteiger)}")
        print(f"  {'':7}  Absteiger der Vorsaison {', '.join(absteiger)}")
    print()

    # --- Fehlende Quoten (nur in den Testsaisons relevant) ---
    testspiele = alle_spiele[alle_spiele["saison"].isin(TESTSAISONS)]
    ohne = testspiele[~hat_quoten(testspiele)]
    print(f"Pinnacle-Quoten in den Testsaisons: {len(ohne)} Spiele ohne Quoten.")
    if len(ohne) > 0:
        print(f"  Zeitraum: {ohne['datum'].min():%d.%m.%Y} bis {ohne['datum'].max():%d.%m.%Y}")
        print("  Diese Spiele werden fuer ALLE Modelle aus der Bewertung genommen, damit")
        print("  alle Zeilen der Tabelle auf genau denselben Spielen beruhen.")
    print()


# ---------------------------------------------------------------------------
# 2. Walk-Forward
# ---------------------------------------------------------------------------

def trainingsspiele(alle_spiele, datum, saison, fenster):
    """
    Gibt die Trainingsspiele fuer ein Vorhersagedatum zurueck.

    Immer gilt: nur Spiele STRIKT vor dem Datum. Spiele vom selben Tag sind
    ausgeschlossen, weil man deren Ergebnis vor dem Anpfiff nicht kennt.

    fenster "A": zusaetzlich nur laufende und vorige Saison.
        Idee: Kader aendern sich jeden Sommer, alte Spiele sagen vielleicht
        wenig ueber die heutige Mannschaft.
    fenster "B": alle geladenen Spiele ab 2021/22.
        Idee: mehr Spiele = weniger Zufall in den Staerken.
    Welche Idee in der Praxis gewinnt, soll der Backtest zeigen.
    """
    bisher = alle_spiele[alle_spiele["datum"] < datum]

    if fenster == "A":
        erlaubte_saisons = [vorsaison(saison), saison]
        bisher = bisher[bisher["saison"].isin(erlaubte_saisons)]

    return bisher


def walk_forward_saison(alle_spiele, saison):
    """
    Sagt alle Spiele einer Testsaison Datum fuer Datum vorher.

    Gibt zurueck:
      - die Testspiele (in derselben Reihenfolge wie die Vorhersagen)
      - ein Dictionary Modellname -> Array mit Wahrscheinlichkeiten
      - ein Dictionary Fenster -> wie oft der Aufsteiger-Ersatzwert benutzt wurde
    """
    testspiele = alle_spiele[alle_spiele["saison"] == saison]
    aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)

    zeilen = {BASISLINIE: [], POISSON_A: [], POISSON_B: []}
    ersatz_benutzt = {"A": 0, "B": 0}
    vorhergesagte_spiele = []

    # Wie in evaluate.py: groupby("datum") liefert die Daten aufsteigend
    # sortiert, pro Durchlauf ein Datum mit allen Spielen dieses Tages.
    # So wird pro Datum und Fenster genau einmal neu berechnet.
    for datum, spiele_heute in testspiele.groupby("datum"):
        for fenster, modellname in [("A", POISSON_A), ("B", POISSON_B)]:
            training = trainingsspiele(alle_spiele, datum, saison, fenster)

            # Sicherheitscheck gegen ein Datenleck, fuer jedes Datum und Fenster.
            assert training["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

            modell_heute = model.berechne_staerken(ins_modellformat(training))
            ersatz_benutzt[fenster] += model.ergaenze_aufsteiger(
                modell_heute, training, aufsteiger, absteiger, spiele_heute)
            zeilen[modellname].extend(poisson_fuer_spiele(modell_heute, spiele_heute))

            # Basislinie: Ergebnis-Haeufigkeiten ALLER Spiele vor dem Datum,
            # also aus dem groessten Fenster B. Bei einer reinen Haeufigkeit
            # gibt es kein Problem mit veralteten Kadern, mehr Spiele machen
            # den Anteil nur stabiler.
            if fenster == "B":
                zeilen[BASISLINIE].extend(basislinie_vorhersagen(training, len(spiele_heute)))

        vorhergesagte_spiele.extend(spiele_heute.index)

    # Reihenfolge-Check wie in evaluate.py: Vorhersage Nummer i muss zu Spiel
    # Nummer i in testspiele gehoeren, sonst vergleichen die Kennzahlen
    # unbemerkt falsche Paare.
    assert vorhergesagte_spiele == list(testspiele.index), "Reihenfolge der Spiele stimmt nicht!"

    vorhersagen = {
        BASISLINIE: np.array(zeilen[BASISLINIE]),
        POISSON_A: np.array(zeilen[POISSON_A]),
        POISSON_B: np.array(zeilen[POISSON_B]),
        # Fuer Spiele ohne Quoten entstehen hier Zeilen mit "nan" (keine Zahl).
        # Die werden in nur_spiele_mit_quoten() herausgefiltert.
        PINNACLE: buchmacher_vorhersagen(testspiele),
    }
    return testspiele, vorhersagen, ersatz_benutzt


# ---------------------------------------------------------------------------
# 3. Bewertung
# ---------------------------------------------------------------------------

def nur_spiele_mit_quoten(testspiele, vorhersagen, modelle=MODELLE):
    """
    Behaelt nur die Spiele, fuer die Pinnacle-Quoten vorliegen - und zwar fuer
    ALLE Modelle gleich.

    Warum fuer alle? Wuerde man nur Pinnacle auf weniger Spielen bewerten,
    verglichen die Tabellenzeilen unterschiedliche Spiele miteinander, und die
    Unterschiede waeren nicht mehr nur den Modellen zuzuschreiben.
    """
    maske = hat_quoten(testspiele)
    wahr = tatsaechliche_ausgaenge(testspiele)[maske]

    gefiltert = {}
    for name in modelle:
        p = vorhersagen[name][maske]
        # Wie in evaluate.py: Jede Zeile muss eine vollstaendige Verteilung sein.
        assert np.allclose(p.sum(axis=1), 1.0), f"{name}: Zeilen summieren nicht zu 1"
        gefiltert[name] = p

    anzahl_ausgelassen = int((~maske).sum())
    return wahr, gefiltert, anzahl_ausgelassen


# ---------------------------------------------------------------------------
# 4. Ausgabe
# ---------------------------------------------------------------------------

def anzahl_unter_einem_prozent(p, wahr):
    """
    Bei wie vielen Spielen hat das Modell dem Ausgang, der wirklich eintrat,
    weniger als 1 % gegeben?

    Warum fest in der Ausgabe? Solche Prognosen sind fast immer ein Zeichen
    fuer einen Fehler (z.B. Staerke 0 nach einem einzigen Spiel), kein
    "mutiger Tipp". Beim Log-Loss koennen wenige davon das Ergebnis einer
    ganzen Saison bestimmen. Mit dieser Zahl in der Tabelle faellt das sofort
    auf, statt sich hinter einem Durchschnitt zu verstecken.
    """
    p_wahrer_ausgang = np.sum(p * wahr, axis=1)
    return int(np.sum(p_wahrer_ausgang < 0.01))


def tabellenzeilen(bezeichnung, wahr, vorhersagen, modelle=MODELLE):
    """Kennzahlen aller Modelle fuer eine Saison (oder alle zusammen)."""
    zeilen = []
    for name in modelle:
        p = vorhersagen[name]
        zeilen.append((bezeichnung, name, len(wahr),
                       accuracy(p, wahr), log_loss(p, wahr), brier_score(p, wahr),
                       anzahl_unter_einem_prozent(p, wahr)))
    return zeilen


def unsicherheits_text(titel, mittel, bereich):
    """Ein Satz zur Log-Loss-Differenz, fuer Konsole und Markdown gleich."""
    enthaelt_null = (mittel - bereich) <= 0 <= (mittel + bereich)
    lesart = "nicht von Zufall zu unterscheiden" if enthaelt_null else "Bereich enthaelt die 0 nicht"
    return f"{titel}: {mittel:+.4f} +/- {bereich:.4f} ({lesart})"


def drucke_tabelle(zeilen):
    """Kennzahlen-Tabelle fuer die Konsole, mit Leerzeile zwischen den Saisons."""
    print(f"{'Saison':<9}{'Modell':<34}{'Spiele':>7}{'Accuracy':>10}{'Log-Loss':>10}"
          f"{'Brier':>8}{'<1%':>6}")
    vorherige_saison = None
    for saison, name, anzahl, acc, ll, bs, unter_1 in zeilen:
        if vorherige_saison is not None and saison != vorherige_saison:
            print()
        vorherige_saison = saison
        print(f"{saison:<9}{name:<34}{anzahl:>7}{acc * 100:>8.1f} %{ll:>10.3f}{bs:>8.3f}"
              f"{unter_1:>6}")
    print()
    print("Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser.")
    print("<1%: Anzahl Spiele, bei denen das Modell dem echten Ausgang unter 1 % gab.")


def drucke_ergebnisse(zeilen, ersatz_texte, unsicherheit_texte):
    print("Walk-Forward-Backtest")
    print("=" * 72)
    drucke_tabelle(zeilen)
    print()
    print("Reiner Ersatzwert benutzt, Team ganz ohne eigene Staerke (Anzahl Team-Einsaetze):")
    for text in ersatz_texte:
        print(f"  {text}")
    print()
    print("Log-Loss-Differenz pro Spiel, alle Testsaisons, Mittelwert +/- 1,96 Standardfehler")
    print("(negativ = erstes Modell besser; grobe Faustregel, kein formaler Test):")
    for text in unsicherheit_texte:
        print(f"  {text}")


def markdown_tabelle(zeilen):
    """Dieselbe Tabelle als Liste von Markdown-Zeilen."""
    md = []
    md.append("| Saison | Modell | Spiele | Accuracy | Log-Loss | Brier-Score | P(echt) < 1 % |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for saison, name, anzahl, acc, ll, bs, unter_1 in zeilen:
        md.append(f"| {saison} | {name} | {anzahl} | {acc * 100:.1f} % | {ll:.3f} | "
                  f"{bs:.3f} | {unter_1} |")
    md.append("")
    md.append("Accuracy: hoeher ist besser. Log-Loss und Brier-Score: niedriger ist besser. "
              "P(echt) < 1 %: Anzahl Spiele, bei denen das Modell dem echten Ausgang "
              "weniger als 1 % gab.")
    return md


def schreibe_markdown(pfad, zeilen, ersatz_texte, unsicherheit_texte, ausgelassen_texte):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    md = ["# Backtest ueber mehrere Saisons (Walk-Forward)", ""]
    md.append("Daten: Premier League von football-data.co.uk, Saisons "
              + ", ".join(saison_name(s) for s in BACKTEST_SAISONS)
              + ". 2019/20 und 2020/21 bewusst ausgelassen (Corona, kaum Heimvorteil).")
    md.append("")
    md.append("Vorhergesagt werden die Saisons "
              + ", ".join(saison_name(s) for s in TESTSAISONS)
              + ". Vor jedem Spieltag werden die Staerken aus allen Spielen strikt vor "
              "diesem Datum neu berechnet:")
    md.append("")
    md.append("- **Fenster A (Aktuell + Vorsaison):** nur laufende und vorige Saison")
    md.append("- **Fenster B (Alle bisherigen):** alle Spiele ab 2021/22")
    md.append("- **Basislinie:** Ergebnis-Haeufigkeiten aller Spiele vor dem Datum")
    md.append("- **Pinnacle:** 1/Quote, normalisiert (ohne Marge)")
    md.append("")
    md.append("Aufsteiger: Ersatzwert = Durchschnitt der drei Absteiger der Vorsaison. "
              f"Gemischt mit der eigenen Staerke als (n * eigene + {model.SHRINKAGE_K} * Ersatzwert) "
              f"/ (n + {model.SHRINKAGE_K}), n = eigene Spiele im Trainingsfenster. Ohne eigene "
              "Spiele gilt der reine Ersatzwert.")
    md.append("")
    md.append("Spiele ohne Pinnacle-Quoten sind fuer alle Modelle aus der Bewertung genommen:")
    md.append("")
    for text in ausgelassen_texte:
        md.append(f"- {text}")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("**Reiner Ersatzwert benutzt**, Team ganz ohne eigene Staerke (Anzahl Team-Einsaetze):")
    md.append("")
    for text in ersatz_texte:
        md.append(f"- {text}")
    md.append("")
    md.append("**Log-Loss-Differenz pro Spiel**, alle Testsaisons, Mittelwert +/- 1,96 "
              "Standardfehler. Negativ = erstes Modell besser. Grobe Faustregel, kein "
              "formaler Test (Spiele sind nicht voellig unabhaengig voneinander).")
    md.append("")
    for text in unsicherheit_texte:
        md.append(f"- {text}")
    md.append("")
    md.append("Erzeugt mit `python3 lade_daten.py` und `python3 backtest_saisons.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    alle_spiele, formate = lade_saisons(BACKTEST_SAISONS)
    pruefe_daten(alle_spiele, formate)

    zeilen = []
    ersatz_texte = []
    ausgelassen_texte = []

    # Fuer die Gesamtwertung werden die bewerteten Spiele aller Testsaisons
    # gesammelt und am Ende zusammengehaengt.
    alle_wahr = []
    alle_vorhersagen = {name: [] for name in MODELLE}

    for saison in TESTSAISONS:
        testspiele, vorhersagen, ersatz_benutzt = walk_forward_saison(alle_spiele, saison)
        wahr, gefiltert, ausgelassen = nur_spiele_mit_quoten(testspiele, vorhersagen)

        zeilen.extend(tabellenzeilen(saison_name(saison), wahr, gefiltert))
        ersatz_texte.append(f"{saison_name(saison)}: Fenster A {ersatz_benutzt['A']}x, "
                            f"Fenster B {ersatz_benutzt['B']}x")
        ausgelassen_texte.append(f"{saison_name(saison)}: {ausgelassen} von "
                                 f"{len(testspiele)} Spielen ausgelassen")

        alle_wahr.append(wahr)
        for name in MODELLE:
            alle_vorhersagen[name].append(gefiltert[name])

    # np.concatenate haengt die Arrays der einzelnen Saisons untereinander.
    gesamt_wahr = np.concatenate(alle_wahr)
    gesamt = {name: np.concatenate(alle_vorhersagen[name]) for name in MODELLE}
    zeilen.extend(tabellenzeilen("Gesamt", gesamt_wahr, gesamt))

    # Unsicherheit: die Fenster gegeneinander und BEIDE gegen Pinnacle. Nur das
    # bessere Fenster zu zeigen waere geschoent: Welches besser ist, weiss man erst
    # nach dem Blick auf dieselben Testspiele.
    unsicherheit_texte = []
    for titel, modell_1, modell_2 in [
        ("Poisson A minus Poisson B", POISSON_A, POISSON_B),
        ("Poisson A minus Pinnacle", POISSON_A, PINNACLE),
        ("Poisson B minus Pinnacle", POISSON_B, PINNACLE),
    ]:
        mittel, bereich = differenz_mit_unsicherheit(gesamt[modell_1], gesamt[modell_2],
                                                     gesamt_wahr)
        unsicherheit_texte.append(unsicherheits_text(titel, mittel, bereich))

    drucke_ergebnisse(zeilen, ersatz_texte, unsicherheit_texte)
    schreibe_markdown(ERGEBNIS_PFAD, zeilen, ersatz_texte, unsicherheit_texte, ausgelassen_texte)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
