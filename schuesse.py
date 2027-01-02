# schuesse.py
# Sagt das Poisson-Modell besser vorher, wenn die Staerken nicht nur aus Toren,
# sondern auch aus Schuessen aufs Tor berechnet werden?
#
# Warum koennte das helfen? Tore sind selten und stark vom Zufall gepraegt. Schuesse
# aufs Tor gibt es rund dreimal so oft. Sie koennten also genauer zeigen, wie gut ein
# Team wirklich ist.
#
# Jedes Team bekommt zwei Paare von Staerken, beide mit model.berechne_staerken():
#   - aus Toren, wie bisher
#   - aus Schuessen aufs Tor, mit derselben Formel
# Danach werden sie gemischt:
#
#     staerke = (1 - anteil) * staerke_aus_toren + anteil * staerke_aus_schuessen
#
# Beides laesst sich direkt mischen, weil eine Staerke ein Verhaeltnis zum
# Liga-Schnitt ist: 1.2 heisst bei Toren und bei Schuessen "20 % mehr als normal".
#
# Alles andere ist gleich wie beim zeitgewichteten Poisson-Modell. Mit anteil = 0
# kaeme genau dieses Modell heraus. Ein Unterschied kommt also nur von den Schuessen.
#
# Unterschied zu ml_modell.py: Dort stecken die Schuesse der letzten 10 Spiele als
# Form in einer logistischen Regression. Hier fliessen sie aus allen
# Trainingsspielen direkt in Angriff und Abwehr ein.
#
# Vorgehen wie in gegnerstaerke.py:
#   1. Die Kandidaten fuer den Anteil stehen vorher fest (ANTEILE).
#   2. Auswahl: NUR auf der Saison 2023/24.
#   3. Vergleich: einmal auf 2024/25 und 2025/26.
# Diese Saisons sind aus frueheren Backtests schon bekannt, es ist also kein
# unberuehrter Test. 2026/27 wird hier nirgends geladen, und das Modell tritt auch
# nicht im Abschlusstest an (TESTPLAN.md). Ein sauberer Test braeuchte 2027/28.
#
# Start:  python3 schuesse.py   (braucht scikit-learn aus requirements-dev.txt,
#         weil ml_modell.py importiert wird)

import os
from pathlib import Path

import numpy as np

import model
from backtest_saisons import (
    BACKTEST_SAISONS,
    BASISLINIE,
    PINNACLE,
    POISSON_A,
    drucke_tabelle,
    markdown_tabelle,
    nur_spiele_mit_quoten,
    tabellenzeilen,
    trainingsspiele,
    unsicherheits_text,
    walk_forward_saison,
)
from daten import auf_und_absteiger, ins_modellformat, lade_saisons, saison_name
from evaluate import poisson_fuer_spiele
from kennzahlen import AUSGAENGE, differenz_mit_unsicherheit

# HALBWERTSZEIT (540 Tage) wird uebernommen und nicht neu gesucht. So bleibt der
# Anteil der Schuesse die einzige neue Stellschraube.
from ml_modell import (
    HALBWERTSZEIT,
    POISSON,
    UNBERUEHRTE_SAISON,
    VERGLEICHSSAISONS,
    pruefe_saisons,
)
from zeitgewichtung import (
    VALIDIERUNGSSAISON,
    berechne_gewichte,
    log_loss_mit_quoten,
    zeitgewichtete_vorhersagen,
)

# Relativ zu dieser Datei, damit das Skript von ueberall aus startet.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "schuesse.md"

# Die Kandidaten, VOR dem ersten Lauf festgelegt: Anteil der Schuesse an der
# Staerke. Nur vier grobe Stufen, denn je mehr Werte man probiert, desto eher passt
# einer zufaellig gut zu 2023/24. 0 fehlt, weil das das vorhandene zeitgewichtete
# Modell ist. Es steht in der Ausgabe als Vergleich daneben.
ANTEILE = [0.25, 0.5, 0.75, 1.0]

MIT_SCHUESSEN = "Poisson mit Schuessen aufs Tor"
MODELLE = [BASISLINIE, POISSON_A, POISSON, MIT_SCHUESSEN, PINNACLE]


# ---------------------------------------------------------------------------
# 1. Staerken aus Toren und Schuessen
# ---------------------------------------------------------------------------

def schuesse_im_modellformat(spiele):
    """
    Wie daten.ins_modellformat(), aber mit Schuessen aufs Tor an der Stelle der Tore.

    Die Spalten heissen trotzdem "heimtore" und "auswaertstore", weil
    model.berechne_staerken() diese Namen erwartet. So rechnet fuer Tore und
    Schuesse garantiert dieselbe Formel.
      HST = Home Shots on Target (Schuesse aufs Tor des Heimteams)
      AST = Away Shots on Target (Schuesse aufs Tor des Auswaertsteams)
    """
    # Hier pruefen, weil die Meldung in berechne_staerken() von fehlenden
    # Ergebnissen spricht und bei Schuessen in die Irre fuehren wuerde.
    if spiele[["HST", "AST"]].isna().any(axis=None):
        raise ValueError("Es gibt Spiele ohne Angabe der Schuesse aufs Tor.")

    return spiele[["HomeTeam", "AwayTeam", "HST", "AST"]].rename(columns={
        "HomeTeam": "heim",
        "AwayTeam": "auswaerts",
        "HST": "heimtore",
        "AST": "auswaertstore",
    })


def gemischte_staerken(training, gewichte, anteil):
    """
    Berechnet die Staerken einmal aus Toren und einmal aus Schuessen und mischt
    sie. Gibt dasselbe Dictionary zurueck wie model.berechne_staerken(), damit
    Aufsteiger-Mischung und Vorhersage unveraendert weiterbenutzt werden koennen.

    training: Spiele mit den Spaltennamen der CSV
    gewichte: eine Zahl pro Spiel, gleiche Reihenfolge und Zeilennummern
    anteil:   Gewicht der Schuesse, von 0 (nur Tore) bis 1 (nur Schuesse)
    """
    modell = model.berechne_staerken(ins_modellformat(training), gewichte)
    aus_schuessen = model.berechne_staerken(schuesse_im_modellformat(training), gewichte)

    # Nur die Staerken werden gemischt. Die Liga-Schnitte bleiben die aus Toren,
    # denn vorhergesagt werden Tore und keine Schuesse.
    for team, staerke in modell["staerken"].items():
        for art in ["angriff", "abwehr"]:
            staerke[art] = ((1 - anteil) * staerke[art]
                            + anteil * aus_schuessen["staerken"][team][art])
    return modell


# ---------------------------------------------------------------------------
# 2. Walk-Forward und Auswahl
# ---------------------------------------------------------------------------

def vorhersagen_mit_schuessen(alle_spiele, saison, anteil):
    """
    Sagt alle Spiele einer Saison vorher. Aufbau wie zeitgewichtete_vorhersagen()
    in zeitgewichtung.py, nur die Staerken kommen aus gemischte_staerken().
    """
    testspiele = alle_spiele[alle_spiele["saison"] == saison]
    aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)

    zeilen = []
    vorhergesagte_spiele = []

    for datum, spiele_heute in testspiele.groupby("datum"):
        # Fenster "B" = alle Spiele strikt vor dem Datum. Die Schuesse eines Spiels
        # kennt man wie die Tore erst nach dem Abpfiff. Auch sie kommen deshalb nur
        # aus training und nie aus spiele_heute.
        training = trainingsspiele(alle_spiele, datum, saison, "B")
        assert training["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

        gewichte = berechne_gewichte(training, datum, HALBWERTSZEIT)
        modell_heute = gemischte_staerken(training, gewichte, anteil)

        # Erst Tore und Schuesse mischen, dann die Aufsteiger: So beruht auch der
        # Ersatzwert der Absteiger auf denselben gemischten Staerken.
        model.ergaenze_aufsteiger(modell_heute, training, aufsteiger, absteiger,
                                  spiele_heute, gewichte)

        zeilen.extend(poisson_fuer_spiele(modell_heute, spiele_heute))
        vorhergesagte_spiele.extend(spiele_heute.index)

    assert vorhergesagte_spiele == list(testspiele.index), "Reihenfolge der Spiele stimmt nicht!"
    return np.array(zeilen)


def waehle_anteil(alle_spiele):
    """
    Auswahl: der Anteil mit dem niedrigsten Log-Loss auf 2023/24.

    Wie in waehle_halbwertszeit() werden die spaeteren Saisons vorher aus der
    Tabelle ENTFERNT. Sie koennen die Wahl also gar nicht beeinflussen.
    """
    pruefe_saisons(alle_spiele)

    bis_auswahl = BACKTEST_SAISONS[:BACKTEST_SAISONS.index(VALIDIERUNGSSAISON) + 1]
    sichtbar = alle_spiele[alle_spiele["saison"].isin(bis_auswahl)]
    assert not sichtbar["saison"].isin(VERGLEICHSSAISONS).any(), "Vergleichssaison in der Auswahl!"

    ergebnis = {}
    for anteil in ANTEILE:
        p = vorhersagen_mit_schuessen(sichtbar, VALIDIERUNGSSAISON, anteil)
        ergebnis[anteil] = log_loss_mit_quoten(sichtbar, VALIDIERUNGSSAISON, p)

    return min(ergebnis, key=ergebnis.get), ergebnis


# ---------------------------------------------------------------------------
# 3. Ausgabe
# ---------------------------------------------------------------------------

HINWEIS = (
    "2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist "
    "deshalb kein unberuehrter Test. 2026/27 wurde weder geladen noch ausgewertet. Das Modell "
    "tritt auch nicht im Abschlusstest an, ein sauberer Test braeuchte die Saison 2027/28.")

HINWEIS_MEHRERE_EXPERIMENTE = (
    "Nach Zeitgewichtung, logistischer Regression und Gegnerstaerke ist das schon das vierte "
    "Experiment auf denselben beiden Saisons. Mit jedem weiteren steigt das Risiko, dass eines "
    "nur durch Zufall gut aussieht.")


def auswahl_als_zeilen(auswahl, bester_anteil):
    """Log-Loss pro Anteil auf 2023/24, fuer Konsole und Markdown gleich."""
    zeilen = []
    for anteil, wert in auswahl.items():
        markierung = "  <- gewaehlt" if anteil == bester_anteil else ""
        zeilen.append(f"Anteil der Schuesse {anteil * 100:>3.0f} %: {wert:.4f}{markierung}")
    return zeilen


def schreibe_markdown(pfad, auswahl_zeilen, poisson_auswahl, bester_anteil, spiele_texte, zeilen,
                      unsicherheit_texte, abstand_text):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    md = ["# Schuesse aufs Tor: Staerken aus Toren und Schuessen", ""]
    md.append("Frage: Sagt das Poisson-Modell besser vorher, wenn Angriff und Abwehr auch aus "
              "Schuessen aufs Tor berechnet werden statt nur aus Toren?")
    md.append("")
    md.append(f"**Wichtig:** {HINWEIS}")
    md.append("")
    md.append(HINWEIS_MEHRERE_EXPERIMENTE)
    md.append("")
    md.append("Modell: `Staerke = (1 - Anteil) * Staerke aus Toren + Anteil * Staerke aus "
              "Schuessen aufs Tor`. Beide Staerken kommen aus derselben Formel. Trainingsspiele, "
              f"Gewichte (H = {HALBWERTSZEIT} Tage), Aufsteiger-Mischung (K = "
              f"{model.SHRINKAGE_K}) und Liga-Schnitte sind dieselben wie beim zeitgewichteten "
              "Poisson-Modell.")
    md.append("")
    md.append(f"## 1. Auswahl des Anteils (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    md.append("")
    for zeile in auswahl_zeilen:
        md.append(f"- {zeile}")
    md.append("")
    md.append(f"Zum Vergleich, {POISSON} auf denselben Spielen: {poisson_auswahl:.4f}. Das "
              "entspricht einem Anteil von 0 %. Alle Werte sind etwas geschoent, weil H auf dieser "
              "Saison gewaehlt wurde. Der gewaehlte Anteil ist es zusaetzlich, weil er der beste "
              "von vier ist.")
    md.append("")
    if bester_anteil == min(ANTEILE):
        # Gehoert zum Ergebnis: Der beste Anteil koennte auch noch kleiner sein.
        md.append("Gewaehlt wurde der kleinste Kandidat. Ob ein noch kleinerer Anteil besser "
                  "waere, ist offen. Die Kandidaten wurden nach dem Lauf bewusst nicht erweitert.")
        md.append("")
    md.append(f"## 2. Vergleich mit {bester_anteil * 100:.0f} % Schuessen")
    md.append("")
    for text in spiele_texte:
        md.append(f"- {text}")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 "
              "Standardfehler. Negativ = Modell mit Schuessen besser. Grobe Faustregel, kein "
              "formaler Test.")
    md.append("")
    for text in unsicherheit_texte:
        md.append(f"- {text}")
    md.append("")
    md.append(abstand_text)
    md.append("")
    md.append("Erzeugt mit `python3 lade_daten.py` und `python3 schuesse.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Schon vor dem Laden pruefen: 2026/27 soll nicht einmal eingelesen werden.
    assert UNBERUEHRTE_SAISON not in BACKTEST_SAISONS, "2026/27 ist die unberuehrte Testsaison!"
    alle_spiele, _ = lade_saisons(BACKTEST_SAISONS)

    # --- Schritt 1: Anteil auswaehlen. Ab hier steht er fest. ---
    bester_anteil, auswahl = waehle_anteil(alle_spiele)
    auswahl_zeilen = auswahl_als_zeilen(auswahl, bester_anteil)

    # Das vorhandene Modell auf derselben Saison, nur zur Einordnung.
    poisson_auswahl = log_loss_mit_quoten(
        alle_spiele, VALIDIERUNGSSAISON,
        zeitgewichtete_vorhersagen(alle_spiele, VALIDIERUNGSSAISON, HALBWERTSZEIT))

    print(f"1. Auswahl des Anteils (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    print("=" * 72)
    for zeile in auswahl_zeilen:
        print(zeile)
    print(f"Zum Vergleich, {POISSON}: {poisson_auswahl:.4f}")
    print()

    # --- Schritt 2: den gewaehlten Anteil einmal vergleichen. ---
    zeilen = []
    spiele_texte = []
    alle_wahr = []
    alle_vorhersagen = {name: [] for name in MODELLE}

    for saison in VERGLEICHSSAISONS:
        # Basislinie, A und Pinnacle kommen unveraendert aus backtest_saisons.py.
        testspiele, vorhersagen, _ = walk_forward_saison(alle_spiele, saison)
        vorhersagen[POISSON] = zeitgewichtete_vorhersagen(alle_spiele, saison, HALBWERTSZEIT)
        vorhersagen[MIT_SCHUESSEN] = vorhersagen_mit_schuessen(alle_spiele, saison, bester_anteil)

        wahr, gefiltert, ausgelassen = nur_spiele_mit_quoten(testspiele, vorhersagen, MODELLE)
        zeilen.extend(tabellenzeilen(saison_name(saison), wahr, gefiltert, MODELLE))
        spiele_texte.append(f"{saison_name(saison)}: {len(wahr)} Spiele bewertet, "
                            f"{ausgelassen} ohne Pinnacle-Quoten ausgelassen")

        alle_wahr.append(wahr)
        for name in MODELLE:
            alle_vorhersagen[name].append(gefiltert[name])

    gesamt_wahr = np.concatenate(alle_wahr)
    gesamt = {name: np.concatenate(alle_vorhersagen[name]) for name in MODELLE}
    zeilen.extend(tabellenzeilen("Gesamt", gesamt_wahr, gesamt, MODELLE))

    unsicherheit_texte = []
    for gegner, kurzname in [(POISSON, "Poisson zeitgewichtet"), (POISSON_A, "Poisson A"),
                             (BASISLINIE, "Basislinie"), (PINNACLE, "Pinnacle")]:
        mittel, bereich = differenz_mit_unsicherheit(gesamt[MIT_SCHUESSEN], gesamt[gegner],
                                                     gesamt_wahr)
        unsicherheit_texte.append(
            unsicherheits_text(f"Mit Schuessen minus {kurzname}", mittel, bereich))

    # Wie weit liegen die beiden Modelle ueberhaupt auseinander?
    heimsieg = AUSGAENGE.index("H")
    abstand = np.abs(gesamt[MIT_SCHUESSEN][:, heimsieg] - gesamt[POISSON][:, heimsieg]) * 100
    abstand_text = (
        f"Die Chance auf einen Heimsieg unterscheidet sich zwischen dem Modell mit Schuessen und "
        f"dem zeitgewichteten Modell im Mittel um {abstand.mean():.1f} Prozentpunkte, hoechstens "
        f"um {abstand.max():.1f}.")

    print(f"2. Vergleich mit {bester_anteil * 100:.0f} % Schuessen")
    print("=" * 72)
    print(HINWEIS)
    print(HINWEIS_MEHRERE_EXPERIMENTE)
    print()
    for text in spiele_texte:
        print(text)
    print()
    drucke_tabelle(zeilen)
    print()
    print("Log-Loss-Differenz pro Spiel, beide Saisons, Mittelwert +/- 1,96 Standardfehler")
    print("(negativ = Modell mit Schuessen besser; grobe Faustregel, kein formaler Test):")
    for text in unsicherheit_texte:
        print(f"  {text}")
    print()
    print(abstand_text)

    schreibe_markdown(ERGEBNIS_PFAD, auswahl_zeilen, poisson_auswahl, bester_anteil, spiele_texte,
                      zeilen, unsicherheit_texte, abstand_text)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
