# gegnerstaerke.py
# Sagt das Poisson-Modell besser vorher, wenn es die Staerke der Gegner
# beruecksichtigt?
#
# In model.py ist die Angriffsstaerke der Tor-Schnitt eines Teams geteilt durch
# den Liga-Schnitt. Ein Tor gegen den Tabellenletzten zaehlt dort genauso viel
# wie eines gegen den Meister. Hier werden Angriff und Abwehr ALLER Teams
# gemeinsam geschaetzt (PoissonRegressor aus scikit-learn):
#
#     ln(erwartete Tore) = Grundwert + Heimvorteil + Angriff(Team) + Abwehr(Gegner)
#
# Der Heimvorteil zaehlt nur fuer das Heimteam.
#
# Gesucht sind die Werte, die zu allen Ergebnissen zusammen am besten passen. Wer
# seine Tore gegen starke Abwehrreihen schiesst, bekommt deshalb einen hoeheren
# Angriffswert als ein Team mit gleich vielen Toren gegen schwache.
#
# Alles andere ist gleich wie beim zeitgewichteten Poisson-Modell: dieselben
# Trainingsspiele, Gewichte, Aufsteiger-Mischung und Umrechnung in
# Wahrscheinlichkeiten. Ein Unterschied kommt also nur vom Schaetzen der Staerken.
#
# Vorgehen wie in ml_modell.py:
#   1. Die Kandidaten fuer alpha stehen vorher fest (ALPHAS).
#   2. Auswahl: NUR auf der Saison 2023/24.
#   3. Vergleich: einmal auf 2024/25 und 2025/26.
# Diese Saisons sind aus frueheren Backtests schon bekannt, es ist also kein
# unberuehrter Test. 2026/27 wird hier nirgends geladen, und das Modell tritt auch
# nicht im Abschlusstest an (TESTPLAN.md). Ein sauberer Test braeuchte 2027/28.
#
# Start:  python3 gegnerstaerke.py   (braucht scikit-learn aus requirements-dev.txt)

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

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

# HALBWERTSZEIT (540 Tage) wird uebernommen und nicht neu gesucht. So bleibt alpha
# die einzige neue Stellschraube.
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
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "gegnerstaerke.md"

# Die Kandidaten, VOR dem ersten Lauf festgelegt. alpha steuert die
# Regularisierung: Je groesser alpha, desto staerker werden alle Teams Richtung
# Durchschnitt gezogen. 0 geht nicht: Man koennte dann alle Angriffswerte erhoehen
# und den Grundwert senken, ohne dass sich eine Vorhersage aendert. Es gaebe also
# keine eindeutige Loesung.
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1]

GEMEINSAM = "Poisson gemeinsam geschaetzt"
MODELLE = [BASISLINIE, POISSON_A, POISSON, GEMEINSAM, PINNACLE]


# ---------------------------------------------------------------------------
# 1. Staerken gemeinsam schaetzen
# ---------------------------------------------------------------------------

def zwei_zeilen_pro_spiel(spiele, gewichte):
    """
    Macht aus jedem Spiel zwei Zeilen: einmal greift das Heimteam an, einmal das
    Auswaertsteam.

    Warum? Die Regression sagt EINE Zahl pro Zeile vorher, ein Spiel hat aber zwei
    Torzahlen. Aus "A gegen B 3:1" wird:
        A greift an, B verteidigt, zuhause = 1, 3 Tore
        B greift an, A verteidigt, zuhause = 0, 1 Tor
    """
    heim_greift_an = pd.DataFrame({
        "angriff": spiele["heim"], "abwehr": spiele["auswaerts"],
        "zuhause": 1.0, "tore": spiele["heimtore"], "gewicht": gewichte})
    auswaerts_greift_an = pd.DataFrame({
        "angriff": spiele["auswaerts"], "abwehr": spiele["heim"],
        "zuhause": 0.0, "tore": spiele["auswaertstore"], "gewicht": gewichte})
    return pd.concat([heim_greift_an, auswaerts_greift_an], ignore_index=True)


def schaetze_staerken(spiele, gewichte, alpha):
    """
    Schaetzt Angriff und Abwehr aller Teams gemeinsam. Gibt dasselbe Dictionary
    zurueck wie model.berechne_staerken(), damit Aufsteiger-Mischung und
    Vorhersage unveraendert weiterbenutzt werden koennen.

    spiele:   Tabelle im Modellformat, siehe daten.ins_modellformat()
    gewichte: eine Zahl pro Spiel, gleiche Reihenfolge und Zeilennummern
    """
    zeilen = zwei_zeilen_pro_spiel(spiele, gewichte)

    # Eine Regression braucht Zahlen statt Teamnamen. get_dummies macht pro Team
    # eine Spalte "angriff_..." und eine "abwehr_...", mit 1 beim Team der Zeile
    # und sonst 0. Jede Spalte bekommt einen Koeffizienten: den Wert dieses Teams.
    merkmale = pd.get_dummies(zeilen[["angriff", "abwehr"]], dtype=float)
    merkmale["zuhause"] = zeilen["zuhause"]

    # newton-cholesky rechnet bei wenigen Spalten schnell und genau.
    # Bekannte Schwaeche: alpha bremst auch den Heimvorteil. Er beruht aber auf
    # allen Spielen statt auf denen eines Teams und wird deshalb viel weniger
    # verkleinert als die Teamwerte.
    regression = PoissonRegressor(alpha=alpha, solver="newton-cholesky")
    regression.fit(merkmale, zeilen["tore"], sample_weight=zeilen["gewicht"])

    # Die Regression addiert Logarithmen, model.erwartete_tore() multipliziert
    # Faktoren. exp() rechnet um, denn exp(a + b) = exp(a) * exp(b). Aus einem
    # Koeffizienten 0 (Durchschnitt) wird so die Staerke 1.
    faktoren = pd.Series(np.exp(regression.coef_), index=merkmale.columns)
    grundwert = np.exp(regression.intercept_)

    teams = sorted(set(spiele["heim"]) | set(spiele["auswaerts"]))
    return {
        "liga_heim_schnitt": grundwert * faktoren["zuhause"],
        "liga_auswaerts_schnitt": grundwert,
        "staerken": {team: {"angriff": faktoren[f"angriff_{team}"],
                            "abwehr": faktoren[f"abwehr_{team}"]} for team in teams},
    }


# ---------------------------------------------------------------------------
# 2. Walk-Forward und Auswahl
# ---------------------------------------------------------------------------

def gemeinsame_vorhersagen(alle_spiele, saison, alpha):
    """
    Sagt alle Spiele einer Saison vorher. Aufbau wie zeitgewichtete_vorhersagen()
    in zeitgewichtung.py, nur die Staerken kommen aus schaetze_staerken().
    """
    testspiele = alle_spiele[alle_spiele["saison"] == saison]
    aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)

    zeilen = []
    vorhergesagte_spiele = []

    for datum, spiele_heute in testspiele.groupby("datum"):
        # Fenster "B" = alle Spiele strikt vor dem Datum.
        training = trainingsspiele(alle_spiele, datum, saison, "B")
        assert training["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

        gewichte = berechne_gewichte(training, datum, HALBWERTSZEIT)
        modell_heute = schaetze_staerken(ins_modellformat(training), gewichte, alpha)

        # Auch hier noetig: alpha zieht Teams mit wenigen Spielen zum
        # Durchschnitt ALLER Teams, Aufsteiger sind aber meist schwaecher.
        model.ergaenze_aufsteiger(modell_heute, training, aufsteiger, absteiger,
                                  spiele_heute, gewichte)

        zeilen.extend(poisson_fuer_spiele(modell_heute, spiele_heute))
        vorhergesagte_spiele.extend(spiele_heute.index)

    assert vorhergesagte_spiele == list(testspiele.index), "Reihenfolge der Spiele stimmt nicht!"
    return np.array(zeilen)


def waehle_alpha(alle_spiele):
    """
    Auswahl: das alpha mit dem niedrigsten Log-Loss auf 2023/24.

    Wie in waehle_halbwertszeit() werden die spaeteren Saisons vorher aus der
    Tabelle ENTFERNT. Sie koennen die Wahl also gar nicht beeinflussen.
    """
    pruefe_saisons(alle_spiele)

    bis_auswahl = BACKTEST_SAISONS[:BACKTEST_SAISONS.index(VALIDIERUNGSSAISON) + 1]
    sichtbar = alle_spiele[alle_spiele["saison"].isin(bis_auswahl)]
    assert not sichtbar["saison"].isin(VERGLEICHSSAISONS).any(), "Vergleichssaison in der Auswahl!"

    ergebnis = {}
    for alpha in ALPHAS:
        p = gemeinsame_vorhersagen(sichtbar, VALIDIERUNGSSAISON, alpha)
        ergebnis[alpha] = log_loss_mit_quoten(sichtbar, VALIDIERUNGSSAISON, p)

    return min(ergebnis, key=ergebnis.get), ergebnis


# ---------------------------------------------------------------------------
# 3. Ausgabe
# ---------------------------------------------------------------------------

HINWEIS = (
    "2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist "
    "deshalb kein unberuehrter Test. 2026/27 wurde weder geladen noch ausgewertet. Das Modell "
    "tritt auch nicht im Abschlusstest an, ein sauberer Test braeuchte die Saison 2027/28.")

HINWEIS_ZWEI_AENDERUNGEN = (
    "Gegenueber dem zeitgewichteten Modell aendern sich zwei Dinge: Die Gegnerstaerke zaehlt mit, "
    "und alpha zieht alle Teams etwas zum Durchschnitt. Ein Unterschied laesst sich deshalb "
    "nicht allein der Gegnerstaerke zuschreiben.")


def auswahl_als_zeilen(auswahl, bestes_alpha):
    """Log-Loss pro alpha auf 2023/24, fuer Konsole und Markdown gleich."""
    zeilen = []
    for alpha, wert in auswahl.items():
        markierung = "  <- gewaehlt" if alpha == bestes_alpha else ""
        zeilen.append(f"alpha = {alpha:<5}: {wert:.4f}{markierung}")
    return zeilen


def schreibe_markdown(pfad, auswahl_zeilen, poisson_auswahl, bestes_alpha, spiele_texte, zeilen,
                      unsicherheit_texte, abstand_text):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    md = ["# Gegnerstaerke: Angriff und Abwehr gemeinsam schaetzen", ""]
    md.append("Frage: Sagt das Poisson-Modell besser vorher, wenn ein Tor gegen eine starke Abwehr "
              "mehr zaehlt als eines gegen eine schwache?")
    md.append("")
    md.append(f"**Wichtig:** {HINWEIS}")
    md.append("")
    md.append("Modell: `ln(erwartete Tore) = Grundwert + Heimvorteil + Angriff(Team) + "
              "Abwehr(Gegner)`, geschaetzt mit `PoissonRegressor`. Der Heimvorteil zaehlt nur "
              "fuer das Heimteam. Trainingsspiele, Gewichte "
              f"(H = {HALBWERTSZEIT} Tage) und Aufsteiger-Mischung (K = {model.SHRINKAGE_K}) sind "
              "dieselben wie beim zeitgewichteten Poisson-Modell.")
    md.append("")
    md.append(HINWEIS_ZWEI_AENDERUNGEN)
    md.append("")
    md.append(f"## 1. Auswahl von alpha (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    md.append("")
    for zeile in auswahl_zeilen:
        md.append(f"- {zeile}")
    md.append("")
    md.append(f"Zum Vergleich, {POISSON} auf denselben Spielen: {poisson_auswahl:.4f}. Beide "
              "Werte sind etwas geschoent, weil H und alpha auf dieser Saison gewaehlt wurden.")
    md.append("")
    if bestes_alpha == min(ALPHAS):
        # Gehoert zum Ergebnis: Das beste alpha koennte auch noch kleiner sein.
        md.append("Gewaehlt wurde der kleinste Kandidat. Ob ein noch kleinerer besser waere, ist "
                  "offen. Die Kandidaten wurden nach dem Lauf bewusst nicht erweitert.")
        md.append("")
    md.append(f"## 2. Vergleich mit alpha = {bestes_alpha}")
    md.append("")
    for text in spiele_texte:
        md.append(f"- {text}")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 "
              "Standardfehler. Negativ = gemeinsame Schaetzung besser. Grobe Faustregel, kein "
              "formaler Test.")
    md.append("")
    for text in unsicherheit_texte:
        md.append(f"- {text}")
    md.append("")
    md.append(abstand_text)
    md.append("")
    md.append("Erzeugt mit `python3 lade_daten.py` und `python3 gegnerstaerke.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Schon vor dem Laden pruefen: 2026/27 soll nicht einmal eingelesen werden.
    assert UNBERUEHRTE_SAISON not in BACKTEST_SAISONS, "2026/27 ist die unberuehrte Testsaison!"
    alle_spiele, _ = lade_saisons(BACKTEST_SAISONS)

    # --- Schritt 1: alpha auswaehlen. Ab hier steht es fest. ---
    bestes_alpha, auswahl = waehle_alpha(alle_spiele)
    auswahl_zeilen = auswahl_als_zeilen(auswahl, bestes_alpha)

    # Das vorhandene Modell auf derselben Saison, nur zur Einordnung.
    poisson_auswahl = log_loss_mit_quoten(
        alle_spiele, VALIDIERUNGSSAISON,
        zeitgewichtete_vorhersagen(alle_spiele, VALIDIERUNGSSAISON, HALBWERTSZEIT))

    print(f"1. Auswahl von alpha (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    print("=" * 72)
    for zeile in auswahl_zeilen:
        print(zeile)
    print(f"Zum Vergleich, {POISSON}: {poisson_auswahl:.4f}")
    print()

    # --- Schritt 2: das gewaehlte alpha einmal vergleichen. ---
    zeilen = []
    spiele_texte = []
    alle_wahr = []
    alle_vorhersagen = {name: [] for name in MODELLE}

    for saison in VERGLEICHSSAISONS:
        # Basislinie, A und Pinnacle kommen unveraendert aus backtest_saisons.py.
        testspiele, vorhersagen, _ = walk_forward_saison(alle_spiele, saison)
        vorhersagen[POISSON] = zeitgewichtete_vorhersagen(alle_spiele, saison, HALBWERTSZEIT)
        vorhersagen[GEMEINSAM] = gemeinsame_vorhersagen(alle_spiele, saison, bestes_alpha)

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
                             (PINNACLE, "Pinnacle")]:
        mittel, bereich = differenz_mit_unsicherheit(gesamt[GEMEINSAM], gesamt[gegner],
                                                     gesamt_wahr)
        unsicherheit_texte.append(
            unsicherheits_text(f"Gemeinsam minus {kurzname}", mittel, bereich))

    # Wie weit liegen die beiden Modelle ueberhaupt auseinander?
    heimsieg = AUSGAENGE.index("H")
    abstand = np.abs(gesamt[GEMEINSAM][:, heimsieg] - gesamt[POISSON][:, heimsieg]) * 100
    abstand_text = (
        f"Die Chance auf einen Heimsieg unterscheidet sich zwischen gemeinsamer Schaetzung und "
        f"zeitgewichtetem Modell im Mittel um {abstand.mean():.1f} Prozentpunkte, hoechstens um "
        f"{abstand.max():.1f}.")

    print(f"2. Vergleich mit alpha = {bestes_alpha}")
    print("=" * 72)
    print(HINWEIS)
    print()
    for text in spiele_texte:
        print(text)
    print()
    drucke_tabelle(zeilen)
    print()
    print("Log-Loss-Differenz pro Spiel, beide Saisons, Mittelwert +/- 1,96 Standardfehler")
    print("(negativ = gemeinsame Schaetzung besser; grobe Faustregel, kein formaler Test):")
    for text in unsicherheit_texte:
        print(f"  {text}")
    print()
    print(abstand_text)
    print(HINWEIS_ZWEI_AENDERUNGEN)

    schreibe_markdown(ERGEBNIS_PFAD, auswahl_zeilen, poisson_auswahl, bestes_alpha, spiele_texte,
                      zeilen, unsicherheit_texte, abstand_text)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
