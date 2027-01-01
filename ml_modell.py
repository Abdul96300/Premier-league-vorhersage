# ml_modell.py
# Sagt eine logistische Regression Heimsieg, Remis und Auswaertssieg besser
# vorher als das Poisson-Modell, wenn sie zusaetzlich die Form und die Schuesse
# aufs Tor kennt?
#
# Die Regression ersetzt das Poisson-Modell nicht, sie baut darauf auf: Sie
# bekommt dessen Wahrscheinlichkeiten als Merkmale und lernt aus frueheren
# Saisons, ob man sie korrigieren sollte und ob die Form dabei hilft.
#
# Vorgehen, damit der Vergleich fair ist:
#   1. Die Kandidaten (zwei Merkmalsgruppen, fuenf Werte fuer alpha) stehen
#      vorher fest.
#   2. Auswahl: NUR auf der Saison 2023/24, trainiert auf 2022/23.
#   3. Vergleich: Die gewaehlte Kombination sagt 2024/25 und 2025/26 vorher und
#      wird einmal mit Poisson und Pinnacle verglichen.
# 2024/25 und 2025/26 sind aus den frueheren Backtests schon bekannt. Der echte
# Test ist deshalb erst die Saison 2026/27. Sie wird hier nirgends geladen.
#
# Start:  python3 ml_modell.py   (braucht scikit-learn aus requirements-dev.txt)

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest_saisons import (
    BACKTEST_SAISONS,
    BASISLINIE,
    PINNACLE,
    drucke_tabelle,
    markdown_tabelle,
    nur_spiele_mit_quoten,
    tabellenzeilen,
    trainingsspiele,
    unsicherheits_text,
    walk_forward_saison,
)
from daten import lade_saisons, saison_name
from kennzahlen import AUSGAENGE, differenz_mit_unsicherheit
from lade_daten import ALLE_SAISONS

# TESTSAISONS heisst hier VERGLEICHSSAISONS, weil der echte Test fuer dieses
# Modell noch kommt (2026/27).
from zeitgewichtung import TESTSAISONS as VERGLEICHSSAISONS
from zeitgewichtung import (
    VALIDIERUNGSSAISON,
    log_loss_mit_quoten,
    zeitgewichtete_vorhersagen,
)

# Relativ zu dieser Datei, damit das Skript von ueberall aus startet.
ERGEBNIS_PFAD = Path(__file__).resolve().parent / "results" / "ml_modell.md"

# Die unberuehrte Testsaison. Sie steht hier nur, damit pruefe_saisons() sie
# ausschliessen kann.
UNBERUEHRTE_SAISON = "2627"

# Halbwertszeit des Poisson-Modells in Tagen. zeitgewichtung.py hat 540 auf
# 2023/24 ausgewaehlt. Der Wert wird uebernommen und nicht neu gesucht: Sonst
# kaeme zu den zehn Kandidaten unten noch eine weitere Stellschraube dazu.
HALBWERTSZEIT = 540

# So viele Spiele zaehlen zur Form eines Teams.
FORM_SPIELE = 10

POISSON_MERKMALE = ["ln(p_H/p_D)", "ln(p_A/p_D)"]
FORM_MERKMALE = ["Form Tore", "Form Schuesse"]

# Die Kandidaten, VOR dem ersten Lauf festgelegt. Die Gruppe "Poisson" zeigt, was
# allein das Nachkorrigieren der Poisson-Werte bringt. Ohne sie wuesste man bei
# einem Gewinn nicht, ob er wirklich von der Form kommt.
MERKMALSGRUPPEN = {
    "Poisson": POISSON_MERKMALE,
    "Poisson + Form": POISSON_MERKMALE + FORM_MERKMALE,
}

# alpha steuert die Regularisierung: Je groesser alpha, desto staerker werden die
# Koeffizienten Richtung 0 gezogen. Das schuetzt davor, Zufall aus wenigen
# Trainingsspielen auswendig zu lernen. (Bis scikit-learn 1.9 hiess der Parameter
# C, mit alpha = 1 / C.)
ALPHAS = [0.1, 1, 10, 100, 1000]

POISSON = f"Poisson zeitgewichtet (H = {HALBWERTSZEIT})"
REGRESSION = "Logistische Regression"
MODELLE = [BASISLINIE, POISSON, REGRESSION, PINNACLE]


def pruefe_saisons(alle_spiele):
    """
    Bricht ab, wenn andere Saisons als die der Backtests in der Tabelle stehen.

    Warum zwei asserts? Der zweite greift auch dann, wenn jemand spaeter 2026/27
    in BACKTEST_SAISONS eintraegt. Eine Testsaison ist nur einmal unberuehrt.
    """
    saisons = set(alle_spiele["saison"])
    assert saisons <= set(BACKTEST_SAISONS), f"Unerlaubte Saison in den Daten: {saisons}"
    assert UNBERUEHRTE_SAISON not in saisons, "2026/27 ist die unberuehrte Testsaison!"


# ---------------------------------------------------------------------------
# 1. Merkmale
# ---------------------------------------------------------------------------

def poisson_merkmale(p):
    """
    Macht aus den drei Poisson-Wahrscheinlichkeiten zwei Merkmale:
    ln(p_H / p_D) und ln(p_A / p_D).

    Warum nicht die Wahrscheinlichkeiten selbst? Eine logistische Regression
    rechnet intern mit genau solchen Logarithmen von Verhaeltnissen. Mit den
    passenden Koeffizienten kann sie die Poisson-Vorhersage deshalb unveraendert
    durchreichen und muss nur lernen, was daran zu korrigieren ist.

    Warum nur zwei? Die drei Werte summieren sich zu 1, der dritte bringt also
    keine neue Information. Warum p_D unten? Remis ist der mittlere Ausgang, so
    steht ein Merkmal fuer das Heimteam und eines fuer das Auswaertsteam.
    """
    heim, remis, auswaerts = (p[:, AUSGAENGE.index(ausgang)] for ausgang in ["H", "D", "A"])
    return np.column_stack([np.log(heim / remis), np.log(auswaerts / remis)])


def formwerte(bisher, team):
    """
    Form eines Teams aus seinen letzten 10 Spielen in der Tabelle bisher:
    Tordifferenz und Differenz der Schuesse aufs Tor, jeweils pro Spiel.

    Warum Schuesse aufs Tor? Tore sind selten und stark vom Zufall gepraegt.
    Schuesse aufs Tor gibt es oefter, sie koennten also frueher zeigen, ob ein
    Team gerade gut spielt. Das Poisson-Modell kennt sie nicht.

    Geteilt wird immer durch 10, auch wenn das Team weniger Spiele hat. Fehlende
    Spiele zaehlen damit als 0: Nach einem einzigen 5:0 hat ein Aufsteiger die
    Form 0.5 und nicht 5.

    Bekannte Schwaeche: 0 ist der Liga-Durchschnitt, Aufsteiger sind aber meist
    schwaecher. In ihren ersten 10 Spielen sieht ihre Form deshalb etwas zu gut
    aus. Das bleibt bewusst so einfach, weil der Ersatzwert fuer Aufsteiger schon
    in den Poisson-Merkmalen steckt.
    """
    spielt_mit = (bisher["HomeTeam"] == team) | (bisher["AwayTeam"] == team)
    # Die Tabelle ist nach Datum sortiert, tail() liefert also die neuesten.
    letzte = bisher[spielt_mit].tail(FORM_SPIELE)

    # Die CSV zaehlt aus Sicht des Heimteams. War das Team auswaerts, muss das
    # Vorzeichen umgedreht werden: Ein 0:2 ist fuer das Auswaertsteam +2.
    # skipna=False, weil pandas fehlende Werte beim Summieren sonst ueberspringt.
    # Eine fehlende Schusszahl wuerde dann unbemerkt als 0 zaehlen.
    vorzeichen = np.where(letzte["HomeTeam"] == team, 1, -1)
    tore = (vorzeichen * (letzte["FTHG"] - letzte["FTAG"])).sum(skipna=False)
    schuesse = (vorzeichen * (letzte["HST"] - letzte["AST"])).sum(skipna=False)
    return np.array([tore, schuesse]) / FORM_SPIELE


def form_merkmale(alle_spiele, saison):
    """
    Formwerte des Heimteams minus Formwerte des Auswaertsteams, fuer jedes Spiel
    einer Saison.

    Warum die Differenz? Fuer den Ausgang zaehlt, wer von beiden besser in Form
    ist. Ausserdem bleibt es so bei zwei Merkmalen statt vier, und das Modell hat
    bei nur 380 Trainingsspielen weniger Gelegenheit, Zufall zu lernen.
    """
    # formwerte() verlaesst sich darauf, dass die neuesten Spiele unten stehen.
    assert alle_spiele["datum"].is_monotonic_increasing, "Spiele sind nicht nach Datum sortiert!"

    testspiele = alle_spiele[alle_spiele["saison"] == saison]

    zeilen = []
    vorhergesagte_spiele = []
    for datum, spiele_heute in testspiele.groupby("datum"):
        # Fenster "A" = laufende und vorige Saison, strikt vor dem Datum. Aeltere
        # Spiele sagen nichts ueber die aktuelle Form. Ohne diese Grenze haette
        # ein Rueckkehrer wie Leeds eine "Form" aus Spielen von vor zwei Jahren.
        bisher = trainingsspiele(alle_spiele, datum, saison, "A")
        assert bisher["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

        for heim, auswaerts in zip(spiele_heute["HomeTeam"], spiele_heute["AwayTeam"]):
            zeilen.append(formwerte(bisher, heim) - formwerte(bisher, auswaerts))
        vorhergesagte_spiele.extend(spiele_heute.index)

    assert vorhergesagte_spiele == list(testspiele.index), "Reihenfolge der Spiele stimmt nicht!"
    return np.array(zeilen)


def berechne_merkmale(alle_spiele, saison):
    """
    Alle vier Merkmale fuer jedes Spiel einer Saison, als Tabelle mit denselben
    Zeilennummern wie alle_spiele. Beide Teile benutzen nur Spiele strikt vor dem
    Datum des jeweiligen Spiels.
    """
    p = zeitgewichtete_vorhersagen(alle_spiele, saison, HALBWERTSZEIT)
    werte = np.hstack([poisson_merkmale(p), form_merkmale(alle_spiele, saison)])
    # Faengt fehlende Schusszahlen und ln(0) ab. Beides soll hier auffallen und
    # nicht erst als unverstaendliche Meldung aus scikit-learn.
    assert np.isfinite(werte).all(), f"Fehlende oder unendliche Merkmale in {saison}"

    index = alle_spiele.index[alle_spiele["saison"] == saison]
    return pd.DataFrame(werte, columns=POISSON_MERKMALE + FORM_MERKMALE, index=index)


# ---------------------------------------------------------------------------
# 2. Modell
# ---------------------------------------------------------------------------

def trainingssaisons(saison):
    """
    Alle Saisons ab 2022/23, die VOR der uebergebenen liegen.

    Warum nicht ab 2021/22? Das ist die erste geladene Saison. Ihr fehlt die
    Vorsaison, aus der Poisson-Staerken und Form am Saisonanfang kommen. Sie
    liefert deshalb nur Vorgeschichte fuer 2022/23.
    """
    return ALLE_SAISONS[1:ALLE_SAISONS.index(saison)]


def trainiere_regression(alle_spiele, merkmale, saison, gruppe, alpha):
    """
    Trainiert die Regression fuer eine Saison, nur auf den Saisons davor.

    merkmale: Dictionary Saison -> Tabelle aus berechne_merkmale()

    Warum StandardScaler? Er bringt jedes Merkmal auf Mittelwert 0 und
    Standardabweichung 1. Die Regularisierung bestraft grosse Koeffizienten. Ohne
    gleiche Skala hinge die Strafe davon ab, in welcher Einheit ein Merkmal
    gemessen ist. In der Pipeline lernt er Mittelwert und Standardabweichung nur
    aus den Trainingsspielen, also ohne Wissen ueber die vorhergesagte Saison.
    """
    training = pd.concat([merkmale[s] for s in trainingssaisons(saison)])
    ausgaenge = alle_spiele.loc[training.index, "FTR"]

    modell = make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha))
    modell.fit(training[MERKMALSGRUPPEN[gruppe]], ausgaenge)
    return modell


def projekt_reihenfolge(modell):
    """
    Positionen, mit denen sich Werte von scikit-learn in die Reihenfolge
    AUSGAENGE (H, D, A) bringen lassen.

    Die Falle: scikit-learn sortiert die Klassen alphabetisch, also A, D, H. Ohne
    Umsortieren waeren Heimsieg und Auswaertssieg vertauscht, und zwar ohne
    Fehlermeldung. Die Reihenfolge wird in classes_ nachgesehen statt mit festen
    Zahlen eingetragen, damit sie auch dann stimmt, wenn sie sich aendert.
    """
    klassen = list(modell.classes_)
    return [klassen.index(ausgang) for ausgang in AUSGAENGE]


def regression_vorhersagen(modell, merkmale_saison, gruppe):
    """Wahrscheinlichkeiten in der Reihenfolge H, D, A, eine Zeile pro Spiel."""
    p = modell.predict_proba(merkmale_saison[MERKMALSGRUPPEN[gruppe]])
    return p[:, projekt_reihenfolge(modell)]


def waehle_kombination(alle_spiele):
    """
    Auswahl: die Kombination aus Merkmalsgruppe und alpha mit dem niedrigsten
    Log-Loss auf 2023/24.

    Wie in waehle_halbwertszeit() werden die spaeteren Saisons vorher aus der
    Tabelle ENTFERNT. Sie koennen die Wahl also gar nicht beeinflussen.

    Gibt (gruppe, alpha) und ein Dictionary mit allen Ergebnissen zurueck.
    """
    pruefe_saisons(alle_spiele)

    bis_auswahl = BACKTEST_SAISONS[:BACKTEST_SAISONS.index(VALIDIERUNGSSAISON) + 1]
    sichtbar = alle_spiele[alle_spiele["saison"].isin(bis_auswahl)]
    assert not sichtbar["saison"].isin(VERGLEICHSSAISONS).any(), "Vergleichssaison in der Auswahl!"

    merkmale = {saison: berechne_merkmale(sichtbar, saison)
                for saison in trainingssaisons(VALIDIERUNGSSAISON) + [VALIDIERUNGSSAISON]}

    ergebnis = {}
    for gruppe in MERKMALSGRUPPEN:
        for alpha in ALPHAS:
            modell = trainiere_regression(sichtbar, merkmale, VALIDIERUNGSSAISON, gruppe, alpha)
            p = regression_vorhersagen(modell, merkmale[VALIDIERUNGSSAISON], gruppe)
            ergebnis[gruppe, alpha] = log_loss_mit_quoten(sichtbar, VALIDIERUNGSSAISON, p)

    beste = min(ergebnis, key=ergebnis.get)
    return beste, ergebnis


# ---------------------------------------------------------------------------
# 3. Ausgabe
# ---------------------------------------------------------------------------

HINWEIS_TESTSAISON = (
    "2024/25 und 2025/26 sind schon aus frueheren Backtests bekannt. Dieser Vergleich ist "
    "deshalb kein unberuehrter Test. Der echte Test mit der Saison 2026/27 kommt noch, sie "
    "wurde hier weder geladen noch ausgewertet.")

LESEHILFE_KOEFFIZIENTEN = (
    "Lesart: Steigt ein Merkmal um eine Standardabweichung (aus den Trainingsspielen) und "
    "bleiben die anderen gleich, aendert sich ln(p_H / p_D) um den Wert in Zeile H minus den "
    "Wert in Zeile D (fuer A genauso). Ein positiver Unterschied macht den Ausgang "
    "also im Verhaeltnis zum Remis wahrscheinlicher.")


def auswahl_als_zeilen(auswahl, beste):
    """Log-Loss aller zehn Kombinationen, fuer Konsole und Markdown gleich."""
    zeilen = []
    for (gruppe, alpha), wert in auswahl.items():
        markierung = "  <- gewaehlt" if (gruppe, alpha) == beste else ""
        zeilen.append(f"{gruppe:<14} alpha = {alpha:>6}: {wert:.4f}{markierung}")
    return zeilen


def koeffizienten_als_zeilen(modell, gruppe):
    """
    Kopfzeile und je eine Zeile fuer H, D und A mit den Koeffizienten. Auch coef_
    hat die Klassen in alphabetischer Reihenfolge und muss umsortiert werden.
    """
    koeffizienten = modell[-1].coef_[projekt_reihenfolge(modell)]
    zeilen = [["Ausgang"] + MERKMALSGRUPPEN[gruppe]]
    for ausgang, werte in zip(AUSGAENGE, koeffizienten):
        zeilen.append([ausgang] + [f"{wert:+.3f}" for wert in werte])
    return zeilen


def schreibe_markdown(pfad, auswahl_zeilen, poisson_auswahl, gewaehlt, spiele_texte, zeilen,
                      unsicherheit_texte, koeffizienten):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    md = ["# Logistische Regression gegen Poisson-Modell", ""]
    md.append("Frage: Sagt eine logistische Regression besser vorher als das Poisson-Modell, "
              "wenn sie zusaetzlich Form und Schuesse aufs Tor kennt?")
    md.append("")
    md.append(f"**Wichtig:** {HINWEIS_TESTSAISON}")
    md.append("")
    md.append("Merkmale, alle nur aus Spielen strikt vor dem Datum:")
    md.append("")
    md.append(f"- **Poisson:** ln(p_H/p_D) und ln(p_A/p_D) aus dem zeitgewichteten "
              f"Poisson-Modell (H = {HALBWERTSZEIT} Tage)")
    md.append(f"- **Form:** Tordifferenz und Differenz der Schuesse aufs Tor aus den letzten "
              f"{FORM_SPIELE} Spielen (laufende und vorige Saison), geteilt durch {FORM_SPIELE}, "
              "Heimteam minus Auswaertsteam")
    md.append("")
    md.append(f"## 1. Auswahl (Training 2022/23, Log-Loss auf {saison_name(VALIDIERUNGSSAISON)})")
    md.append("")
    md.append("```")
    md.extend(auswahl_zeilen)
    md.append("```")
    md.append("")
    md.append(f"Zum Vergleich, {POISSON} auf denselben Spielen: {poisson_auswahl:.4f}. "
              "Dieser Wert ist etwas geschoent, weil H auf derselben Saison gewaehlt wurde.")
    md.append("")
    md.append(f"## 2. Vergleich mit {gewaehlt}")
    md.append("")
    for text in spiele_texte:
        md.append(f"- {text}")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("**Log-Loss-Differenz pro Spiel** auf beiden Vergleichssaisons, Mittelwert +/- 1,96 "
              "Standardfehler. Negativ = Regression besser. Grobe Faustregel, kein formaler Test.")
    md.append("")
    for text in unsicherheit_texte:
        md.append(f"- {text}")
    md.append("")
    md.append(f"## 3. Koeffizienten des Modells fuer {saison_name(VERGLEICHSSAISONS[-1])}")
    md.append("")
    md.append("| " + " | ".join(koeffizienten[0]) + " |")
    md.append("|---" + "|---:" * (len(koeffizienten[0]) - 1) + "|")
    for zeile in koeffizienten[1:]:
        md.append("| " + " | ".join(zeile) + " |")
    md.append("")
    md.append(LESEHILFE_KOEFFIZIENTEN)
    md.append("")
    md.append("Erzeugt mit `python3 lade_daten.py` und `python3 ml_modell.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Schon vor dem Laden pruefen: 2026/27 soll nicht einmal eingelesen werden.
    assert UNBERUEHRTE_SAISON not in BACKTEST_SAISONS, "2026/27 ist die unberuehrte Testsaison!"
    alle_spiele, _ = lade_saisons(BACKTEST_SAISONS)
    pruefe_saisons(alle_spiele)

    # --- Schritt 1: Kombination auswaehlen. Ab hier steht sie fest. ---
    beste, auswahl = waehle_kombination(alle_spiele)
    gruppe, alpha = beste
    gewaehlt = f"{gruppe}, alpha = {alpha}"
    auswahl_zeilen = auswahl_als_zeilen(auswahl, beste)

    # Das unveraenderte Poisson-Modell auf derselben Saison, nur zur Einordnung.
    poisson_auswahl = log_loss_mit_quoten(
        alle_spiele, VALIDIERUNGSSAISON,
        zeitgewichtete_vorhersagen(alle_spiele, VALIDIERUNGSSAISON, HALBWERTSZEIT))

    print(f"1. Auswahl (Training 2022/23, Log-Loss auf {saison_name(VALIDIERUNGSSAISON)})")
    print("=" * 72)
    for zeile in auswahl_zeilen:
        print(zeile)
    print(f"Zum Vergleich, {POISSON}: {poisson_auswahl:.4f}")
    print()

    # --- Schritt 2: die gewaehlte Kombination einmal vergleichen. ---
    merkmale = {saison: berechne_merkmale(alle_spiele, saison) for saison in BACKTEST_SAISONS[1:]}

    zeilen = []
    spiele_texte = []
    alle_wahr = []
    alle_vorhersagen = {name: [] for name in MODELLE}

    for saison in VERGLEICHSSAISONS:
        # Basislinie und Pinnacle kommen unveraendert aus backtest_saisons.py.
        testspiele, vorhersagen, _ = walk_forward_saison(alle_spiele, saison)
        vorhersagen[POISSON] = zeitgewichtete_vorhersagen(alle_spiele, saison, HALBWERTSZEIT)

        modell = trainiere_regression(alle_spiele, merkmale, saison, gruppe, alpha)
        vorhersagen[REGRESSION] = regression_vorhersagen(modell, merkmale[saison], gruppe)

        wahr, gefiltert, ausgelassen = nur_spiele_mit_quoten(testspiele, vorhersagen, MODELLE)
        zeilen.extend(tabellenzeilen(saison_name(saison), wahr, gefiltert, MODELLE))
        spiele_texte.append(
            f"{saison_name(saison)}: Training "
            f"{', '.join(saison_name(s) for s in trainingssaisons(saison))}; {len(wahr)} Spiele "
            f"bewertet, {ausgelassen} ohne Pinnacle-Quoten ausgelassen")

        alle_wahr.append(wahr)
        for name in MODELLE:
            alle_vorhersagen[name].append(gefiltert[name])

    # Nach der Schleife ist modell das Modell der letzten Saison, also 2025/26.
    koeffizienten = koeffizienten_als_zeilen(modell, gruppe)

    gesamt_wahr = np.concatenate(alle_wahr)
    gesamt = {name: np.concatenate(alle_vorhersagen[name]) for name in MODELLE}
    zeilen.extend(tabellenzeilen("Gesamt", gesamt_wahr, gesamt, MODELLE))

    unsicherheit_texte = []
    for gegner, kurzname in [(POISSON, "Poisson zeitgewichtet"), (PINNACLE, "Pinnacle")]:
        mittel, bereich = differenz_mit_unsicherheit(gesamt[REGRESSION], gesamt[gegner],
                                                     gesamt_wahr)
        unsicherheit_texte.append(
            unsicherheits_text(f"Regression minus {kurzname}", mittel, bereich))

    print(f"2. Vergleich mit {gewaehlt}")
    print("=" * 72)
    print(HINWEIS_TESTSAISON)
    print()
    for text in spiele_texte:
        print(text)
    print()
    drucke_tabelle(zeilen)
    print()
    print("Log-Loss-Differenz pro Spiel, beide Saisons, Mittelwert +/- 1,96 Standardfehler")
    print("(negativ = Regression besser; grobe Faustregel, kein formaler Test):")
    for text in unsicherheit_texte:
        print(f"  {text}")
    print()

    print(f"3. Koeffizienten des Modells fuer {saison_name(VERGLEICHSSAISONS[-1])}")
    print("=" * 72)
    for zeile in koeffizienten:
        print(f"{zeile[0]:<9}" + "".join(f"{wert:>16}" for wert in zeile[1:]))
    print(LESEHILFE_KOEFFIZIENTEN)

    schreibe_markdown(ERGEBNIS_PFAD, auswahl_zeilen, poisson_auswahl, gewaehlt, spiele_texte,
                      zeilen, unsicherheit_texte, koeffizienten)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
