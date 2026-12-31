# zeitgewichtung.py
# Hilft es, wenn neuere Spiele staerker zaehlen als aeltere?
#
# backtest_saisons.py vergleicht zwei harte Fenster: A (aktuelle + Vorsaison)
# und B (alles ab 2021/22). Beide behandeln jedes Spiel im Fenster gleich. Hier
# wird die gleitende Variante getestet: Alle bisherigen Spiele zaehlen, aber je
# aelter ein Spiel ist, desto weniger.
#
# Das Gewicht eines Trainingsspiels haengt von der Halbwertszeit H (in Tagen) ab:
#
#     gewicht = 0.5 ** (tage_vor_dem_vorhersagedatum / H)
#
# Warum eine Halbwertszeit und kein Zerfallsparameter? Ueblich ist auch
# exp(-x * tage), mathematisch dasselbe mit x = ln(2) / H. Aber unter
# "x = 0.0039" kann sich niemand etwas vorstellen, unter "ein Spiel von vor 180
# Tagen zaehlt halb so viel wie eines von heute" schon. Man sieht sofort, ob ein
# Wert fuer Fussball vernuenftig ist, und kann ihn im Gespraech erklaeren.
#
# Vorgehen, damit die Wahl von H fair ist:
#   1. Die Kandidaten fuer H stehen vorher fest (HALBWERTSZEITEN).
#   2. Validierung: H wird NUR auf der Saison 2023/24 ausgewaehlt.
#   3. Test: Bewertet wird das gewaehlte H auf 2024/25 und 2025/26.
# Wuerde man H auf den Testsaisons aussuchen, gewaenne automatisch der Wert, der
# zufaellig zu genau diesen Spielen passt, und das Ergebnis waere geschoent.
#
# Warum eine eigene Datei? backtest_saisons.py beantwortet eine andere Frage
# (welches Fenster?) und soll dieselbe Ausgabe behalten. Hier wird nur
# importiert, was dort und in evaluate.py schon existiert.
#
# Start im Projektordner:  python3 zeitgewichtung.py

import os

import numpy as np

import model
from backtest_saisons import (
    BASISLINIE,
    PINNACLE,
    POISSON_A,
    POISSON_B,
    SAISONS,
    SHRINKAGE_K,
    auf_und_absteiger,
    berechne_staerken_gewichtet,
    drucke_tabelle,
    ergaenze_aufsteiger,
    hat_quoten,
    lade_alle_saisons,
    markdown_tabelle,
    nur_spiele_mit_quoten,
    saison_name,
    tabellenzeilen,
    trainingsspiele,
    unsicherheits_text,
    walk_forward_saison,
)
from evaluate import (
    differenz_mit_unsicherheit,
    ins_modellformat,
    log_loss,
    poisson_fuer_spiele,
    tatsaechliche_ausgaenge,
)

ERGEBNIS_PFAD = "results/zeitgewichtung.md"

# Kandidaten in Tagen, VOR dem ersten Lauf festgelegt: von etwa zwei Monaten
# (fast nur aktuelle Form) bis anderthalb Jahre (fast wie Fenster B).
HALBWERTSZEITEN = [60, 120, 180, 270, 365, 540]

VALIDIERUNGSSAISON = "2324"
TESTSAISONS = ["2425", "2526"]


# ---------------------------------------------------------------------------
# 1. Gewichte und Pflicht-Check
# ---------------------------------------------------------------------------

def berechne_gewichte(training, datum, halbwertszeit):
    """
    Gewicht pro Trainingsspiel, abhaengig vom Abstand zum Vorhersagedatum.

    Beispiel mit H = 180: gestern -> fast 1, vor 180 Tagen -> 0.5,
    vor 360 Tagen -> 0.25, vor 720 Tagen -> 0.06.
    """
    tage_her = (datum - training["datum"]).dt.days

    # Zweiter Schutz gegen ein Datenleck: Jedes Spiel muss mindestens einen Tag
    # her sein. Ein Spiel aus der Zukunft bekaeme sogar ein Gewicht ueber 1.
    assert tage_her.min() >= 1, f"Datenleck am {datum:%d.%m.%Y}!"

    return 0.5 ** (tage_her / halbwertszeit)


def pruefe_gewichtete_staerken(alle_spiele):
    """
    Pflicht-Check beim Start: Mit allen Gewichten = 1 muss die gewichtete
    Funktion EXAKT dasselbe liefern wie model.berechne_staerken().

    Warum? berechne_staerken_gewichtet() rechnet model.py mit anderem Code nach.
    Steckte dort ein Fehler, saehe er in der Tabelle wie ein Effekt der
    Zeitgewichtung aus. Geprueft wird mit unterschiedlich viel Vorgeschichte
    (1 Saison, 2 Saisons, ... alle).
    """
    for anzahl in range(1, len(SAISONS) + 1):
        spiele = alle_spiele[alle_spiele["saison"].isin(SAISONS[:anzahl])]
        spiele = ins_modellformat(spiele)

        # Gleiche Zeilennummern wie die Spiele, ueberall der Wert 1.0.
        gewichte_eins = spiele["heimtore"] * 0 + 1.0

        gewichtet = berechne_staerken_gewichtet(spiele, gewichte_eins)
        original = model.berechne_staerken(spiele)
        # == vergleicht die kompletten Dictionaries, also jeden einzelnen Wert.
        assert gewichtet == original, f"Abweichung von model.py bei {anzahl} Saison(s)"

    print(f"Pflicht-Check: Gewichte = 1 liefert exakt model.berechne_staerken() "
          f"({len(SAISONS)} Datenstaende geprueft).")


# ---------------------------------------------------------------------------
# 2. Walk-Forward mit Zeitgewichten
# ---------------------------------------------------------------------------

def zeitgewichtete_vorhersagen(alle_spiele, saison, halbwertszeit):
    """
    Sagt alle Spiele einer Saison mit zeitgewichteten Staerken vorher.
    Aufbau wie walk_forward_saison() in backtest_saisons.py, inklusive der
    beiden asserts gegen Datenleck und falsche Reihenfolge.
    """
    testspiele = alle_spiele[alle_spiele["saison"] == saison]
    aufsteiger, absteiger = auf_und_absteiger(alle_spiele, saison)

    zeilen = []
    vorhergesagte_spiele = []

    for datum, spiele_heute in testspiele.groupby("datum"):
        # Fenster "B" = alle Spiele strikt vor dem Datum. Ein hartes Fenster ist
        # nicht noetig, alte Spiele verlieren durch ihr Gewicht an Einfluss.
        training = trainingsspiele(alle_spiele, datum, saison, "B")
        assert training["datum"].max() < datum, f"Datenleck am {datum:%d.%m.%Y}!"

        # Pro Datum neu: Mit jedem Tag werden alle alten Spiele etwas leichter.
        gewichte = berechne_gewichte(training, datum, halbwertszeit)
        modell_heute = berechne_staerken_gewichtet(ins_modellformat(training), gewichte)

        # Shrinkage wie bisher (K = 10), aber n ist die Summe der Gewichte.
        # Begruendung steht in ergaenze_aufsteiger().
        ergaenze_aufsteiger(modell_heute, training, aufsteiger, absteiger,
                            spiele_heute, gewichte)

        zeilen.extend(poisson_fuer_spiele(modell_heute, spiele_heute))
        vorhergesagte_spiele.extend(spiele_heute.index)

    assert vorhergesagte_spiele == list(testspiele.index), "Reihenfolge der Spiele stimmt nicht!"
    return np.array(zeilen)


def log_loss_mit_quoten(alle_spiele, saison, p):
    """
    Log-Loss nur auf Spielen mit Pinnacle-Quoten, damit alle Tabellen in dieser
    Datei auf denselben Spielen beruhen.
    """
    spiele = alle_spiele[alle_spiele["saison"] == saison]
    maske = hat_quoten(spiele)
    return log_loss(p[maske], tatsaechliche_ausgaenge(spiele)[maske])


def waehle_halbwertszeit(alle_spiele):
    """
    Validierung: das H mit dem niedrigsten Log-Loss auf 2023/24.

    Die Testsaisons werden hier vorher aus der Tabelle ENTFERNT. Dass sie die
    Wahl nicht beeinflussen, ist damit nicht nur eine Absicht, sondern gar nicht
    anders moeglich: Diese Funktion bekommt sie nie zu sehen.
    """
    bis_validierung = SAISONS[:SAISONS.index(VALIDIERUNGSSAISON) + 1]
    sichtbar = alle_spiele[alle_spiele["saison"].isin(bis_validierung)]
    assert not sichtbar["saison"].isin(TESTSAISONS).any(), "Testsaison in der Validierung!"

    ergebnis = {}
    for h in HALBWERTSZEITEN:
        p = zeitgewichtete_vorhersagen(sichtbar, VALIDIERUNGSSAISON, h)
        ergebnis[h] = log_loss_mit_quoten(sichtbar, VALIDIERUNGSSAISON, p)

    # min(..., key=...) sucht das H, dessen Log-Loss am kleinsten ist.
    bestes_h = min(ergebnis, key=ergebnis.get)
    return bestes_h, ergebnis


# ---------------------------------------------------------------------------
# 3. Ausgabe
# ---------------------------------------------------------------------------

def validierung_als_zeilen(validierung, bestes_h):
    """Log-Loss pro H auf der Validierungssaison, fuer Konsole und Markdown."""
    zeilen = []
    for h in HALBWERTSZEITEN:
        markierung = "  <- gewaehlt" if h == bestes_h else ""
        zeilen.append(f"H = {h:>3} Tage: {validierung[h]:.4f}{markierung}")
    return zeilen


def schreibe_markdown(pfad, bestes_h, validierung_zeilen, zeilen, unsicherheit_texte,
                      info_kopf, info_zeilen, spiele_texte):
    os.makedirs(os.path.dirname(pfad), exist_ok=True)

    md = ["# Zeitgewichtung: Sollen neuere Spiele staerker zaehlen?", ""]
    md.append("Gewicht eines Trainingsspiels: `0.5 ** (tage_vor_dem_vorhersagedatum / H)`. "
              "Ein Spiel, das H Tage zurueckliegt, zaehlt halb so viel. Benutzt werden alle "
              "Spiele ab 2021/22 strikt vor dem Vorhersagedatum (Walk-Forward).")
    md.append("")
    md.append(f"Aufsteiger: Shrinkage mit k = {SHRINKAGE_K} wie in `backtest_saisons.py`, "
              "aber n ist die Summe der Gewichte des Teams statt der Anzahl Spiele.")
    md.append("")
    md.append(f"## 1. Auswahl von H (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    md.append("")
    for zeile in validierung_zeilen:
        md.append(f"- {zeile}")
    md.append("")
    md.append(f"## 2. Test mit H = {bestes_h} Tage")
    md.append("")
    for text in spiele_texte:
        md.append(f"- {text}")
    md.append("")
    md.extend(markdown_tabelle(zeilen))
    md.append("")
    md.append("**Log-Loss-Differenz pro Spiel** auf den Testsaisons, Mittelwert +/- 1,96 "
              "Standardfehler. Negativ = Zeitgewichtung besser. Grobe Faustregel, kein "
              "formaler Test.")
    md.append("")
    for text in unsicherheit_texte:
        md.append(f"- {text}")
    md.append("")
    md.append("## 3. Alle H fuer alle Saisons (Log-Loss)")
    md.append("")
    md.append("**Nur zur Information, nicht zur Auswahl benutzt.**")
    md.append("")
    md.append("| " + " | ".join(info_kopf) + " |")
    md.append("|" + "---:|" * len(info_kopf))
    for zeile in info_zeilen:
        md.append("| " + " | ".join(zeile) + " |")
    md.append("")
    md.append("Erzeugt mit `python3 lade_daten.py` und `python3 zeitgewichtung.py`.")

    with open(pfad, "w", encoding="utf-8") as datei:
        datei.write("\n".join(md) + "\n")


# ---------------------------------------------------------------------------
# Programmablauf
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    alle_spiele, _ = lade_alle_saisons()
    pruefe_gewichtete_staerken(alle_spiele)
    print()

    # --- Schritt 1: H auswaehlen. Ab hier steht es fest. ---
    bestes_h, validierung = waehle_halbwertszeit(alle_spiele)
    validierung_zeilen = validierung_als_zeilen(validierung, bestes_h)

    print(f"1. Auswahl von H (nur {saison_name(VALIDIERUNGSSAISON)}, Log-Loss)")
    print("=" * 72)
    for zeile in validierung_zeilen:
        print(zeile)
    print()

    # --- Schritt 2: das gewaehlte H auf den Testsaisons bewerten. ---
    zeitgewichtet = f"Poisson zeitgewichtet (H = {bestes_h})"
    modelle = [BASISLINIE, POISSON_A, POISSON_B, zeitgewichtet, PINNACLE]

    zeilen = []
    spiele_texte = []
    alle_wahr = []
    alle_vorhersagen = {name: [] for name in modelle}

    for saison in TESTSAISONS:
        # Basislinie, A, B und Pinnacle kommen unveraendert aus backtest_saisons.py.
        testspiele, vorhersagen, _ = walk_forward_saison(alle_spiele, saison)
        vorhersagen[zeitgewichtet] = zeitgewichtete_vorhersagen(alle_spiele, saison, bestes_h)

        wahr, gefiltert, ausgelassen = nur_spiele_mit_quoten(testspiele, vorhersagen, modelle)
        zeilen.extend(tabellenzeilen(saison_name(saison), wahr, gefiltert, modelle))
        spiele_texte.append(f"{saison_name(saison)}: {len(wahr)} Spiele bewertet, "
                            f"{ausgelassen} ohne Pinnacle-Quoten ausgelassen")

        alle_wahr.append(wahr)
        for name in modelle:
            alle_vorhersagen[name].append(gefiltert[name])

    gesamt_wahr = np.concatenate(alle_wahr)
    gesamt = {name: np.concatenate(alle_vorhersagen[name]) for name in modelle}
    zeilen.extend(tabellenzeilen("Gesamt", gesamt_wahr, gesamt, modelle))

    unsicherheit_texte = []
    for gegner, kurzname in [(POISSON_A, "Poisson A"), (POISSON_B, "Poisson B"),
                             (PINNACLE, "Pinnacle")]:
        mittel, bereich = differenz_mit_unsicherheit(gesamt[zeitgewichtet], gesamt[gegner],
                                                     gesamt_wahr)
        unsicherheit_texte.append(
            unsicherheits_text(f"Zeitgewichtet minus {kurzname}", mittel, bereich))

    print(f"2. Test mit H = {bestes_h} Tage")
    print("=" * 72)
    for text in spiele_texte:
        print(text)
    print()
    drucke_tabelle(zeilen)
    print()
    print("Log-Loss-Differenz pro Spiel, beide Testsaisons, Mittelwert +/- 1,96 Standardfehler")
    print("(negativ = Zeitgewichtung besser; grobe Faustregel, kein formaler Test):")
    for text in unsicherheit_texte:
        print(f"  {text}")
    print()

    # --- Schritt 3: alle H fuer alle Saisons, nur zur Transparenz. ---
    # Steht bewusst am Ende: Zu diesem Zeitpunkt ist H gewaehlt und der Test
    # gelaufen, diese Zahlen koennen nichts mehr beeinflussen.
    info_kopf = ["H", f"{saison_name(VALIDIERUNGSSAISON)} (Validierung)"]
    info_kopf += [saison_name(saison) for saison in TESTSAISONS]
    info_zeilen = []
    for h in HALBWERTSZEITEN:
        werte = [validierung[h]]
        for saison in TESTSAISONS:
            p = zeitgewichtete_vorhersagen(alle_spiele, saison, h)
            werte.append(log_loss_mit_quoten(alle_spiele, saison, p))
        info_zeilen.append([str(h)] + [f"{wert:.4f}" for wert in werte])

    print("3. Alle H fuer alle Saisons, Log-Loss")
    print("   NUR ZUR INFORMATION, NICHT ZUR AUSWAHL BENUTZT")
    print("=" * 72)
    print(f"{info_kopf[0]:>5}" + "".join(f"{titel:>24}" for titel in info_kopf[1:]))
    for zeile in info_zeilen:
        print(f"{zeile[0]:>5}" + "".join(f"{wert:>24}" for wert in zeile[1:]))

    schreibe_markdown(ERGEBNIS_PFAD, bestes_h, validierung_zeilen, zeilen, unsicherheit_texte,
                      info_kopf, info_zeilen, spiele_texte)
    print()
    print(f"Gespeichert in {ERGEBNIS_PFAD}")
