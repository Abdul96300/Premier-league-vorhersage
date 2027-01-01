# Tests fuer simulation.py und die Seite /saison.
# Kleine Ligen mit wenigen Teams, damit man alles von Hand nachrechnen kann.

import numpy as np
import pandas as pd
import pytest

import app
import model
import simulation


def spiele(*zeilen):
    return pd.DataFrame(zeilen, columns=["heim", "auswaerts", "heimtore", "auswaertstore"])


def modell_mit(**staerken):
    """Modell mit frei gewaehlten Staerken: Team=(angriff, abwehr)."""
    return {
        "liga_heim_schnitt": 1.5,
        "liga_auswaerts_schnitt": 1.2,
        "staerken": {team: {"angriff": angriff, "abwehr": abwehr}
                     for team, (angriff, abwehr) in staerken.items()},
    }


def test_aktuelle_tabelle():
    tabelle = simulation.aktuelle_tabelle(spiele(("A", "B", 2, 0), ("B", "C", 1, 1)), ["A", "B", "C"])
    assert tabelle["A"] == {"spiele": 1, "punkte": 3, "tore": 2, "gegentore": 0}
    assert tabelle["B"] == {"spiele": 2, "punkte": 1, "tore": 1, "gegentore": 3}
    assert tabelle["C"] == {"spiele": 1, "punkte": 1, "tore": 1, "gegentore": 1}


def test_restliche_spiele():
    # Bei drei Teams gibt es 3 * 2 = 6 Paarungen. Das Rueckspiel B gegen A fehlt noch.
    rest = simulation.restliche_spiele(spiele(("A", "B", 2, 0), ("B", "C", 1, 1)), ["A", "B", "C"])
    assert sorted(rest) == [("A", "C"), ("B", "A"), ("C", "A"), ("C", "B")]


def test_doppelte_paarung_bricht_ab():
    with pytest.raises(ValueError, match="doppelt"):
        simulation.restliche_spiele(spiele(("A", "B", 2, 0), ("A", "B", 1, 0)), ["A", "B"])


@pytest.mark.parametrize("punkte, differenz, tore, zufall, erwartet", [
    ([5, 9, 7], [0, 0, 0], [0, 0, 0], [0, 0, 0], [3, 1, 2]),     # Punkte
    ([9, 9, 7], [1, 4, 8], [9, 1, 9], [0, 0, 0], [2, 1, 3]),     # dann Tordifferenz
    ([9, 9, 9], [4, 4, 4], [5, 6, 7], [0, 0, 0], [3, 2, 1]),     # dann Tore
    ([9, 9, 9], [4, 4, 4], [5, 5, 5], [.2, .9, .1], [2, 3, 1]),  # dann das Los
])
def test_plaetze(punkte, differenz, tore, zufall, erwartet):
    eingaben = [np.array([werte]) for werte in (punkte, differenz, tore, zufall)]
    assert simulation.plaetze(*eingaben).tolist() == [erwartet]


def test_simulation_trifft_das_modell():
    """
    Nur noch ein Spiel ist offen. Die Punkte am Ende muessen dann zu den
    Wahrscheinlichkeiten aus model.vorhersage() passen: 3 * P(Sieg) + P(Remis).
    So faellt auf, wenn die Simulation Heim und Auswaerts vertauscht oder andere
    Tore zieht als die App.
    """
    modell = modell_mit(A=(1.3, 0.9), B=(0.8, 1.1))
    ergebnis = simulation.simuliere_saison(
        modell, spiele(("B", "A", 1, 0)), ["A", "B"], anzahl=200_000)
    punkte = {zeile["team"]: zeile["punkte_am_ende"] for zeile in ergebnis}

    p = model.vorhersage(modell, "A", "B")
    assert punkte["A"] == pytest.approx(3 * p["p_heimsieg"] + p["p_remis"], abs=0.02)
    assert punkte["B"] == pytest.approx(3 + 3 * p["p_auswaertssieg"] + p["p_remis"], abs=0.02)


def test_fertige_saison_ist_sicher():
    alle = spiele(("A", "B", 3, 0), ("B", "A", 0, 1))
    ergebnis = simulation.simuliere_saison(modell_mit(A=(1, 1), B=(1, 1)), alle, ["A", "B"], anzahl=10)
    assert [(z["team"], z["punkte_am_ende"], z["p_titel"]) for z in ergebnis] == [("A", 6, 1), ("B", 0, 0)]


def test_oben_und_unten_in_einer_fertigen_liga():
    """
    Acht Teams, das staerkere (weiter vorn im Alphabet) gewinnt immer 1:0. Der
    Endstand ist also A, B, C, ... Nur A und B sind punktgleich: Sie gewinnen je
    ihr Heimspiel, B aber hoeher. B muss deshalb Meister sein.
    """
    teams = list("ABCDEFGH")
    zeilen = [(heim, auswaerts, int(heim < auswaerts), int(heim > auswaerts))
              for heim in teams for auswaerts in teams
              if heim != auswaerts and {heim, auswaerts} != {"A", "B"}]
    alle = spiele(*zeilen, ("A", "B", 1, 0), ("B", "A", 3, 0))

    ergebnis = simulation.simuliere_saison(
        modell_mit(**{team: (1, 1) for team in teams}), alle, teams, anzahl=10)
    assert [zeile["team"] for zeile in ergebnis] == list("BACDEFGH")
    assert [zeile["p_titel"] for zeile in ergebnis] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert [zeile["p_oben"] for zeile in ergebnis] == [1, 1, 1, 1, 0, 0, 0, 0]
    assert [zeile["p_abstieg"] for zeile in ergebnis] == [0, 0, 0, 0, 0, 1, 1, 1]


def test_tordifferenz_aus_simulierten_spielen():
    """
    Nur A gegen B ist offen, und A schiesst dabei fast sicher viele Tore. Danach
    sind beide punktgleich, und A liegt wegen der Tordifferenz vorn. Das klappt
    nur, wenn die simulierten Tore und Gegentore beim richtigen Team landen.
    """
    ergebnis = simulation.simuliere_saison(
        modell_mit(A=(10, 0), B=(0, 1)), spiele(("B", "A", 1, 0)), ["A", "B"], anzahl=100)
    assert ergebnis[0]["team"] == "A"
    assert ergebnis[0]["punkte_am_ende"] == ergebnis[1]["punkte_am_ende"] == 3
    assert ergebnis[0]["p_titel"] == 1


def test_gleicher_startwert_gleiches_ergebnis():
    modell = modell_mit(A=(1.3, 0.9), B=(0.8, 1.1), C=(1, 1))
    gespielt = spiele(("A", "B", 1, 1))
    erster, zweiter = [simulation.simuliere_saison(modell, gespielt, ["A", "B", "C"], anzahl=50)
                       for _ in range(2)]
    assert erster == zweiter


@pytest.mark.parametrize("p, text", [
    (0, "< 0.1 %"), (0.0009, "< 0.1 %"), (0.001, "0.1 %"), (0.256, "25.6 %"),
    (0.999, "99.9 %"), (1, "> 99.9 %"),
])
def test_prozent_text(p, text):
    assert simulation.prozent_text(p) == text


# ---------------------------------------------------------------------------
# Mit den echten Daten der laufenden Saison (nur lesend).
# ---------------------------------------------------------------------------

def test_chancen_der_liga_ergeben_die_anzahl_der_plaetze():
    # In jedem Durchlauf gibt es genau einen Meister, vier Teams oben, drei Absteiger.
    assert len(app.chancen) == 20
    assert sum(zeile["p_titel"] for zeile in app.chancen) == pytest.approx(1)
    assert sum(zeile["p_oben"] for zeile in app.chancen) == pytest.approx(4)
    assert sum(zeile["p_abstieg"] for zeile in app.chancen) == pytest.approx(3)


def test_seite_saison():
    antwort = app.app.test_client().get("/saison")
    assert antwort.status_code == 200
    for zeile in app.chancen:
        assert zeile["team"].replace("'", "&#39;") in antwort.text
    assert "Datenstand:" in antwort.text
    assert 'href="/saison"' in app.app.test_client().get("/").text
