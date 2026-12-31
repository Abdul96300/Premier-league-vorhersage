# Tests fuer llm.py und pruefe_fragen.py. Keiner davon geht ins Netz: requests.post
# wird immer ersetzt, und der Key ist erfunden.

import json
from datetime import date

import pytest
import requests

import app
import llm
import pruefe_fragen

TEAMS = app.teams
TEST_KEY = "erfundener-test-key"
FRAGE = "Wer gewinnt Arsenal gegen Chelsea?"


class FalscheAntwort:
    """Verhaelt sich wie die Antwort von requests.post, soweit llm.py sie braucht."""

    def __init__(self, text="", status=200):
        self.status_code = status
        self.text = text

    def json(self):
        return json.loads(self.text)


def antwort_mit(inhalt, status=200):
    """HTTP-Antwort, in der das LLM genau diesen Inhalt schreibt."""
    return FalscheAntwort(json.dumps({"choices": [{"message": {"content": inhalt}}]}), status)


def teams_json(heim, auswaerts):
    return json.dumps({"heim": heim, "auswaerts": auswaerts})


def ersetze_dienst(monkeypatch, *antworten):
    """
    Setzt einen erfundenen Key und laesst requests.post nacheinander diese
    Antworten liefern (die letzte immer wieder). Eine Exception wird ausgeloest.

    Gibt eine Liste zurueck, in der jede Anfrage landet.
    """
    monkeypatch.setenv("LLM_API_KEY", TEST_KEY)
    anfragen = []

    def post(url, **kwargs):
        antwort = antworten[min(len(anfragen), len(antworten) - 1)]
        anfragen.append({"url": url, **kwargs})
        if isinstance(antwort, Exception):
            raise antwort
        return antwort

    monkeypatch.setattr(requests, "post", post)
    return anfragen


# ---------------------------------------------------------------------------
# Einstellungen und Anfrage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key, erwartet", [(None, False), ("", False), ("  ", False), ("abc", True)])
def test_ist_eingerichtet(monkeypatch, key, erwartet):
    if key is not None:
        monkeypatch.setenv("LLM_API_KEY", key)
    assert llm.ist_eingerichtet() is erwartet


def test_ohne_key_keine_anfrage():
    # Die Sicherung in conftest.py wuerde bei einer Anfrage anschlagen.
    with pytest.raises(llm.DienstNichtErreichbar, match="kein API-Key"):
        llm.erkenne_teams(FRAGE, TEAMS)


def test_aufbau_der_anfrage(monkeypatch):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    llm.erkenne_teams(FRAGE, TEAMS)

    assert len(anfragen) == 1
    anfrage = anfragen[0]
    assert anfrage["url"] == "https://chat.kiconnect.nrw/api/v1/chat/completions"
    assert anfrage["headers"]["Authorization"] == f"Bearer {TEST_KEY}"
    assert anfrage["timeout"] == 30
    assert anfrage["allow_redirects"] is False
    assert anfrage["json"]["model"] == "openai-gpt-oss-120b"
    assert anfrage["json"]["temperature"] == 0


def test_adresse_und_modell_aus_den_einstellungen(monkeypatch):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    monkeypatch.setenv("LLM_BASE_URL", "https://beispiel.invalid/v1/")
    monkeypatch.setenv("LLM_MODEL", "Anderes Modell")
    llm.erkenne_teams(FRAGE, TEAMS)
    assert anfragen[0]["url"] == "https://beispiel.invalid/v1/chat/completions"
    assert anfragen[0]["json"]["model"] == "Anderes Modell"


def test_leere_zeilen_in_env_bedeuten_standard(monkeypatch):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_MODEL", "")
    llm.erkenne_teams(FRAGE, TEAMS)
    assert anfragen[0]["url"] == f"{llm.STANDARD_BASE_URL}/chat/completions"
    assert anfragen[0]["json"]["model"] == llm.STANDARD_MODELL


def test_regeln_und_frage_in_getrennten_nachrichten(monkeypatch):
    anfragen = ersetze_dienst(monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")))
    llm.erkenne_teams(FRAGE, TEAMS)

    regeln, frage = anfragen[0]["json"]["messages"]
    assert regeln["role"] == "system"
    assert frage == {"role": "user", "content": FRAGE}
    assert FRAGE not in regeln["content"]
    assert len(TEAMS) == 20
    for team in TEAMS:
        assert f"- {team}\n" in regeln["content"]


# ---------------------------------------------------------------------------
# Antwort lesen
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("inhalt", [
    '{"heim": "Arsenal", "auswaerts": "Chelsea"}',
    '```json\n{"heim": "Arsenal", "auswaerts": "Chelsea"}\n```',
    'Gern! {Hinweis} Hier:\n```\n{"heim": "Arsenal", "auswaerts": "Chelsea"}\n```\nViel Spass!',
    # Erst ueberlegt, dann geantwortet: Der letzte Treffer gilt.
    '{"heim": null, "auswaerts": null} Doch: {"heim": "Arsenal", "auswaerts": "Chelsea"}',
])
def test_json_wird_gefunden(monkeypatch, inhalt):
    ersetze_dienst(monkeypatch, antwort_mit(inhalt))
    assert llm.erkenne_teams(FRAGE, TEAMS) == ("Arsenal", "Chelsea")


@pytest.mark.parametrize("heim, auswaerts", [
    (None, None),
    ("Arsenal", None),
    ("Arsenal", "Wolves"),
    ("arsenal", "Chelsea"),
    ("Arsenal", "Arsenal"),
    (["Arsenal"], {"name": "Chelsea"}),
])
def test_unbrauchbare_teams_gelten_als_nicht_verstanden(monkeypatch, heim, auswaerts):
    ersetze_dienst(monkeypatch, antwort_mit(teams_json(heim, auswaerts)))
    with pytest.raises(llm.NichtVerstanden):
        llm.erkenne_teams(FRAGE, TEAMS)


@pytest.mark.parametrize("antwort", [
    antwort_mit("Arsenal gewinnt bestimmt."),
    antwort_mit('{"heim": "Arsenal"}'),
    antwort_mit('{"heim": "Arsenal", '),
    antwort_mit(""),
    antwort_mit(None),
    FalscheAntwort("<html>Wartung</html>"),
    FalscheAntwort('{"choices": []}'),
    FalscheAntwort('{"choices": [{"message": {}}]}'),
    FalscheAntwort("null"),
    FalscheAntwort("[" * 100_000),      # so tief verschachtelt, dass json aufgibt
])
def test_unlesbare_antwort(monkeypatch, antwort):
    ersetze_dienst(monkeypatch, antwort)
    with pytest.raises(llm.DienstNichtErreichbar, match="unlesbare Antwort"):
        llm.erkenne_teams(FRAGE, TEAMS)


# ---------------------------------------------------------------------------
# Fehler des Dienstes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("antwort, meldung", [
    (requests.Timeout(TEST_KEY), "nicht rechtzeitig"),
    (requests.ConnectionError(TEST_KEY), "fehlgeschlagen"),
    # So meldet requests einen Key mit unerlaubten Zeichen, samt Key im Text.
    (requests.exceptions.InvalidHeader(f"Bearer {TEST_KEY}"), "fehlgeschlagen"),
    (UnicodeEncodeError("latin-1", TEST_KEY, 0, 1, "Test"), "fehlgeschlagen"),
    (FalscheAntwort(TEST_KEY, 302), "Status 302"),
    (FalscheAntwort(TEST_KEY, 401), "API-Key abgelehnt"),
    (FalscheAntwort(TEST_KEY, 403), "API-Key abgelehnt"),
    (FalscheAntwort(TEST_KEY, 404), "Status 404"),
    (FalscheAntwort(TEST_KEY, 429), "Limit"),
    (FalscheAntwort(TEST_KEY, 500), "Störung"),
    (FalscheAntwort(TEST_KEY, 503), "Störung"),
    (FalscheAntwort(TEST_KEY, 200), "unlesbare Antwort"),
])
def test_dienstfehler_ohne_key_in_der_meldung(monkeypatch, antwort, meldung):
    anfragen = ersetze_dienst(monkeypatch, antwort)
    with pytest.raises(llm.DienstNichtErreichbar, match=meldung) as fehler:
        llm.erkenne_teams(FRAGE, TEAMS)

    assert len(anfragen) == 1       # keine automatische Wiederholung
    assert TEST_KEY not in str(fehler.value)
    # Auch der urspruengliche Fehler darf nicht mit ausgegeben werden.
    assert fehler.value.__cause__ is None
    assert fehler.value.__context__ is None or fehler.value.__suppress_context__


# ---------------------------------------------------------------------------
# pruefe_fragen.py
# ---------------------------------------------------------------------------

def test_zwanzig_fragen_mit_teams_aus_der_liste():
    assert len(pruefe_fragen.FRAGEN) == 20
    spiele = [teams for _, teams in pruefe_fragen.FRAGEN if teams is not None]
    assert len(spiele) == 13
    for heim, auswaerts in spiele:
        assert heim in TEAMS and auswaerts in TEAMS and heim != auswaerts


def starte_messung(monkeypatch, tmp_path):
    datei = tmp_path / "llm_fragen.md"
    monkeypatch.setattr(pruefe_fragen, "ERGEBNIS_DATEI", datei)
    # Die echte Teamliste ohne erneutes Einlesen der Daten.
    monkeypatch.setattr(pruefe_fragen, "baue_app_modell", lambda: (None, TEAMS, None))
    pruefe_fragen.main()
    return datei.read_text(encoding="utf-8")


def test_zaehlung_mit_dienstfehlern(monkeypatch, tmp_path):
    # Fragen 1 bis 3: Dienstfehler, richtig, Heim und Auswaerts vertauscht. Danach
    # immer null: 10 Fragen mit Spiel sind falsch, 7 ohne Spiel richtig, davon
    # faellt die letzte durch einen Timeout weg.
    null = antwort_mit(teams_json(None, None))
    ersetze_dienst(
        monkeypatch,
        FalscheAntwort(status=500),
        antwort_mit(teams_json("Liverpool", "Everton")),
        antwort_mit(teams_json("Everton", "Liverpool")),
        *[null] * 16,
        requests.Timeout(),
    )
    text = starte_messung(monkeypatch, tmp_path)

    assert "- Treffer: 7 von 20\n" in text
    assert "- Falsch: 11\n" in text
    assert "- Dienstfehler: 2 " in text
    assert "- Modell: openai-gpt-oss-120b\n" in text
    assert f"- Datum: {date.today():%d.%m.%Y}\n" in text
    assert ("| 3 | Everton spielt in Liverpool, wer gewinnt? | Liverpool, Everton "
            "| Everton, Liverpool | falsch |") in text
    # Eine Frage ohne Spiel gilt bei einem Dienstfehler nicht als richtig.
    assert "Man City oder Liverpool? | nicht verstanden | - | Dienstfehler |" in text


@pytest.mark.parametrize("status", [302, 400, 401, 403, 404])
def test_falsche_einstellungen_brechen_ohne_datei_ab(monkeypatch, tmp_path, status):
    # Auch mitten in der Messung wird abgebrochen, nicht nur bei der ersten Frage.
    anfragen = ersetze_dienst(
        monkeypatch, antwort_mit(teams_json("Arsenal", "Chelsea")), FalscheAntwort(status=status))
    with pytest.raises(SystemExit, match="es wurde nichts geschrieben"):
        starte_messung(monkeypatch, tmp_path)
    assert len(anfragen) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("fehler", [requests.ConnectionError(), FalscheAntwort(status=429)])
def test_nur_dienstfehler_ueberschreiben_kein_ergebnis(monkeypatch, tmp_path, fehler):
    anfragen = ersetze_dienst(monkeypatch, fehler)
    with pytest.raises(SystemExit, match="Keine Frage wurde beantwortet"):
        starte_messung(monkeypatch, tmp_path)
    assert len(anfragen) == 20      # diese Fehler koennen vorbeigehen, also kein Abbruch
    assert list(tmp_path.iterdir()) == []


def test_messung_ohne_key(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="Kein API-Key"):
        starte_messung(monkeypatch, tmp_path)
