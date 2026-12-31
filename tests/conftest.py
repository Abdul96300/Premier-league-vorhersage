# conftest.py
# pytest liest diese Datei automatisch vor allen Tests ein.
#
# Die Tests liegen in tests/, die Module eine Ebene hoeher. Ohne diese Zeile
# faende "import model" nichts, wenn man einfach "pytest" aufruft.

import os
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Die Tests sollen den echten Key nie sehen. Das muss hier oben stehen, weil
# llm.py die Datei .env schon beim Import liest. Ein Key, der im Terminal gesetzt
# ist, wird ebenfalls entfernt.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for name in ["LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"]:
    os.environ.pop(name, None)


@pytest.fixture(autouse=True)
def kein_netz(monkeypatch):
    """
    Sicherung fuer alle Tests: Wer requests.post nicht selbst ersetzt, bekommt
    einen Fehler statt einer echten Anfrage.
    """
    def verboten(*args, **kwargs):
        raise AssertionError("Ein Test wollte eine echte Anfrage verschicken.")

    monkeypatch.setattr(requests, "post", verboten)
