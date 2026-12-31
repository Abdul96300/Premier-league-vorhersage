# conftest.py
# pytest liest diese Datei automatisch vor allen Tests ein.
#
# Die Tests liegen in tests/, die Module eine Ebene hoeher. Ohne diese Zeile
# faende "import model" nichts, wenn man einfach "pytest" aufruft.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
