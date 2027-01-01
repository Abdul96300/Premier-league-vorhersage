# abzeichen.py
# Liefert zu jedem Team das kleine Bild, das neben dem Namen steht.
#
# Die echten Wappen sind geschuetzte Marken der Vereine und gehoeren deshalb nicht
# ins oeffentliche Repo. Darum gibt es zwei Stufen:
#   1. Liegt im Ordner static/wappen/ eine passende Datei, zeigt die App sie an.
#      Der Ordner steht in .gitignore und bleibt damit auf dem eigenen Rechner.
#   2. Sonst erscheint ein selbst gestaltetes Abzeichen: Kuerzel in Vereinsfarben.
#
# Mit der Vorhersage hat diese Datei nichts zu tun, sie ist nur fuer die Anzeige da.

from pathlib import Path

WAPPEN_ORDNER = Path(__file__).resolve().parent / "static" / "wappen"

# Beide Formate sind erlaubt, weil man Wappen mal als SVG und mal als PNG hat.
ENDUNGEN = [".svg", ".png"]

# Teamname wie in den CSV-Dateien: (Kuerzel, Flaeche, Schrift, Rand).
# Das Kuerzel ist zugleich der Dateiname des Wappens, z.B. ARS.png.
ABZEICHEN = {
    "Arsenal": ("ARS", "#d0021b", "#ffffff", "#9c0014"),
    "Aston Villa": ("AVL", "#670e36", "#a9d4f5", "#a9d4f5"),
    "Bournemouth": ("BOU", "#1a1a1a", "#ffffff", "#d71920"),
    "Brentford": ("BRE", "#ffffff", "#c8102e", "#c8102e"),
    "Brighton": ("BHA", "#0057b8", "#ffffff", "#ffcd00"),
    "Chelsea": ("CHE", "#034694", "#ffffff", "#034694"),
    "Coventry": ("COV", "#8fd0f5", "#10243e", "#10243e"),
    "Crystal Palace": ("CRY", "#1b458f", "#ffffff", "#c4122e"),
    "Everton": ("EVE", "#003399", "#ffffff", "#9db7e8"),
    "Fulham": ("FUL", "#ffffff", "#111111", "#111111"),
    "Hull": ("HUL", "#f5a12d", "#111111", "#111111"),
    "Ipswich": ("IPS", "#1f4fa3", "#ffffff", "#d71920"),
    "Leeds": ("LEE", "#ffffff", "#1d428a", "#ffcd00"),
    "Liverpool": ("LIV", "#c8102e", "#ffffff", "#f6eb61"),
    "Man City": ("MCI", "#6cabdd", "#0f2340", "#0f2340"),
    "Man United": ("MUN", "#cc1f14", "#ffffff", "#fbe122"),
    "Newcastle": ("NEW", "#111111", "#ffffff", "#bbbbbb"),
    "Nott'm Forest": ("NFO", "#d40000", "#ffffff", "#8f0000"),
    "Sunderland": ("SUN", "#d4142a", "#ffffff", "#111111"),
    "Tottenham": ("TOT", "#ffffff", "#132257", "#132257"),
}


def abzeichen_fuer(team):
    """
    Gibt ein Dictionary mit Kuerzel, Farben und dem Wappen zurueck. "wappen" ist
    der Pfad innerhalb von static/ oder None, wenn keine Datei da ist.
    """
    # Naechste Saison steigen neue Teams auf, die hier noch fehlen. Sie bekommen
    # ein graues Abzeichen, damit die App deswegen nicht abstuerzt.
    if team in ABZEICHEN:
        kuerzel, flaeche, schrift, rand = ABZEICHEN[team]
    else:
        kuerzel, flaeche, schrift, rand = team[:3].upper(), "#6b7177", "#ffffff", "#6b7177"

    # Bei jedem Aufruf nachsehen statt einmal beim Start: So genuegt es, die Seite
    # neu zu laden, nachdem man ein Wappen in den Ordner gelegt hat.
    wappen = None
    for endung in ENDUNGEN:
        if (WAPPEN_ORDNER / (kuerzel + endung)).is_file():
            wappen = f"wappen/{kuerzel}{endung}"
            break

    return {"kuerzel": kuerzel, "flaeche": flaeche, "schrift": schrift,
            "rand": rand, "wappen": wappen}
