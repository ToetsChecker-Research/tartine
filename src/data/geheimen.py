"""Laadt geheimen uit .env in de omgeving, zonder ze ergens te tonen.

Het HF-token hoort in `.env` te staan en nergens anders: niet in de logs, niet
in een foutmelding, niet in een commando dat in je shell-geschiedenis belandt.
Deze module leest het bestand, zet de waarden in os.environ en geeft alleen de
namen van de sleutels terug, nooit de waarden.

Zet `.env` in je .gitignore.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def laad(pad: str | Path | None = None, overschrijf: bool = False) -> list[str]:
    """Zet de sleutels uit .env in os.environ. Geeft de namen terug, niet de waarden."""
    pad = Path(pad) if pad else ROOT / ".env"
    if not pad.exists():
        return []
    gezet = []
    for regel in pad.read_text(encoding="utf-8").splitlines():
        regel = regel.strip()
        if not regel or regel.startswith("#") or "=" not in regel:
            continue
        naam, _, waarde = regel.partition("=")
        naam = naam.strip()
        waarde = waarde.strip().strip('"').strip("'")
        if naam and waarde and (overschrijf or naam not in os.environ):
            os.environ[naam] = waarde
            gezet.append(naam)
    return gezet


def gemaskeerd(naam: str) -> str:
    """Voor logregels: laat zien dat er iets staat, niet wat."""
    w = os.environ.get(naam)
    if not w:
        return f"{naam}=(niet gezet)"
    return f"{naam}={w[:3]}...{w[-2:]} ({len(w)} tekens)"


if __name__ == "__main__":
    namen = laad()
    print(f"geladen uit .env: {namen or '(niets)'}")
    for n in namen:
        print("  " + gemaskeerd(n))
