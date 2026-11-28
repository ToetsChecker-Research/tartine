"""Telt bekende defecten in de instructiedata, per taak en per soort.

Waarom dit naast `scripts/doorlicht.py` staat: dat kijkt naar de documenten in
het corpus, dit naar de vraag-antwoordparen die eruit gemaakt zijn. De
generatoren rapporteren wat ze hebben afgekeurd; dit telt wat er langs is
gekomen, en dat is de andere kant op.

Aanleiding, 05-09-2026. Een steekproef van twee voorbeelden per (collectie,
taak, soort, bron) over alle 218 combinaties liet vier soorten fouten zien die
niemand telde. De ernstigste was dat een op de drie leesvragen niet te
beantwoorden was omdat er meer dan één antwoord van de gevraagde soort in de
context stond. Zulke fouten zijn alleen zichtbaar als er iets is dat ze telt,
en dat is dit bestand.

    python scripts/keur_instructie.py                       # alles.jsonl.gz
    python scripts/keur_instructie.py data/instructie/x.gz  # een los deel
    python scripts/keur_instructie.py --voorbeelden 3       # met treffers erbij

Een gemeten defect wordt hier een regel met een percentage. Wat er *niet* in
hoort is een oordeel over smaak: of een samenvatting goed is, of een gesprek
prettig leest. Daarvoor is `src/data/keuring.py`, en dat vraagt een mens.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.bouw_instructie import PATRONEN, _eenduidig  # noqa: E402
from src.data.meervoud import is_telbaar_meervoud          # noqa: E402
from src.prompt import (EINDE, EINDE_DENKEN, GEBRUIKER,    # noqa: E402
                        WEET_NIET, WEET_NIET_VARIANTEN, is_onthouding)

STANDAARD = ROOT / "data" / "instructie" / "alles.jsonl.gz"

# De soorten leesvraag die `bouw_instructie` zelf uit het corpus knipt. Alleen
# daarvan geldt dat het antwoord letterlijk in de context hoort te staan en dat
# er precies één van moet zijn.
_EIGEN = frozenset(s for s, _, _ in PATRONEN)

# De vraagzin van een 'aantal'-vraag draagt zijn eigen zelfstandig naamwoord.
# Hij staat altijd ná de laatste <|gebruiker|>, dus daar wordt gezocht; in de
# context zelf staat "hoeveel van de" ook en dat is de vraag niet.
_AANTAL_VRAAG = re.compile(
    r"(?:hoeveel|welk aantal|genoemde aantal)\s+([a-zà-ÿ']{3,})", re.IGNORECASE)

# Wat er in een context niet hoort te staan.
_SCHADE = {
    # Een [POSTCODE] zonder adres ervoor is een weggelakt jaartal; zie
    # `src/data/pii.py`.
    "postcode zonder adres": re.compile(
        r"(?<!postbus )(?<!postcode )\[POSTCODE\]"),
    "vervangingsteken": re.compile("�"),
    "gespatieerde kapitalen": re.compile(r"\b(?:[A-Z]\s){4,}[A-Z]\b"),
}


def antwoord_van(v: dict) -> str:
    a = v.get("antwoord", "").replace(EINDE, "")
    if EINDE_DENKEN in a:
        a = a.split(EINDE_DENKEN, 1)[1]
    return a.strip()


def vraagzin(prompt: str) -> str:
    """Alles na de laatste gebruikersbeurt: de opdracht plus de vraag."""
    return prompt.rsplit(GEBRUIKER, 1)[-1]


def keur(pad: Path, voorbeelden: int) -> int:
    tot: collections.Counter = collections.Counter()
    fout: collections.Counter = collections.Counter()
    treffers: dict = collections.defaultdict(list)
    n = 0

    with gzip.open(pad, "rt", encoding="utf-8") as f:
        for regel in f:
            v = json.loads(regel)
            n += 1
            taak, soort = v.get("taak", "?"), v.get("soort")
            prompt, antw = v.get("prompt", ""), antwoord_van(v)

            def meld(sleutel: str, wat: str) -> None:
                fout[(sleutel, wat)] += 1
                if len(treffers[(sleutel, wat)]) < voorbeelden:
                    treffers[(sleutel, wat)].append(
                        (vraagzin(prompt)[-220:], antw[:80]))

            # De noemer is elk voorbeeld van deze taak, niet elk voorbeeld met
            # schade. Dat stond andersom en gaf percentages die alleen over de
            # kapotte voorbeelden gingen: 59,8% waar 19,1% bedoeld was.
            tot[(taak, "context")] += 1
            for wat, patroon in _SCHADE.items():
                if patroon.search(prompt):
                    meld(taak, wat)

            # Alleen de soorten die `bouw_instructie` zelf maakt. `squad` en
            # `dolly` dragen ook de taak 'extractief', maar hun antwoord is door
            # een mens geschreven en hoeft dus niet letterlijk in de tekst te
            # staan: bij Dolly is 86,7% van de antwoorden een samenvatting in
            # eigen woorden, en dat als defect tellen is de meting stukmaken.
            if taak not in ("extractief", "onthouding") or soort not in _EIGEN:
                continue
            zwijgt = antw == WEET_NIET or antw in WEET_NIET_VARIANTEN
            if zwijgt or is_onthouding(antw):
                continue
            tot[(taak, soort)] += 1

            naamwoord = None
            if soort == "aantal":
                m = _AANTAL_VRAAG.search(vraagzin(prompt))
                naamwoord = m.group(1) if m else None
                if naamwoord and not is_telbaar_meervoud(naamwoord):
                    meld(soort, "naamwoord is geen telbaar meervoud")
            if antw not in prompt:
                meld(soort, "antwoord staat niet letterlijk in de prompt")
            elif not _eenduidig(prompt, soort, antw, naamwoord):
                meld(soort, "meer dan een antwoord van deze soort in de context")

    print(f"{pad.name}: {n:,} voorbeelden\n")
    if not fout:
        print("  geen defecten gevonden")
        return 0
    breed = max(len(f"{a} / {b}") for a, b in fout)
    print(f"  {'wat':<{breed}}{'aantal':>9}{'aandeel':>10}")
    for (sleutel, wat), aantal in fout.most_common():
        noemer = sum(m for (t, s), m in tot.items() if s == sleutel or t == sleutel)
        deel = f"{100*aantal/noemer:.1f}%" if noemer else "-"
        print(f"  {sleutel + ' / ' + wat:<{breed}}{aantal:>9,}{deel:>10}")
    if voorbeelden:
        print()
        for sleutel, rijen in treffers.items():
            print(f"  ### {sleutel[0]} / {sleutel[1]}")
            for vraag, antw in rijen:
                print(f"      {' '.join(vraag.split())[-160:]}")
                print(f"        -> {antw}")
    return sum(fout.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("pad", nargs="?", default=str(STANDAARD))
    p.add_argument("--voorbeelden", type=int, default=0,
                   help="hoeveel treffers per defect erbij tonen")
    a = p.parse_args()
    keur(Path(a.pad), a.voorbeelden)
