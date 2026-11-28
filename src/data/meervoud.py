"""Welke woorden zijn een telbaar zelfstandig naamwoord in het meervoud?

Waarom dit bestaat
------------------
De 'aantal'-vraag in `bouw_instructie.py` wordt gemaakt uit "een getal gevolgd
door een kleingeschreven woord dat op -en, -s of -n eindigt". Dat leek een
vormtest en het is er geen: in het Nederlands eindigt de helft van alle
woordsoorten zo. Gemeten 05-09-2026 op `instructie.jsonl.gz`, over de 10.445
vragen van soort 'aantal':

    13,2%   het naamwoord was een maand      "Hoeveel augustus noemt de tekst?"
     4,0%   het was een ordegrootte          "Hoeveel miljoen worden genoemd?"
     3,4%   het was een scorepunt uit een    "Welk aantal punten worden er in
            correctievoorschrift              de tekst genoemd?"

en daarbovenop losse gevallen die geen naamwoord zijn: "hoeveel alleen komen er
in de tekst voor?", "welk aantal tussen worden vermeld?", "hoeveel worden
worden vermeld?", "welk aantal aanbevolen staan er in de tekst?". Dat zijn geen
vragen, en een model dat ze beantwoordt heeft iets geleerd dat niet bestaat.

Een blokkeerlijst repareert dit niet, want het aantal bijwoorden, voorzetsels en
werkwoordsvormen dat op -en eindigt is niet af te schrijven. Een toelaatlijst
wel, want die ligt er al: Wiktionary geeft per lemma de woordsoorten en de
verbuigingstabel, en 182.506 lemma's hebben een meervoud.

De achtervoegseltest
--------------------
Een lijst van 180.000 meervouden dekt geen samenstellingen, en juist die worden
geteld: "transporthelikopters", "weidevogelprovincies", "oefenterreinen". Het
Nederlands zet de kern van een samenstelling achteraan, dus een woord telt ook
mee als het eindigt op een bekend meervoud van vier letters of meer, met
minstens drie letters ervoor.

Die twee ondergrenzen zijn er allebei nodig, en dit is waarom:

    "worden"  eindigt op "orden" (meervoud van orde), maar er blijft "w" over
              en dat is geen woorddeel. Afgekeurd door de prefix-eis.
    "tussen"  eindigt op "ussen"/"ssen", geen van beide een meervoud.
    "alleen"  eindigt op "leen", en dat is een enkelvoud. Afgekeurd.
    "zoals"   eindigt op "als"; te kort voor de achtervoegseleis.

De lijst wordt eenmalig gebouwd en in `data/state/meervouden.txt.gz` gezet.
"""

from __future__ import annotations

import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRON = ROOT / "data" / "corpus" / "wiktionary.jsonl.gz"
CACHE = ROOT / "data" / "state" / "meervouden.txt.gz"

# Eenheden en ordegroottes: het getal ervoor is geen telling van dingen maar een
# maat. "Hoeveel miljoen noemt de tekst?" is geen vraag, en "hoeveel meters" ook
# niet als de tekst "3 meter" zegt. Ze staan hier los van de Wiktionary-lijst,
# want ze zijn wél zelfstandig naamwoord en komen er dus gewoon in voor.
GEEN_TELWOORD = frozenset("""
euro euros dollar dollars cent centen gulden guldens pond ponden frank franken
procent procenten promille punt punten scorepunten strafpunten
jaar jaren jaargangen maand maanden week weken dag dagen uur uren
minuut minuten seconde seconden eeuw eeuwen kwartaal kwartalen
keer keren maal malen graad graden
meter meters kilometer kilometers centimeter centimeters millimeter millimeters
kilo kilos kilogram kilogrammen gram grammen ton tonnen liter liters
miljoen miljoenen miljard miljarden biljoen duizend honderd
hectare hectares are ares
""".split())

# Waar een Nederlands meervoud op eindigt. Deze eis staat erbij omdat het
# `meervoud`-veld van Wiktionary niet altijd een meervoud bevat: "plan" staat
# erin als meervoud van iets, en daardoor kwam "Hoeveel reductieplan worden er
# in de tekst genoemd?" er via de achtervoegseltest doorheen. Latijnse en
# Griekse meervouden ("musea", "data") vallen hiermee af, en dat is de
# goedkope kant van de afweging.
UITGANGEN = ("en", "s", "ën", "eren")

_MAANDEN = frozenset("""
januari februari maart april mei juni juli augustus september oktober
november december
""".split())


def bouw(min_len: int = 4) -> Path:
    """Schrijft de meervoudslijst naar `data/state/meervouden.txt.gz`."""
    if not BRON.exists():
        raise SystemExit(f"{BRON} ontbreekt; draai eerst fetch_wiktionary.py")
    uit: set[str] = set()
    with gzip.open(BRON, "rt", encoding="utf-8") as f:
        for regel in f:
            meta = (json.loads(regel).get("meta") or {})
            if "zelfstandig naamwoord" not in (meta.get("woordsoorten") or ()):
                continue
            verb = meta.get("verbuigingen") or {}
            for sleutel in ("meervoud", "verkleinwoord meervoud"):
                # Wiktionary zet soms twee vormen in één veld, gescheiden door
                # een spatie: "zorgvuldigheidsbeginsels zorgvuldigheidsbeginselen".
                for vorm in str(verb.get(sleutel) or "").split():
                    vorm = vorm.strip().lower()
                    if (len(vorm) >= min_len and vorm.isalpha()
                            and vorm.endswith(UITGANGEN)
                            and vorm not in _MAANDEN):
                        uit.add(vorm)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(CACHE, "wt", encoding="utf-8") as f:
        f.write("\n".join(sorted(uit)))
    print(f"{len(uit):,} meervoudsvormen in {CACHE}")
    return CACHE


@lru_cache(maxsize=1)
def meervouden() -> frozenset[str]:
    if not CACHE.exists():
        bouw()
    with gzip.open(CACHE, "rt", encoding="utf-8") as f:
        return frozenset(w.strip() for w in f if w.strip())


@lru_cache(maxsize=200_000)
def is_telbaar_meervoud(woord: str, min_kern: int = 4,
                        min_prefix: int = 3) -> bool:
    """Kan "hoeveel {woord}" een zinnige vraag zijn?

    `min_kern` is de kortste kern die als achtervoegsel mag tellen en
    `min_prefix` het aantal letters dat er minstens vóór moet staan; zie de kop
    van dit bestand voor de gevallen waar die twee op geijkt zijn.
    """
    w = woord.strip().lower()
    if len(w) < min_kern or not w.isalpha() or not w.endswith(UITGANGEN):
        return False
    if w in GEEN_TELWOORD or w in _MAANDEN:
        return False
    lijst = meervouden()
    if w in lijst:
        return True
    for i in range(min_prefix, len(w) - min_kern + 1):
        kern = w[i:]
        if kern in lijst and kern not in GEEN_TELWOORD:
            return True
    return False


if __name__ == "__main__":
    bouw()
    proef = ["inwoners", "zetels", "transporthelikopters", "weidevogelprovincies",
             "oefenterreinen", "meldingen", "chromosomen", "huishoudens",
             "alleen", "tussen", "worden", "zoals", "alles", "augustus",
             "miljoen", "punten", "aanbevolen", "personen"]
    for w in proef:
        print(f"  {w:<24}{'ja' if is_telbaar_meervoud(w) else 'nee'}")
    if "--test" in sys.argv:
        pass
