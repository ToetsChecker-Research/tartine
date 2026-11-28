"""Van document naar doorzoekbare passages, en van tekst naar woorden.

Twee beslissingen zitten hier, en ze bepalen allebei wat de zoeker kan vinden.

**Hoe lang is een passage.** Te kort en het antwoord staat net buiten beeld;
te lang en het model krijgt vier alinea's ruis mee waarin het zijn eigen
antwoord kwijtraakt. Het contextvenster van boterham-lite is 2048 tokens, dus
er is plek voor ongeveer drie passages van 1200 tekens plus de instructie en
het antwoord. Die 1200 is de doelmaat en niet de bovengrens: een alinea wordt
niet middenin geknipt als hij net iets langer is.

**Wat is een woord.** BM25 telt woorden, dus een verschil in schrijfwijze is
een gemist document. Alles gaat naar kleine letters en de accenten blijven
staan: "café" en "cafe" zijn in het Nederlands niet hetzelfde woord, en
rechtspraak schrijft "één" waar het "een" niet bedoelt.

Wat hier bewust *niet* gebeurt is stemmen (stammen afkappen). Een Nederlandse
stemmer die "kinderen" op "kind" terugbrengt haalt ook "gemeente" en
"gemeentelijk" uit elkaar en plakt "bedelen" en "bedeling" aan elkaar. Zonder
meting is dat een gok, en de meting kan pas als er een testset met vragen
ligt. Dat is nog niet gemeten.
"""

from __future__ import annotations

import re
import unicodedata

# Letters, cijfers en het koppelteken binnen een woord. Het koppelteken hoort
# erbij omdat "niet-ontvankelijk" en "e-mail" anders in tweeën vallen en de
# helften ("niet", "e") allebei nietszeggend zijn.
_WOORD = re.compile(r"[0-9a-zà-öø-ÿ]+(?:-[0-9a-zà-öø-ÿ]+)*")

_ZINSGRENS = re.compile(r"(?<=[.!?:;])\s+")


def woorden(tekst: str) -> list[str]:
    """De woorden waarop geïndexeerd en gezocht wordt.

    Dezelfde functie voor het bouwen en het bevragen. Dat is geen netheid maar
    een eis: staat er bij het bouwen "'s-gravenhage" in de index en maakt de
    zoeker er "s" en "gravenhage" van, dan vindt hij niets en meldt hij dat
    niet.
    """
    # NFKC: 'ﬁ' -> 'fi' en de harde spatie naar een gewone. In OCR-tekst uit
    # Delpher en in pdf-conversies staat dat er echt.
    tekst = unicodedata.normalize("NFKC", tekst).casefold()
    return _WOORD.findall(tekst)


# Woorden die in vrijwel elk Nederlands document staan. Ze worden wél
# geïndexeerd (weglaten kost ruimte noch tijd, en een citaat kan erop
# aankomen) maar bij het zoeken tellen ze niet mee, tenzij de vraag verder
# niets bevat. Anders wint bij "wat is de hoofdstad van Peru" het document dat
# het vaakst "van" zegt.
STOPWOORDEN = frozenset("""
de het een en van in op te dat die is was zijn er maar om ook al als voor
met aan bij door over naar uit dan of hij zij ze we wij ik je jij u men
niet geen nog wel heeft hebben had hadden werd werden wordt worden kan
kunnen kon konden moet moeten moest mocht mag zal zullen zou zouden
deze dit dus toch omdat want hun haar hem zich mijn onze uw jullie
worden waar wie welke hoe waarom wanneer wat waarin waarop waarvan
heb hebt ben bent waren geweest geworden meer veel zeer al alle alleen
tot tegen tussen onder boven zonder na voordat nadat terwijl indien
ja nee jawel jazeker
""".split())
# "ja" en "nee" staan er bewust bij. Als zoekwoord zeggen ze niets, en als
# antwoord zijn ze het enige woord dat er staat: zonder deze regel keurt de
# verankeringscontrole in motor.py een keurig "Ja." af omdat dat woord niet in
# de context voorkomt.


def zonder_stopwoorden(termen: list[str]) -> list[str]:
    """De inhoudswoorden. Blijft er niets over, dan alles."""
    kern = [t for t in termen if t not in STOPWOORDEN and len(t) > 1]
    return kern or termen


def passages(tekst: str, doel: int = 1200, maximum: int = 1800,
             minimum: int = 120, overlap_zinnen: int = 1) -> list[str]:
    """Knipt een document in passages die zelfstandig te lezen zijn.

    De volgorde van voorkeur is alinea, dan zin, dan pas hard afkappen. Een
    passage die middenin een woord ophoudt is voor de zoeker geen probleem
    maar voor het model wel: dat krijgt hem als context te zien en leert dan
    dat teksten zo eindigen.

    `overlap_zinnen` laat elke passage beginnen met de laatste zin van de
    vorige. Zonder die overlap valt een antwoord dat over een alineagrens
    heen loopt tussen wal en schip, en dat is niet zeldzaam: "De rechtbank
    veroordeelt eiser in de proceskosten." staat in de ene alinea, het bedrag
    in de volgende.
    """
    blokken = [b.strip() for b in tekst.split("\n\n")]
    blokken = [b for b in blokken if b]
    if not blokken:
        blokken = [tekst.strip()]

    # Blokken die zelf te groot zijn eerst op zinsgrenzen uiteen.
    stukken: list[str] = []
    for blok in blokken:
        if len(blok) <= maximum:
            stukken.append(blok)
            continue
        zinnen = _ZINSGRENS.split(blok)
        huidig = ""
        for zin in zinnen:
            if huidig and len(huidig) + 1 + len(zin) > doel:
                stukken.append(huidig)
                huidig = zin
            elif huidig:
                huidig = f"{huidig} {zin}"
            else:
                huidig = zin
            # Eén zin zonder enige leesteken kan alsnog langer zijn dan het
            # maximum. Dan is hard afkappen het enige dat overblijft; dat
            # gebeurt op een spatie, niet in een woord.
            while len(huidig) > maximum:
                knip = huidig.rfind(" ", 0, doel)
                knip = knip if knip > minimum else doel
                stukken.append(huidig[:knip])
                huidig = huidig[knip:].lstrip()
        if huidig:
            stukken.append(huidig)

    # En dan kleine stukken weer samenvoegen tot de doelmaat.
    uit: list[str] = []
    huidig = ""
    for stuk in stukken:
        if huidig and len(huidig) + 2 + len(stuk) > doel:
            uit.append(huidig)
            huidig = _staart(huidig, overlap_zinnen)
            huidig = f"{huidig}\n\n{stuk}" if huidig else stuk
        else:
            huidig = f"{huidig}\n\n{stuk}" if huidig else stuk
    if huidig:
        uit.append(huidig)

    # Een passage van dertig tekens draagt geen antwoord en kost wel een plek
    # in de context. Weg, tenzij het hele document zo kort is.
    lang_genoeg = [p for p in uit if len(p) >= minimum]
    return lang_genoeg or ([tekst.strip()] if tekst.strip() else [])


def _staart(passage: str, aantal: int) -> str:
    """De laatste `aantal` zinnen, als overlap voor de volgende passage."""
    if aantal <= 0:
        return ""
    zinnen = [z for z in _ZINSGRENS.split(passage.replace("\n", " ")) if z.strip()]
    staart = " ".join(zinnen[-aantal:]).strip()
    # Een overlap die zelf al bijna een passage is verdubbelt de index. De
    # grens is willekeurig; wat hij moet voorkomen is niet willekeurig.
    return staart if len(staart) <= 400 else ""
