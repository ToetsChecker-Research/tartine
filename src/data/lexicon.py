"""Een woordenlijst uit ons eigen corpus, om pdf-schade mee te repareren.

Waarom dit bestaat
------------------
`pypdf` haalt tekst uit een pdf door letters op hun x-positie te sorteren. Waar
de opmaak een klein gat laat (kerning, een cursief stukje, een afbreking die de
zetter heeft weggehaald) verschijnt er een spatie die in het werk niet staat:

    "Zij deden metingen in Limf jorden, een fjord in Denemarken."
    "Een verzekeringseconoom reageer t op de opkomst van de PHYD-verzekering."
    "sprake van monopolistische conc urrentie of van oligopolie"

Gemeten 17-08-2026 op onze 5.845 examenvragen: dit staat in vrijwel elke vraag
van meer dan tien regels. Voor een lezer is het hinderlijk, voor een taalmodel
is het gif: het leert dat Nederlandse woorden op willekeurige plekken mogen
worden opgebroken, en dat produceert het dan ook.

Het is bovendien geen wijziging van het werk maar een reparatie ervan. Dat
onderscheid telt bij examenblad.nl, want die licentie staat hergebruik toe
"zonder enige wijziging". De spaties zijn door ons gereedschap toegevoegd; ze
weghalen brengt de tekst terug naar wat het CvTE heeft gepubliceerd. Elke
reparatie wordt geteld en gerapporteerd, zodat het na te rekenen is.

Waarom een lijst uit het corpus en niet uit een woordenboek
-----------------------------------------------------------
Een woordenboek (wiktionary heeft er 193.880 lemma's) kent de grondvorm en niet
de verbogen vorm, en al helemaal geen eigennamen. Juist die twee gaan hier stuk:
"Limf jorden", "Ist anbul", "migr atiestromen". Een frequentielijst uit het
eigen corpus kent ze wel, want ze staan in Wikipedia en in de Handelingen.

De regel voor samenvoegen
-------------------------
`a b` wordt `ab` als:

  1. `ab` minstens `min_freq` keer als woord in het corpus voorkomt, én
  2. `a b` als woordpaar in het corpus vrijwel nooit voorkomt.

Voorwaarde 2 is wat het veilig maakt, en het is de tweede poging. De eerste
was "minstens één van beide helften is geen Nederlands woord", en die viel om
op precies de gevallen waar het om ging: "gr oei" bleef staan omdat zowel "gr"
(148 keer) als "oei" (27 keer) ergens in het corpus voorkomt, en "reageer t"
bleef staan omdat "t" een los token is in "'t". Een drempel op de losse helften
is dus niet scherp genoeg, want brokstukken bestaan óók.

Het woordpaar is dat wel. "over een" en "in dien" staan duizenden keren in
gewoon Nederlands, dus die blijven staan; "gr oei" en "conc urrentie" staan er
nul keer, dus die worden gerepareerd. De vraag is daarmee niet meer "bestaat
dit stukje?" maar "schrijft iemand dit ooit zo?", en dat is de vraag die telt.

Daarom staan er twee tellingen in `data/state/woordfrequentie.json.gz`: de
woorden, en de woordparen waarvan het aaneengeschreven woord óók bestaat. Die
tweede is klein, want dat zijn er weinig.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import STATE_DIR, collectie_van, read_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
CORPUS = ROOT / "data" / "corpus"
LIJST = STATE_DIR / "woordfrequentie.json.gz"

_WOORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")


def _nederlands(doc: dict) -> bool:
    """Engelse bronnen tellen niet mee: dit is een lijst van Nederlandse woorden."""
    return collectie_van(doc.get("source", ""), "?") == "nederlands"


def _bestanden() -> list[Path]:
    bron_dir = SCHOON if list(SCHOON.glob("*.jsonl.gz")) else CORPUS
    bestanden = sorted(bron_dir.glob("*.jsonl.gz"))
    if not bestanden:
        raise SystemExit(f"Geen corpus in {SCHOON} of {CORPUS}.")
    return bestanden


def bouw(max_docs: int = 120_000, min_freq: int = 3) -> Path:
    """Telt woorden en verdachte woordparen over het corpus.

    Uit `data/schoon/` als die er is, anders uit `data/corpus/`. De tweede is
    ruwer maar even bruikbaar voor deze taak: we vragen alleen of een
    lettercombinatie in het Nederlands voorkomt en of iemand hem ooit los
    schrijft.

    Twee passes, want de tweede heeft de uitkomst van de eerste nodig: pas als
    je de woordenlijst hebt weet je welke woordparen interessant zijn (namelijk
    die waarvan het aaneengeschreven woord bestaat).
    """
    bestanden = _bestanden()
    # Gelijk verdeeld over de bestanden, zodat de lijst niet uit één bron komt:
    # rechtspraak is groot genoeg om alle 120.000 in zijn eentje te vullen, en
    # dan mist "fjord" er weer in.
    per_bestand = max(max_docs // len(bestanden), 500)

    print("pass 1: woorden tellen")
    tel: Counter[str] = Counter()
    gelezen = 0
    for pad in bestanden:
        n = 0
        for doc in read_jsonl(pad):
            if not _nederlands(doc):
                continue
            tel.update(w.lower() for w in _WOORD.findall(doc.get("text", "")))
            n += 1
            gelezen += 1
            if n >= per_bestand:
                break
        print(f"  {pad.name:<28} {n:>7,} documenten, {len(tel):>9,} woordvormen")
    tel = Counter({w: c for w, c in tel.items() if c >= min_freq})
    bekend = set(tel)

    print(f"\npass 2: woordparen tellen waarvan het aaneengeschreven woord bestaat")
    paren: Counter[str] = Counter()
    for pad in bestanden:
        n = 0
        for doc in read_jsonl(pad):
            if not _nederlands(doc):
                continue
            woorden = [w.lower() for w in _WOORD.findall(doc.get("text", ""))]
            for a, b in zip(woorden, woorden[1:]):
                if a + b in bekend:
                    paren[f"{a} {b}"] += 1
            n += 1
            if n >= per_bestand:
                break
        print(f"  {pad.name:<28} {len(paren):>9,} paren")

    LIJST.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(LIJST, "wt", encoding="utf-8") as fh:
        json.dump({"woorden": tel, "paren": paren}, fh)
    print(f"\n  {gelezen:,} documenten, {len(tel):,} woordvormen (>= {min_freq}x) "
          f"en {len(paren):,} woordparen in {LIJST}")
    return LIJST


_cache: tuple[Counter[str], Counter[str]] | None = None


def _laad() -> tuple[Counter[str], Counter[str]]:
    """(woorden, paren). Allebei leeg als de lijst nog niet gebouwd is."""
    global _cache
    if _cache is None:
        if LIJST.exists():
            with gzip.open(LIJST, "rt", encoding="utf-8") as fh:
                d = json.load(fh)
            # Oud formaat (alleen woorden) blijft leesbaar; dan is er geen
            # parentelling en valt de reparatie terug op niets doen.
            if "woorden" in d:
                _cache = (Counter(d["woorden"]), Counter(d.get("paren", {})))
            else:
                _cache = (Counter(d), Counter())
        else:
            _cache = (Counter(), Counter())
    return _cache


def frequenties() -> Counter[str]:
    """De woordlijst. Leeg als hij nog niet gebouwd is."""
    return _laad()[0]


_TOKEN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+|\d+|\s+|[^\sA-Za-zÀ-ÖØ-öø-ÿ\d]+")

# "CO 2", "m 2", "H 2 O": een korte letterreeks gevolgd door een los cijfer is
# in een examen bijna altijd een formule of een eenheid waar de pdf een spatie
# in heeft gelegd. Dit staat los van de woordenlijst, want "CO2" hoeft niet in
# het corpus voor te komen om te weten dat het bij elkaar hoort.
_FORMULE = re.compile(r"\b([A-Z][A-Za-z]{0,2}) (\d)\b")


def herstel_spaties(tekst: str, min_freq: int = 8, verhouding: int = 1000,
                    max_paar: int = 5) -> tuple[str, int]:
    """Plakt door de pdf opgebroken woorden weer aan elkaar.

    Geeft (tekst, aantal reparaties) terug. Het aantal hoort gerapporteerd te
    worden: een reparatiestap waarvan je de opbrengst niet kent is een gok.

    `min_freq`: hoe vaak het samengevoegde woord in het corpus moet staan.
    `max_paar`: hoe vaak het paar los mag voorkomen. `verhouding` is een tweede
    grendel daarnaast: het paar mag ook hooguit `1/verhouding` zo vaak los
    voorkomen als aaneen.

    Gemeten op de lijst van 17-08-2026 (60.000 documenten):

        paar              los    aaneen    oordeel
        gr oei              0     2.752    repareren
        conc urrentie       0     1.743    repareren
        reageer t           0       793    repareren
        be langrijk         1    13.959    repareren
        ver der             3    40.243    repareren
        in dien            11    36.704    laten staan
        daar om           131    31.116    laten staan
        over een       13.099     1.805    laten staan

    **Waarom de grens op vijf ligt en niet op een verhouding.** Dat is
    nagemeten in plaats van beredeneerd, met een steekproef
    van honderd echte voorkomens per paar over 397.045 documenten:

        "in zicht"  525 voorkomens, 100 bekeken: allemaal echt Nederlands
                    ("het einde is in zicht", "in zicht komen"). Nul schade.
        "daar om"   526 voorkomens, 100 bekeken: 97 echt ("het gaat daar om",
                    "daar om vragen", "daar om die reden"), 3 twijfelgevallen.
        "in dien"    50 voorkomens, 50 bekeken: ongeveer 90% is oud Nederlands
                    met een naamval ("in dien zin dat", "in dien staat", "in
                    dien voege", "in dien tijd"), niet een opgebroken "indien".
                    Hooguit 10% is echte schade.

    Die laatste is de reden dat een verhouding hier niet werkt. Op papier ziet
    "in dien" (11 los tegen 36.704 aaneen) eruit als schade, en een verhouding
    van 1 op 1.000 zou hem repareren. In werkelijkheid zou dat "in dien zin
    dat" veranderen in "indien zin dat", en dan maak je van negen goede zinnen
    stuk om er één te repareren.

    De les die eronder ligt: een frequentieverhouding zegt iets over hoe zeldzaam
    iets is, niet over of het fout is. Alleen kijken werkt. Elke drempel hier
    hoort met een steekproef onderbouwd te worden en niet met een redenering.
    """
    woorden, paren = _laad()
    if not woorden:
        return tekst, 0

    hersteld = 0
    uit: list[str] = []
    for regel in tekst.split("\n"):
        delen = _TOKEN.findall(regel)
        nieuw: list[str] = []
        i = 0
        while i < len(delen):
            d = delen[i]
            # Patroon: woord, precies één spatie, woord. Niet na een apostrof,
            # want dan is "'t huis" ineens "'thuis".
            if (i + 2 < len(delen) and delen[i + 1] == " "
                    and d[:1].isalpha() and delen[i + 2][:1].isalpha()
                    and not (i and delen[i - 1].endswith(("'", "’")))):
                a, b = d, delen[i + 2]
                n_samen = woorden.get((a + b).lower(), 0)
                n_los = paren.get(f"{a.lower()} {b.lower()}", 0)
                if (n_samen >= min_freq and n_los <= max_paar
                        and n_los * verhouding <= n_samen):
                    nieuw.append(a + b)
                    hersteld += 1
                    i += 3
                    continue
            nieuw.append(d)
            i += 1
        regel = "".join(nieuw)
        regel, n = _FORMULE.subn(r"\1\2", regel)
        hersteld += n
        uit.append(regel)
    return "\n".join(uit), hersteld


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Woordfrequentielijst uit het corpus")
    p.add_argument("--max-docs", type=int, default=120_000)
    p.add_argument("--min-freq", type=int, default=3)
    p.add_argument("--toets", action="store_true",
                   help="alleen laten zien wat de reparatie met een voorbeeld doet")
    a = p.parse_args()
    if a.toets:
        proef = [
            "Zij deden metingen in Limf jorden, een fjord in Denemarken.",
            "Een verzekeringseconoom reageer t op de opkomst van de verzekering.",
            "sprake van monopolistische conc urrentie of van oligopolie",
            "In Limfjorden is weinig getijden beweging, waardoor menging",
            "wordt in het ecosysteem netto veel minder CO 2 vastgelegd",
            "Zij kwamen over een over de prijs en er was in dien geen bezwaar.",
            "de gr oei van zowel het fytoplankton als de mosselen",
            "Ist anbul en de migr atiestromen naar Europa",
        ]
        for r in proef:
            uit, n = herstel_spaties(r)
            vlag = "  " if uit == r else "->"
            print(f"{vlag} {uit}   [{n}]")
    else:
        bouw(max_docs=a.max_docs, min_freq=a.min_freq)
