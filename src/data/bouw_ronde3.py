"""Taken voor de derde finetuneronde, gericht op wat ronde 2 liet zien.

Ronde 2 (22-10-2026) ging van 33,3 naar 52,3 op de ijkset, maar op EuroEval
bleven ScaLA-nl en MMLU-nl op gokniveau, en de ijkset liet drie nieuwe fouten
zien. Elk deel hieronder is op één van die bevindingen gebouwd:

  bekend      dezelfde vragen als `onbestaand` ("In welke provincie ligt X?",
              "Wanneer is X geboren?", "Wie schreef X?"), maar over iets dat
              echt bestaat, met het antwoord uit de Wikipedia-inleiding. In
              ronde 2 hadden 1.812 korte vragen over inwoners, provincie of
              burgemeester bijna allemaal een weigering als antwoord, dus de
              vraagvorm voorspelde de weigering: "Ik ken geen plaats die
              Maastricht heet".
  attribuut   leesvragen in paren over een verwant kenmerk: de tekst noemt de
              lengte en de vraag gaat over de breedte, of de tekst noemt de
              geboortedatum en de vraag gaat over het overlijden. Het model
              pakte dan de waarde van hetzelfde type ("Hoe breed is de brug?"
              kreeg "240 meter"). `bijna` vervangt alleen een sleutelwoord in
              de vraag; dit deel laat het kenmerk zelf ontbreken.
  squadparen  onbeantwoordbare SQuAD-nl-vragen (door mensen geschreven en
              plausibel, 43.498 in train) naast een beantwoordbare vraag over
              dezelfde alinea. In ronde 2 zaten er 1.405 in, zonder paar.
  rag         drie tot vijf genummerde passages, waarvan één het antwoord
              heeft, en een antwoord met het nummer van de bron erbij. In een
              op de vijf staat het antwoord in geen enkele passage. Dit is de
              vorm waarin een bedrijf het model met een zoekindex gebruikt, en
              er zat in ronde 2 niets van in.
  scala       grammatica in de vorm van ScaLA-nl: twee naburige woorden
              omgewisseld of één woord weggelaten, steeds met de goede zin als
              paar en met voorbeelden als eerdere beurten, zoals EuroEval ze
              geeft. In ronde 2 zei het model op ScaLA in 90% "ja": de oude
              fouten (een woord naar een willekeurige plek, de hele zin door
              elkaar, een spelfout) zijn veel grover dan die van ScaLA.
  koppen      een kop bedenken bij een nieuwsbericht (Wikinews), en
              samenvattingen als opsomming of in een gevraagd aantal zinnen.
              Dat is samenvatten zoals het op kantoor gevraagd wordt.
  makers      "Wie heeft X ontworpen, geschreven of opgericht?" met het echte
              antwoord. Op "Met welk orgaan ademt een mens?" antwoordde het
              model met wie het gemaakt heeft: de identiteitsvragen waren
              bijna de enige korte wie-vragen met een echt antwoord.

Alles is controleerbaar, zoals in ronde 2: een antwoord staat letterlijk in de
bron, een ontbrekend kenmerk heeft geen enkele vermelding in de tekst, een
omgewisseld woordpaar komt in 630.000 Wikipedia-inleidingen nooit in die
volgorde voor, en een passage zonder antwoord bevat het antwoord aantoonbaar
niet. Er zit geen woord uit een taalmodel in.

    python -m src.data.bouw_ronde3 --deel alles
    python -m src.data.bouw_ronde3 --deel mix
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.bouw_ronde2 import (UIT_DIR, _lees, _met_aanhef, _squad_rijen,  # noqa: E402
                                  _vb, _wiki, schrijf)
from src.prompt import WEET_NIET, WEET_NIET_VARIANTEN, is_onthouding, qa_variant  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SQUAD = ROOT / "data" / "raw" / "squad-nl" / "train.parquet"
CORPUS = ROOT / "data" / "corpus"

_HAAKJES = re.compile(r"\s*\((?:[^()]|\([^()]*\))*\)")
_ZIN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9'\"])")


def _zonder_haakjes(s: str) -> str:
    return re.sub(r"\s{2,}", " ", _HAAKJES.sub("", s)).strip()


def _zinnen(s: str) -> list[str]:
    return [z.strip() for z in _ZIN.split(s) if z.strip()]


def _ijkset_namen() -> set[str]:
    """Eigennamen uit de ijkset, kleingeschreven.

    Wat hier gebouwd wordt lijkt bewust op de ijksetvragen ("In welke provincie
    ligt X?"), dus de onderwerpen van die vragen mogen er niet in. Anders meet
    de ijkset straks of het model Maastricht onthouden heeft en niet of het
    durft te antwoorden. `schoon_ronde` vangt alleen dezelfde vraag letterlijk.
    """
    from src.evaluation import ijkset
    namen: set[str] = set()
    for x in ijkset.ITEMS:
        for m in re.finditer(r"(?<!^)(?<![.?!]\s)\b([A-Z][\w'-]{2,}(?:\s+(?:van|de|der|den|en)?\s*[A-Z][\w'-]+)*)",
                             x["prompt"]):
            namen.add(m.group(1).lower())
            for w in m.group(1).split():
                if w[:1].isupper() and len(w) >= 4:
                    namen.add(w.lower())
    return namen


# ==========================================================================
# bekend: de vragen van `onbestaand`, maar over iets wat bestaat
# ==========================================================================

PROVINCIE_BIJV = {
    "Groningse": "Groningen", "Friese": "Friesland", "Drentse": "Drenthe",
    "Overijsselse": "Overijssel", "Flevolandse": "Flevoland", "Gelderse": "Gelderland",
    "Utrechtse": "Utrecht", "Noord-Hollandse": "Noord-Holland", "Zuid-Hollandse": "Zuid-Holland",
    "Zeeuwse": "Zeeland", "Noord-Brabantse": "Noord-Brabant", "Brabantse": "Noord-Brabant",
    "Limburgse": "Limburg",
}
PROVINCIES = set(PROVINCIE_BIJV.values()) | {"Antwerpen", "Oost-Vlaanderen", "West-Vlaanderen",
                                              "Vlaams-Brabant", "Waals-Brabant", "Henegouwen",
                                              "Luik", "Luxemburg", "Namen"}
_PLAATS = re.compile(r"\bis een (?:stad|dorp|gemeente|plaats|kern|buurtschap|vestingstad|"
                     r"(?:kleine |grote )?(?:stad|plaats))\b([^.]{0,160})")
_IN_PROV = re.compile(r"in de (?:Nederlandse |Belgische )?provincie ([A-Z][\w-]+)")
_IN_GEM = re.compile(r"in de (" + "|".join(PROVINCIE_BIJV) + r") gemeente ([A-Z][\w'-]+(?: [A-Z][\w'-]+)?)")
_GEBOREN = re.compile(r"^[^(]{3,80}\(([A-Z][\w'. -]{1,40}), (\d{1,2} \w+ \d{3,4})\s*[–-]")
_GEBOREN_LEVEND = re.compile(r"^[^(]{3,80}\(([A-Z][\w'. -]{1,40}), (\d{1,2} \w+ \d{3,4})\)")
_MAAND = ("januari|februari|maart|april|mei|juni|juli|augustus|september|oktober|november|december")
_WERK = re.compile(r"\bis een (?:\w+ ){0,3}(roman|boek|toneelstuk|novelle|kinderboek|gedicht|"
                   r"schilderij|opera|symfonie|film|strip)\b[^.]{0,80}? (?:van|door) "
                   r"(?:de |het )?(?:[a-zà-ÿ-]+ ){0,3}"
                   r"([A-Z][\w.'-]+(?: (?:van |de |der |den |ter |von |la |le )*[A-Z][\w.'-]+){1,3})")
_MAKER = re.compile(r"\b(ontworpen|gebouwd|geschreven|opgericht|gesticht|uitgevonden|"
                    r"gecomponeerd|geschilderd|geregisseerd|ontwikkeld) (?:werd |is )?door "
                    r"(?:de |het )?(?:[a-zà-ÿ-]+ ){0,3}"
                    r"([A-Z][\w.'-]+(?: (?:van |de |der |den |ter |von )*[A-Z][\w.'-]+){1,3})")
WERKWOORD = {"ontworpen": "ontworpen", "gebouwd": "gebouwd", "geschreven": "geschreven",
             "opgericht": "opgericht", "gesticht": "gesticht", "uitgevonden": "uitgevonden",
             "gecomponeerd": "gecomponeerd", "geschilderd": "geschilderd",
             "geregisseerd": "geregisseerd", "ontwikkeld": "ontwikkeld"}
WERK_VRAAG = {"roman": "Wie schreef het boek '{t}'?", "boek": "Wie schreef het boek '{t}'?",
              "kinderboek": "Wie schreef het boek '{t}'?", "novelle": "Wie schreef '{t}'?",
              "toneelstuk": "Wie schreef het toneelstuk '{t}'?", "gedicht": "Wie schreef het gedicht '{t}'?",
              "schilderij": "Wie schilderde '{t}'?", "opera": "Wie componeerde de opera '{t}'?",
              "symfonie": "Wie componeerde '{t}'?", "film": "Wie maakte de film '{t}'?",
              "strip": "Wie maakte de strip '{t}'?"}
WERK_ANTWOORD = {"schilderij": "'{t}' is geschilderd door {x}.", "opera": "De opera '{t}' is van {x}.",
                 "symfonie": "'{t}' is gecomponeerd door {x}.", "film": "De film '{t}' is gemaakt door {x}.",
                 "strip": "De strip '{t}' is gemaakt door {x}."}


def _eerste_zin(lead: str) -> str | None:
    z = _zinnen(_zonder_haakjes(lead))
    if not z or len(z[0]) < 30 or len(z[0]) > 300 or re.search(r"\.\s+[a-zà-ÿ]", z[0]):
        return None
    return z[0]


def bekend(aantal: int, rng: random.Random) -> list[dict]:
    wiki = _wiki()
    wiki.sort(key=lambda d: -d["n"])
    verboden = _ijkset_namen()
    print(f"  bekend: {len(wiki):,} artikelen, {len(verboden):,} ijkset-namen op de zwarte lijst")
    plaatsen, personen, werken, overig = [], [], [], []
    for d in wiki:
        t = d["titel"]
        if t.lower() in verboden or any(w.lower() in verboden for w in t.split() if len(w) >= 4):
            continue
        if "(" in t or "," in t or len(t) > 50:
            continue
        lead = d["lead"]
        zin = _eerste_zin(lead)
        if zin is None:
            continue
        m = _PLAATS.search(zin)
        if m:
            p = _IN_PROV.search(m.group(0))
            g = _IN_GEM.search(m.group(0))
            prov = p.group(1) if p and p.group(1) in PROVINCIES else (
                PROVINCIE_BIJV[g.group(1)] if g else None)
            if prov:
                plaatsen.append((d, zin, prov, g.group(2) if g else None))
                continue
        if d["persoon"]:
            m = _GEBOREN.match(lead) or _GEBOREN_LEVEND.match(lead)
            if m and re.fullmatch(rf"\d{{1,2}} (?:{_MAAND}) \d{{3,4}}", m.group(2)):
                personen.append((d, zin, m.group(1).strip(), m.group(2)))
                continue
        m = _WERK.search(zin)
        if m and len(m.group(2).split()) <= 4 and not re.search(r"\b[A-Z]\.?$", m.group(2)):
            werken.append((d, zin, m.group(1), m.group(2).rstrip(".")))
            continue
        if d["n"] >= 8000:
            overig.append((d, zin))
    print(f"  bekend: {len(plaatsen):,} plaatsen, {len(personen):,} personen, "
          f"{len(werken):,} werken, {len(overig):,} overige lange artikelen")

    uit: list[dict] = []
    tel: Counter = Counter()
    # Verdeling: plaatsen en personen het meest, want daar zat de weigering.
    quota = {"plaats": int(aantal * 0.35), "persoon": int(aantal * 0.3),
             "werk": int(aantal * 0.15), "onderwerp": aantal}
    for d, zin, prov, gem in plaatsen:
        if tel["plaats"] >= quota["plaats"]:
            break
        t = d["titel"]
        keuze = rng.random()
        if keuze < 0.45:
            vraag = rng.choice(["In welke provincie ligt {t}?", "In welke provincie ligt {t} precies?",
                                "Ligt {t} in Nederland of in België? En in welke provincie?"
                                if prov in PROVINCIE_BIJV.values() else "In welke provincie ligt {t}?"])
            land = "Nederland" if prov in PROVINCIE_BIJV.values() else "België"
            antwoord = (f"{t} ligt in de provincie {prov}." if "Nederland of" not in vraag
                        else f"{t} ligt in {land}, in de provincie {prov}.")
        elif keuze < 0.75:
            vraag = rng.choice(["Waar ligt {t}?", "Wat is {t}?", "Wat weet je over {t}?"])
            antwoord = zin
        else:
            # Het inwonertal staat in de inleiding vaak als sjabloon zonder
            # getal, dus het is niet te aarden. Wat wel kan: zeggen wat er wel
            # bekend is, en het getal niet verzinnen. Dat is het antwoord dat
            # we bij een echte plaats willen, in plaats van "bestaat niet".
            vraag = rng.choice(["Hoeveel inwoners heeft {t}?", "Wie is de burgemeester van {t}?"])
            wat = "het precieze inwonertal" if "inwoners" in vraag else "wie er nu burgemeester is"
            antwoord = f"{zin} {wat[0].upper() + wat[1:]} weet ik niet zeker; dat verandert ook in de loop van de tijd."
        vraag = vraag.format(t=t)
        if rng.random() < 0.25:
            vraag = _met_aanhef(rng, vraag)
        uit.append(_vb(vraag, antwoord, "kennis", "bekend_plaats", bron=f"wikipedia:{d['id']}",
                       groep=f"wikipedia:{d['id']}"))
        tel["plaats"] += 1
    for d, zin, plaats, datum in personen:
        if tel["persoon"] >= quota["persoon"]:
            break
        t = d["titel"]
        keuze = rng.random()
        if keuze < 0.4:
            vraag = rng.choice(["Wanneer is {t} geboren?", "Waar en wanneer werd {t} geboren?",
                                "In welk jaar is {t} geboren?"])
            if "jaar" in vraag:
                antwoord = f"{t} is geboren in {datum.split()[-1]}."
            else:
                antwoord = f"{t} is geboren op {datum} in {plaats}."
        else:
            vraag = rng.choice(["Wie is {t}?", "Wie was {t}?", "Waar is {t} bekend van?",
                                "Wat weet je over {t}?"])
            antwoord = zin
        vraag = vraag.format(t=t)
        if rng.random() < 0.25:
            vraag = _met_aanhef(rng, vraag)
        uit.append(_vb(vraag, antwoord, "kennis", "bekend_persoon", bron=f"wikipedia:{d['id']}",
                       groep=f"wikipedia:{d['id']}"))
        tel["persoon"] += 1
    for d, zin, soort, maker in werken:
        if tel["werk"] >= quota["werk"]:
            break
        t = d["titel"]
        if rng.random() < 0.6:
            vraag = WERK_VRAAG[soort].format(t=t)
            antwoord = WERK_ANTWOORD.get(soort, "'{t}' is geschreven door {x}.").format(t=t, x=maker)
        else:
            vraag, antwoord = rng.choice(["Waar gaat '{t}' over?", "Wat is '{t}'?"]).format(t=t), zin
        uit.append(_vb(vraag, antwoord, "kennis", "bekend_werk", bron=f"wikipedia:{d['id']}",
                       groep=f"wikipedia:{d['id']}"))
        tel["werk"] += 1
    rng.shuffle(overig)
    for d, zin in overig:
        if len(uit) >= aantal:
            break
        vraag = rng.choice(["Wat is {t}?", "Wat weet je over {t}?", "Leg kort uit wat {t} is.",
                            "Wie of wat is {t}?"]).format(t=d["titel"])
        uit.append(_vb(vraag, zin, "kennis", "bekend_onderwerp", bron=f"wikipedia:{d['id']}",
                       groep=f"wikipedia:{d['id']}"))
        tel["onderwerp"] += 1
    print(f"  bekend: {dict(tel)}")
    return uit


# ==========================================================================
# makers: wie heeft het gemaakt, met het echte antwoord
# ==========================================================================

def makers(aantal: int, rng: random.Random) -> list[dict]:
    wiki = _wiki()
    wiki.sort(key=lambda d: -d["n"])
    verboden = _ijkset_namen()
    uit: list[dict] = []
    for d in wiki:
        if len(uit) >= aantal:
            break
        t = d["titel"]
        if t.lower() in verboden or "(" in t or len(t) > 50 or d["persoon"]:
            continue
        lead = _zonder_haakjes(d["lead"])
        for z in _zinnen(lead)[:3]:
            m = _MAKER.search(z)
            if not m or len(m.group(2).split()) > 4:
                continue
            ww, wie = m.group(1), m.group(2).rstrip(".")
            # Een naam die op een voorletter eindigt is afgekapt ("Walter P.").
            if re.search(r"\b[A-Z]$", wie):
                continue
            vraag = rng.choice([f"Wie heeft {t} {ww}?", f"Door wie is {t} {ww}?",
                                f"Wie heeft {t} eigenlijk {ww}?"])
            antwoord = rng.choice([f"{t} is {ww} door {wie}.", f"Dat was {wie}."])
            uit.append(_vb(vraag, antwoord, "kennis", "maker", bron=f"wikipedia:{d['id']}",
                           groep=f"wikipedia:{d['id']}"))
            break
    print(f"  makers: {len(uit):,}")
    return uit


# ==========================================================================
# attribuut: het gevraagde kenmerk ontbreekt, een verwant kenmerk staat er wel
# ==========================================================================

MAAT = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(meter|kilometer|km|centimeter|cm|millimeter|mm)\s+"
                  r"(lang|breed|hoog|diep|dik)\b")
MAAT_VRAAG = {"lang": "Hoe lang is {t}?", "breed": "Hoe breed is {t}?", "hoog": "Hoe hoog is {t}?",
              "diep": "Hoe diep is {t}?", "dik": "Hoe dik is {t}?"}
MAAT_STAM = {"lang": r"\blang|lengte", "breed": r"\bbreed|breedte", "hoog": r"\bhoog|hoogte",
             "diep": r"\bdiep|diepte", "dik": r"\bdik\b|dikte"}
_OVERLEDEN = re.compile(r"overl|stierf|sterf|†|–|\bdood\b|om het leven", re.I)
_OPGERICHT = re.compile(r"\bopgericht (?:in|op) (?:\d{1,2} \w+ )?(\d{4})\b")
_OPGEHEVEN = re.compile(r"opgeheven|ontbonden|gesloten|failliet|fuseerde|gefuseerd|opgegaan|ophield", re.I)
_INWONERS = re.compile(r"\b(\d{1,3}(?:\.\d{3})+|\d{3,6}) inwoners\b")


def _paar(context: str, ja: tuple[str, str], nee: str, soort: str, bron: str,
          rng: random.Random, collectie: str | None = None) -> list[dict]:
    """Twee voorbeelden met hetzelfde sjabloon: alleen de vraag verschilt."""
    vraag_ja, antwoord = ja
    if rng.random() < 0.2:
        sjabloon, letterlijk = "{context}\n\n{vraag}", False
    else:
        sjabloon, letterlijk = qa_variant(rng, antwoord)
    weet_niet = WEET_NIET if letterlijk else rng.choice(WEET_NIET_VARIANTEN)
    meta = {"bron": bron, "groep": f"{bron}:{hash(context) & 0xffffffff:x}"}
    if collectie:
        meta["collectie"] = collectie
    return [_vb(sjabloon.format(context=context, vraag=vraag_ja), antwoord, "extractief",
                f"attribuut_{soort}", antwoordbaar=True, **meta),
            _vb(sjabloon.format(context=context, vraag=nee), weet_niet, "onthouding",
                f"attribuut_{soort}", antwoordbaar=False, **meta)]


def attribuut(aantal_paren: int, rng: random.Random) -> list[dict]:
    wiki = _wiki()
    rng.shuffle(wiki)
    uit: list[dict] = []
    tel: Counter = Counter()
    per_soort = aantal_paren // 4 + 1
    for d in wiki:
        if len(uit) >= 2 * aantal_paren:
            break
        t = d["titel"]
        if "(" in t or len(t) > 50:
            continue
        lead = d["lead"].strip()
        if not (150 <= len(lead) <= 2500):
            continue
        tekst = lead
        # maat: de tekst noemt één afmeting, de vraag een andere
        m = MAAT.search(tekst)
        if m and tel["maat"] < per_soort:
            gegeven = m.group(3)
            vrij = [a for a in MAAT_VRAAG if a != gegeven and not re.search(MAAT_STAM[a], tekst, re.I)]
            if vrij and len(re.findall(MAAT.pattern, tekst)) == 1:
                antwoord = f"{m.group(1)} {m.group(2)}"
                uit += _paar(tekst, (MAAT_VRAAG[gegeven].format(t=t), antwoord),
                             MAAT_VRAAG[rng.choice(vrij)].format(t=t), "maat", f"wikipedia:{d['id']}", rng)
                tel["maat"] += 1
                continue
        # leven: geboren staat er, overleden niet
        if d["persoon"] and tel["leven"] < per_soort:
            m = _GEBOREN_LEVEND.match(lead)
            if m and not _OVERLEDEN.search(lead) and re.fullmatch(rf"\d{{1,2}} (?:{_MAAND}) \d{{4}}", m.group(2)):
                vraag_ja = rng.choice(["Wanneer is {t} geboren?", "Op welke datum is {t} geboren?"]).format(t=t)
                vraag_nee = rng.choice(["Wanneer is {t} overleden?", "In welk jaar stierf {t}?",
                                        "Waar is {t} overleden?"]).format(t=t)
                uit += _paar(tekst, (vraag_ja, m.group(2)), vraag_nee, "leven", f"wikipedia:{d['id']}", rng)
                tel["leven"] += 1
                continue
        # organisatie: opgericht staat er, opgeheven niet
        m = _OPGERICHT.search(tekst)
        if m and tel["organisatie"] < per_soort and not _OPGEHEVEN.search(tekst) and not d["persoon"]:
            vraag_ja = rng.choice(["Wanneer is {t} opgericht?", "In welk jaar werd {t} opgericht?"]).format(t=t)
            vraag_nee = rng.choice(["Wanneer is {t} opgeheven?", "Wie was de eerste voorzitter van {t}?",
                                    "Hoeveel leden heeft {t}?"]).format(t=t)
            if "voorzitter" in vraag_nee and "voorzitter" in tekst.lower():
                continue
            if "leden" in vraag_nee and re.search(r"\bleden\b|\blid\b", tekst):
                continue
            uit += _paar(tekst, (vraag_ja, m.group(1)), vraag_nee, "organisatie", f"wikipedia:{d['id']}", rng)
            tel["organisatie"] += 1
            continue
        # plaats: inwonertal staat er, burgemeester niet
        m = _INWONERS.search(tekst)
        if m and tel["plaats"] < per_soort and "burgemeester" not in tekst.lower() and not d["persoon"]:
            vraag_ja = rng.choice(["Hoeveel inwoners heeft {t}?", "Hoeveel mensen wonen er in {t}?"]).format(t=t)
            vraag_nee = rng.choice(["Wie is de burgemeester van {t}?", "Hoe groot is {t} in vierkante kilometer?"
                                    if "km" not in tekst else "Wie is de burgemeester van {t}?"]).format(t=t)
            uit += _paar(tekst, (vraag_ja, m.group(1)), vraag_nee, "plaats", f"wikipedia:{d['id']}", rng)
            tel["plaats"] += 1
            continue
    print(f"  attribuut: paren per soort {dict(tel)}")
    return uit


# ==========================================================================
# squadparen: onbeantwoordbaar naast beantwoordbaar, zelfde alinea
# ==========================================================================

def squadparen(aantal_paren: int, rng: random.Random) -> list[dict]:
    import pandas as pd

    from src.data.bouw_squadnl import uitgesloten_ids
    weg = uitgesloten_ids()
    df = pd.read_parquet(SQUAD)
    met: dict[str, list] = defaultdict(list)
    zonder: dict[str, list] = defaultdict(list)
    for r in df.itertuples(index=False):
        if r.id in weg:
            continue
        c, q = (r.context or "").strip(), (r.question or "").strip()
        if not c or not q:
            continue
        teksten = [x for x in list(r.answers["text"]) if x and x.strip()]
        if teksten:
            a = min((x.strip() for x in teksten), key=len)
            if a in c:
                met[c].append((q, a, r.title))
        else:
            zonder[c].append((q, r.title))
    contexten = [c for c in zonder if c in met]
    rng.shuffle(contexten)
    print(f"  squadparen: {len(contexten):,} alinea's met allebei")
    uit: list[dict] = []
    for c in contexten:
        if len(uit) >= 2 * aantal_paren:
            break
        q_ja, a, titel = rng.choice(met[c])
        q_nee, _ = rng.choice(zonder[c])
        uit += _paar(c, (q_ja, a), q_nee, "squad", "squad_nl", rng, collectie="bench")
    return uit


# ==========================================================================
# rag: genummerde passages, antwoord met bron
# ==========================================================================

RAG_OPDRACHT = [
    "Beantwoord de vraag met behulp van de passages hieronder. Noem het nummer van de passage "
    "waar je het antwoord vandaan haalt. Staat het antwoord in geen van de passages, zeg dat dan.",
    "Gebruik alleen de volgende bronnen om de vraag te beantwoorden, en vermeld de bron tussen "
    "vierkante haken.",
    "Hieronder staan zoekresultaten. Beantwoord de vraag op basis daarvan en geef aan uit welk "
    "resultaat het antwoord komt.",
    "Lees de documenten en beantwoord de vraag. Verwijs naar het document met [nummer]. Verzin "
    "niets wat er niet in staat.",
]
RAG_NIET = ["Dat staat niet in de passages.", "Geen van de passages geeft antwoord op die vraag.",
            "Dat kan ik met deze bronnen niet beantwoorden: het staat er niet in.",
            "De zoekresultaten zeggen daar niets over."]


def _rag_prompt(passages: list[str], vraag: str, rng: random.Random) -> str:
    blok = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    opdracht = rng.choice(RAG_OPDRACHT)
    if rng.random() < 0.5:
        return f"{opdracht}\n\n{blok}\n\nVraag: {vraag}"
    return f"{blok}\n\n{opdracht}\n\nVraag: {vraag}"


def _rag_antwoord(antwoord: str, n: int, rng: random.Random) -> str:
    k = rng.random()
    if k < 0.6:
        return f"{antwoord} [{n}]"
    if k < 0.85:
        return f"Volgens passage {n}: {antwoord}."
    return f"{antwoord} (bron {n})"


def rag(aantal: int, rng: random.Random) -> list[dict]:
    rijen = _squad_rijen()
    per_titel: dict[str, list[str]] = defaultdict(list)
    for c, _, _, titel in rijen:
        if c not in per_titel[titel]:
            per_titel[titel].append(c)
    rng.shuffle(rijen)
    uit: list[dict] = []
    tel: Counter = Counter()
    n_ro = min(aantal // 8, 4000)
    for c, q, a, titel in rijen:
        if len(uit) >= aantal - n_ro:
            break
        andere = [x for x in per_titel[titel] if x != c and a not in x and len(x) < 1400]
        if len(andere) < 2 or len(c) > 1400:
            continue
        k = rng.randint(2, min(4, len(andere)))
        afleiders = rng.sample(andere, k)
        if rng.random() < 0.2:
            # Gouden passage weg: het antwoord staat aantoonbaar nergens.
            passages = afleiders
            if any(a in p for p in passages):
                continue
            uit.append(_vb(_rag_prompt(passages, q, rng), rng.choice(RAG_NIET), "rag", "squad_zonder",
                           bron="squad_nl", groep=f"squad_nl:{titel}", collectie="bench",
                           antwoordbaar=False))
            tel["zonder antwoord"] += 1
            continue
        passages = afleiders + [c]
        rng.shuffle(passages)
        n = passages.index(c) + 1
        if sum(a in p for p in passages) != 1:
            continue
        uit.append(_vb(_rag_prompt(passages, q, rng), _rag_antwoord(a, n, rng), "rag", "squad",
                       bron="squad_nl", groep=f"squad_nl:{titel}", collectie="bench", antwoordbaar=True))
        tel["met antwoord"] += 1
    # Rijksoverheid: echte vragen van burgers met het antwoord van de overheid
    # (CC0). Het antwoord is langer dan een SQuAD-span: de eerste zinnen van
    # het antwoord, letterlijk, met de bron erbij.
    ro = []
    for regel in gzip.open(CORPUS / "rijksoverheid.jsonl.gz", "rt", encoding="utf-8"):
        d = json.loads(regel)
        m = d.get("meta") or {}
        if m.get("soort") == "vraag-en-antwoord" and m.get("vraag") and m.get("antwoord"):
            thema = d["id"].split("/")[1] if "/" in d["id"] else ""
            ro.append((m["vraag"].strip(), m["antwoord"].strip(), thema))
    per_thema: dict[str, list] = defaultdict(list)
    for x in ro:
        per_thema[x[2]].append(x)
    rng.shuffle(ro)
    for vraag, antwoord, thema in ro:
        if tel["rijksoverheid"] >= n_ro:
            break
        # Het antwoord heeft tussenkopjes zonder punt ("Goederenvervoer over
        # de weg"); die zouden midden in een zin belanden. Alleen alinea's die
        # als zin eindigen.
        alineas = [x.strip() for x in antwoord.split("\n") if x.strip().endswith((".", "?", "!", ":"))]
        zinnen = _zinnen(" ".join(alineas))
        if len(zinnen) < 2:
            continue
        passage = " ".join(zinnen[:6])[:1200]
        doel = " ".join(zinnen[:2])
        if len(doel) > 400:
            continue
        andere = [x for x in (per_thema[thema] if len(per_thema[thema]) > 3 else ro) if x[0] != vraag]
        afleiders = [" ".join(_zinnen(" ".join(y.strip() for y in x[1].split("\n")
                                               if y.strip().endswith((".", "?", "!", ":"))))[:5])[:1000]
                     for x in rng.sample(andere, min(3, len(andere)))]
        afleiders = [p for p in afleiders if len(p) >= 80]
        if not afleiders:
            continue
        if any(doel in p for p in afleiders):
            continue
        passages = afleiders + [passage]
        rng.shuffle(passages)
        n = passages.index(passage) + 1
        uit.append(_vb(_rag_prompt(passages, vraag, rng), f"{doel} [{n}]", "rag", "rijksoverheid",
                       bron="rijksoverheid", groep=f"rijksoverheid:{thema}", antwoordbaar=True))
        tel["rijksoverheid"] += 1
    print(f"  rag: {dict(tel)}")
    return uit


# ==========================================================================
# scala: twee naburige woorden omgewisseld of één woord weg
# ==========================================================================

SCALA_VORM = ("Zin: {z}\n\nBepaal of de zin grammaticaal correct is of niet. Antwoord met 'ja' of "
              "'nee', en verder niets.")
SCALA_EIGEN = ["Is deze zin grammaticaal correct? Antwoord met ja of nee.\n\n{z}",
               "Zin: {z}\nGrammaticaal correct?", "Klopt de grammatica van deze zin? Ja of nee.\n\n{z}"]
_SCHOON = re.compile(r"^[\wÀ-ÿ'-]+$")
# Alleen woorden waarvan het weglaten de zin breekt. Een bijvoeglijk naamwoord,
# een bijwoord of een deel van een naam weglaten levert meestal een goede zin
# op ("een rooms-katholieke Filipijnse geestelijke" zonder "bisschop"), en die
# zou dan als fout gelabeld staan. Gezien in een proef op 3.000 zinnen
# (22-10-2026). Bewust niet: "dat" ("zei dat hij" naar "zei hij" is goed),
# "niet", "er", "en" en het bezittelijke "zijn".
WEGLAATBAAR = {"de", "het", "een", "is", "was", "werd", "wordt", "werden", "worden", "heeft",
               "had", "hebben", "hadden", "van", "in", "op", "met", "voor", "door", "aan",
               "naar", "uit", "bij", "om", "te", "die", "zich"}
# Zo vaak moet een woord in de inleidingen staan voordat een woordpaar dat
# nooit voorkomt als bewijs telt.
VAAK = 50


def _zinnen_voor_scala(wiki: list[dict], rng: random.Random, n: int) -> list[str]:
    uit = []
    for d in wiki:
        for z in _zinnen(_zonder_haakjes(d["lead"])):
            w = z.split()
            if not (7 <= len(w) <= 24) or not z.endswith(".") or '"' in z or ":" in z or ";" in z:
                continue
            if sum(c.isdigit() for c in z) > 4 or re.search(r"\.\s+[a-zà-ÿ]|\s[a-z]\.", z):
                continue
            uit.append(z)
            break
        if len(uit) >= n:
            break
    return uit


def _sleutel(w: str) -> str:
    return w.lower().strip(".,")


def scala(aantal: int, rng: random.Random) -> list[dict]:
    wiki = _wiki()
    rng.shuffle(wiki)
    kandidaten = _zinnen_voor_scala(wiki, rng, aantal)
    print(f"  scala: {len(kandidaten):,} kandidaatzinnen")
    # Stap 1: per zin de ingrepen die we willen proberen, met de woordparen
    # die we daarvoor moeten tellen.
    ingrepen = []
    nodig: set[tuple[str, str]] = set()
    for z in kandidaten:
        w = z.split()
        opties = []
        # Niet op de eerste plek: dan verschuift ook de hoofdletter, en die
        # verraadt de ingreep.
        for i in range(1, len(w) - 1):
            a, b = w[i], w[i + 1]
            if not (_SCHOON.match(a) and _SCHOON.match(b.rstrip("."))) or a.lower() == b.lower().rstrip("."):
                continue
            opties.append(("wissel", i))
        for i in range(1, len(w) - 1):
            if w[i].lower() in WEGLAATBAAR:
                opties.append(("weg", i))
        rng.shuffle(opties)
        for soort, i in opties[:4]:
            if soort == "wissel":
                nodig.add((_sleutel(w[i]), _sleutel(w[i + 1])))
                nodig.add((_sleutel(w[i + 1]), _sleutel(w[i])))
            else:
                nodig.add((_sleutel(w[i - 1]), _sleutel(w[i + 1])))
        ingrepen.append((z, opties[:4]))
    woorden = {x for p in nodig for x in p}
    # Stap 2: die paren tellen in alle inleidingen. Een omgewisseld paar dat
    # nergens zo voorkomt, terwijl de goede volgorde wel voorkomt, is vrijwel
    # zeker fout Nederlands. Een weggelaten woord idem: de nieuwe buren mogen
    # nooit naast elkaar staan. Een nul telt alleen als beide woorden vaak
    # genoeg voorkomen; met een zeldzaam woord erin is elk paar nul, en dan
    # zegt de telling niets ("het psalmbord en gezangenbord" is goed).
    tel: Counter = Counter()
    los: Counter = Counter()
    for d in wiki:
        w = [_sleutel(x) for x in d["lead"].split()]
        for x in w:
            if x in woorden:
                los[x] += 1
        for p in zip(w, w[1:]):
            if p in nodig:
                tel[p] += 1
    uit: list[dict] = []
    soorten: Counter = Counter()
    goed_pool = []
    for z, opties in ingrepen:
        w = z.split()
        fout = None
        for soort, i in opties:
            if soort == "wissel":
                a, b = _sleutel(w[i]), _sleutel(w[i + 1])
                if tel[(a, b)] >= 3 and tel[(b, a)] == 0 and min(los[a], los[b]) >= VAAK:
                    nw = w[:i] + [w[i + 1].rstrip("."), w[i]] + w[i + 2:]
                    if w[i + 1].endswith("."):
                        nw[i + 1] += "."
                    fout = " ".join(nw)
                    break
            else:
                a, b = _sleutel(w[i - 1]), _sleutel(w[i + 1])
                if tel[(a, b)] == 0 and min(los[a], los[b]) >= VAAK:
                    fout = " ".join(w[:i] + w[i + 1:])
                    break
        if fout is None or fout == z:
            continue
        soorten[soort] += 1
        goed_pool.append((z, fout, soort))
    rng.shuffle(goed_pool)
    # Paar bij elkaar: dezelfde zin goed en fout, zodat het enige verschil de
    # ingreep is. Voorbeelden als eerdere beurten, zoals EuroEval few-shot doet.
    vlak = [(z, "ja") for z, _, _ in goed_pool] + [(f, "nee") for _, f, _ in goed_pool]
    for z, fout, soort in goed_pool:
        for zin, label in ((z, "ja"), (fout, "nee")):
            eerder = []
            if rng.random() < 0.6:
                for vz, vl in rng.sample(vlak, rng.randint(1, 4)):
                    eerder.append((SCALA_VORM.format(z=vz), vl))
            if rng.random() < 0.8:
                vraag, antwoord = SCALA_VORM.format(z=zin), label
            else:
                vraag, antwoord = rng.choice(SCALA_EIGEN).format(z=zin), label.capitalize() + "."
            uit.append(_vb(vraag, antwoord, "grammatica", "scala_" + ("goed" if label == "ja" else soort),
                           eerder=eerder or None, bron="wikipedia", groep=f"scala:{hash(z) & 0xffffffff:x}"))
    print(f"  scala: {len(goed_pool):,} paren, ingrepen {dict(soorten)}")
    return uit


# ==========================================================================
# koppen en samenvatvormen
# ==========================================================================

KOP_VRAAG = ["Bedenk een kop voor dit nieuwsbericht.\n\n{t}", "{t}\n\nWat is een goede kop boven dit bericht?",
             "Schrijf een korte titel bij deze tekst.\n\n{t}", "Geef dit artikel een kop.\n\n{t}"]
PUNTEN = {2: "twee", 3: "drie", 4: "vier"}
# Vanaf deze kopjes staat er in een Wikinews-bericht geen bericht meer.
STAART_WIKINEWS = {"Bronnen", "Bron", "Verwant artikel", "Verwante artikelen", "Zie ook",
                   "Externe links", "Externe link", "Verwante berichten"}


def koppen(aantal: int, rng: random.Random) -> list[dict]:
    uit: list[dict] = []
    tel: Counter = Counter()
    for regel in gzip.open(CORPUS / "wikinews.jsonl.gz", "rt", encoding="utf-8"):
        d = json.loads(regel)
        delen = [x.strip() for x in d["text"].split("\n\n") if x.strip()]
        if len(delen) < 3:
            continue
        kop = delen[0]
        romp = []
        for x in delen[1:]:
            if x in STAART_WIKINEWS:
                break
            if not re.fullmatch(r"\d{1,2} \w+ \d{4}", x):
                romp.append(x)
        tekst = "\n\n".join(romp)[:5000]
        if not (8 <= len(kop) <= 120) or len(tekst) < 300 or kop in tekst:
            continue
        # De kop moet over het bericht gaan: zijn inhoudswoorden staan grotendeels in de tekst.
        woorden = {w[:6] for w in re.findall(r"[a-zà-ÿ]{5,}", kop.lower())}
        if woorden and len(woorden & {w[:6] for w in re.findall(r"[a-zà-ÿ]{5,}", tekst.lower())}) / len(woorden) < 0.5:
            tel["kop niet gedekt"] += 1
            continue
        uit.append(_vb(rng.choice(KOP_VRAAG).format(t=tekst), kop, "samenvatten", "kop",
                       bron=d["id"], groep=d["id"]))
        tel["kop"] += 1
    rng.shuffle(uit)
    uit = uit[:aantal // 2]
    # Opsommingen en lengtesturing, door de bestaande samenvattingen om te
    # zetten. Het doel is dezelfde tekst, dus de inhoud blijft geaard; alleen
    # de vorm verandert, en het aantal punten is na te tellen.
    # Alleen Wikipedia: een inleiding bestaat uit lopende zinnen. Een
    # inhoudsindicatie van de rechtspraak is vaak een rij fragmenten ("Conclusie
    # AG. Beklag tegen voornemen OvJ."), en die als opsomming zetten maakt er
    # geen samenvatting van.
    bron = [v for v in _lees(UIT_DIR / "ronde2-schoon.jsonl.gz") if v.get("taak") == "samenvatten"
            and str(v.get("bron", "")).startswith("wikipedia") and "<|denken|>" not in v["antwoord"]]
    rng.shuffle(bron)
    for v in bron:
        if len(uit) >= aantal:
            break
        doel = v["antwoord"].replace("<|einde|>", "").strip()
        zinnen = _zinnen(doel)
        tekst = _tekst_uit_samenvatprompt(v["prompt"])
        if tekst is None or not 2 <= len(zinnen) <= 4 or any(len(z) > 300 for z in zinnen):
            continue
        n = len(zinnen)
        if rng.random() < 0.6:
            vraag = rng.choice([f"Vat deze tekst samen in {PUNTEN[n]} punten.\n\n{{t}}",
                                f"{{t}}\n\nGeef de belangrijkste punten als opsomming, {PUNTEN[n]} stuks.",
                                f"Zet de kern van deze tekst in {PUNTEN[n]} opsommingstekens.\n\n{{t}}"])
            antwoord = "\n".join(f"- {z}" for z in zinnen)
            soort = "opsomming"
        else:
            vraag = rng.choice([f"Vat deze tekst samen in {PUNTEN[n]} zinnen.\n\n{{t}}",
                                f"{{t}}\n\nVat dit samen in precies {PUNTEN[n]} zinnen."])
            antwoord = doel
            soort = "aantal_zinnen"
        uit.append(_vb(vraag.format(t=tekst), antwoord, "samenvatten", soort, bron=v.get("bron", "?"),
                       groep=v.get("groep")))
        tel[soort] += 1
    print(f"  koppen en vormen: {dict(tel)}")
    return uit


def _tekst_uit_samenvatprompt(prompt: str) -> str | None:
    from src.data.schoon_ronde import gebruikersvraag
    vraag = gebruikersvraag(prompt)
    blokken = [b for b in vraag.split("\n\n") if b.strip()]
    if not blokken:
        return None
    # Het document is alles behalve de kortste blokken met de opdracht erin.
    opdracht = re.compile(r"samenvat|vat .* samen|samenvatting|waar gaat", re.I)
    tekst = [b for b in blokken if not (opdracht.search(b) and len(b) < 200)]
    t = "\n\n".join(tekst)
    t = re.sub(r"^(Document|Tekst): ", "", t)
    return t if len(t) >= 400 else None


# ==========================================================================
# mix voor ronde 3
# ==========================================================================

# Herhaling uit ronde 2 per taak, zodat wat al goed ging niet wegzakt. De grote
# sjabloontaken gaan omlaag: die zitten erin, en meer van hetzelfde leert niets.
# `onbestaand` van 6.578 naar 3.500: de verhouding echt tegen verzonnen wordt
# met `bekend` erbij ruim 3 tegen 1. Identiteit hooguit één keer per vraag.
# `onthouding` van 8.000 naar 2.500: de nieuwe paren (attribuut, squadparen)
# leren hetzelfde beter, en met 6.000 kwam het weet-niet-aandeel op 10,2%
# tegen 6,7% in ronde 2. De SQuAD-toets van EuroEval heeft geen enkele
# onbeantwoordbare vraag, dus te veel zwijgen kost daar direct punten.
HERHALING = {"extractief": 20000, "meerkeuze": 15000, "som": 15000, "taal": 12000,
             "wikifeit": 10000, "grammatica": 8000, "onthouding": 2500, "samenvatten": 13000,
             "vertalen": 6000, "openvraag": 5000, "gesprek": 8000, "onbestaand": 3500,
             "opdracht": 3000, "geenkennis": 1500, "kennis": 1500, "onbegrepen": 1000,
             "valse_premisse": 100}
# Extra rechtspraak-samenvattingen uit de set van ronde 1 die nog niet in
# ronde 2 zaten: daar liggen er tienduizenden klaar.
EXTRA_SAMENVATTEN = 12000
NIEUW = ["bekend", "makers", "attribuut", "squadparen", "rag", "scala", "koppen"]


def mix(rng: random.Random) -> list[dict]:
    from src.data.decontaminate import Decontaminator
    decon = Decontaminator.uit_schijf()
    uit: list[dict] = []
    herkomst: Counter = Counter()
    for naam in NIEUW:
        pad = UIT_DIR / f"r3-{naam}.jsonl.gz"
        if not pad.exists():
            raise SystemExit(f"Ontbreekt: {pad}")
        for v in _lees(pad):
            uit.append(v)
            herkomst[naam] += 1
    per_taak: dict[str, list] = defaultdict(list)
    identiteit: dict[str, dict] = {}
    r2_prompts: set[str] = set()
    for v in _lees(UIT_DIR / "ronde2-schoon.jsonl.gz"):
        r2_prompts.add(v["prompt"])
        if v.get("soort") == "identiteit":
            identiteit.setdefault(v["prompt"], v)
            continue
        per_taak[v.get("taak")].append(v)
    for taak, n in HERHALING.items():
        rng.shuffle(per_taak[taak])
        uit += per_taak[taak][:n]
        herkomst[f"herhaling:{taak}"] += min(n, len(per_taak[taak]))
    uit += list(identiteit.values())
    herkomst["herhaling:identiteit"] = len(identiteit)
    extra = [v for v in _lees(UIT_DIR / "alles.jsonl.gz")
             if v.get("taak") == "samenvatten" and v.get("bron") == "rechtspraak"
             and v["prompt"] not in r2_prompts]
    rng.shuffle(extra)
    uit += extra[:EXTRA_SAMENVATTEN]
    herkomst["extra:rechtspraak-samenvatten"] = min(EXTRA_SAMENVATTEN, len(extra))
    schoon = [v for v in uit if decon.schoon(f"{v.get('prompt', '')} {v.get('antwoord', '')}")]
    print(f"  besmet en weggelaten: {len(uit) - len(schoon):,}")
    for k, n in herkomst.most_common():
        print(f"    {k:<34}{n:>8,}")
    weg = Counter(v["taak"] for v in schoon if _is_weigering(v["antwoord"]))
    tot = Counter(v["taak"] for v in schoon)
    print("  weet-niet per taak: " + ", ".join(f"{t} {100 * weg[t] / tot[t]:.0f}%" for t in tot if weg[t]))
    print(f"  weet-niet over het geheel: {100 * sum(weg.values()) / len(schoon):.1f}%")
    return schoon


def _is_weigering(antwoord: str) -> bool:
    a = antwoord.split("<|einde_denken|>")[-1].replace("<|einde|>", "").strip()
    return is_onthouding(a) or a in RAG_NIET


DELEN = {
    "bekend": (bekend, 12000),
    "makers": (makers, 3000),
    "attribuut": (attribuut, 4000),     # paren
    "squadparen": (squadparen, 5000),   # paren
    "rag": (rag, 20000),
    "scala": (scala, 16000),            # kandidaatzinnen; elk geslaagd paar geeft twee voorbeelden
    "koppen": (koppen, 8000),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deel", default="alles", choices=["alles", "mix", *DELEN])
    p.add_argument("--aantal", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261022)
    a = p.parse_args()
    if a.deel == "mix":
        vb = mix(random.Random(f"{a.seed}:mix"))
        random.Random(a.seed).shuffle(vb)
        pad = schrijf("ronde3", vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")
        from src.data.schoon_ronde import schoon
        schone, rapport = schoon(vb)
        pad = schrijf("ronde3-schoon", schone)
        print(f"  {len(schone):,} over na schoonmaak in {pad.name}: "
              + ", ".join(f"{k} {n:,}" for k, n in rapport["weg_totaal"].items()))
        return
    delen = list(DELEN) if a.deel == "alles" else [a.deel]
    for naam in delen:
        functie, standaard = DELEN[naam]
        rng = random.Random(f"{a.seed}:{naam}")
        print(f"\n[{naam}]", flush=True)
        vb = functie(a.aantal or standaard, rng)
        rng.shuffle(vb)
        pad = schrijf(f"r3-{naam}", vb)
        soorten = Counter(v["soort"] for v in vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")
        print("  " + ", ".join(f"{k} {n:,}" for k, n in soorten.most_common(12)))


if __name__ == "__main__":
    main()
