"""Feitenkennis uit Wikipedia: "Wie of wat is X?" met de inleiding als antwoord.

Toegevoegd 18-08-2026. Het model moet feitjes leren én meteen het
formaat leren waarin een feit gevraagd wordt, zodat het in productie samenwerkt
met de zoekindex (`src/rag/`) in plaats van ernaast.

De vorm is zo eenvoudig als hij lijkt en de valkuilen zitten in de details:

  vraag    "Wie is X?" / "Wat is X?" in vijfentwintig formuleringen
  antwoord de eerste alinea van het artikel, en niets erachteraan

Drie eisen die de taak stelt, en wat ze hier betekenen:

**Altijd antwoorden.** Deze taak kent geen onthouding. Dat is een bewuste
uitzondering op de rest van de finetuningdata: bij een leesvraag zonder tekst
hoort "dat weet ik niet", maar de titel van een Wikipedia-artikel ís de vraag
en het antwoord staat in het model. Dat maakt deze set meteen de tegenhanger
van `bouw_vragen.geenkennis`, en die twee mogen elkaar niet overlappen: de
encyclopedische kale vragen zijn daar weggehaald toen deze module er kwam.

**Anders geformuleerd is dezelfde vraag.** Eén artikel levert één voorbeeld op,
met een willekeurige formulering. Over 80.000 artikelen betekent dat ruim
3.000 artikelen per formulering, en dat is wat het model leert: niet de zin,
maar wat de zin vraagt. Twee voorbeelden van hetzelfde artikel met twee
formuleringen zou juist de andere kant op werken, want dan is de kortste weg
naar een lage loss het antwoord uit het hoofd leren.

**Niet de verkeerde alinea.** Het antwoord is altijd de eerste alinea van
precies dit artikel, en artikelen waarvan de eerste alinea het onderwerp niet
noemt gaan er niet in. Een artikel waarvan de inleiding met "Zie ook" of een
opsomming begint levert een antwoord op dat bij elke vraag zou passen, en dat
is precies hoe een model leert om maar wat te noemen.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.common import read_jsonl                       # noqa: E402
from src.prompt import _vormen, dialoog                       # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
UIT_DIR = ROOT / "data" / "instructie"

AANHEF = _vormen("aanhef")

# Geboorte- en sterfjaren tussen haakjes: het duidelijkste teken dat een
# artikel over een mens gaat. "Wie" en "Wat" door elkaar halen is de fout die
# een lezer meteen ziet.
_PERSOON = re.compile(r"\(\s*(?:[^)]{0,40}?)\b\d{3,4}\s*[-–]\s*(?:[^)]{0,40}?)\b\d{3,4}\s*\)")
# Wie nog leeft heeft geen sterfjaar, en dus geen streepje. Wikipedia schrijft
# dat als "(Lugano, 15 juni 1988)": plaats, dag, maand, jaar tussen haakjes.
# Zonder deze regel viel Donny Gorter door beide zeven en kreeg hij de vraag
# "Wat betekent Donny Gorter?" met een spelersbiografie eronder.
# Eén niveau nesting moet erin: "(Dover (Delaware), 11 december 1863 – ...)".
# Met een kale `[^)]` stopt de match op het haakje van "(Delaware)" en valt
# Annie Cannon er alsnog uit.
_PERSOON_GEBOORTE = re.compile(
    r"\((?:[^()]|\([^()]*\)){0,60}?\b\d{1,2}\s+(?:januari|februari|maart|april|"
    r"mei|juni|juli|augustus|september|oktober|november|december)\s+\d{3,4}\b",
    re.IGNORECASE)
# De alternatie moet binnen de groep blijven. Zonder haakjes matchte "was een"
# op zichzelf, en dan werd CompuServe een persoon: "Kun je me vertellen wie
# CompuServe is?" met een bedrijfsomschrijving eronder.
#
# Het voorvoegsel is nieuw. Beroepen komen in het Nederlands even vaak als
# samenstelling voor als los ("profvoetballer", "toneelschrijver",
# "oud-minister", "beeldhouwer"), en `\b(voetballer)\b` matcht daar niet op
# omdat er geen woordgrens vóór "voetballer" staat. De uitgang moet wel een
# woordgrens houden, anders matcht "schrijverscollectief" ook.
_PERSOON_WOORD = re.compile(
    r"\b(?:is|was) een\b.{0,60}?[a-zà-ÿ-]*(?:schrijver|dichter|schilder|"
    r"componist|politicus|politica|voetballer|voetbalster|acteur|actrice|"
    r"zanger|zangeres|koning|koningin|keizer|keizerin|filosoof|wiskundige|"
    r"natuurkundige|scheikundige|arts|militair|ondernemer|journalist|"
    r"regisseur|kunstenaar|historicus|hoogleraar|atleet|atlete|wielrenner|"
    r"wielrenster|zwemmer|zwemster|schaatser|schaatsster|tennisser|"
    r"tennisster|drummer|gitarist|pianist|violist|bisschop|predikant|"
    r"advocaat|rechter|burgemeester|minister|staatssecretaris|architect|"
    r"fotograaf|beeldhouwer|striptekenaar|presentator|presentatrice|"
    r"organist|dirigent|econoom|bioloog|socioloog|psycholoog|theoloog|"
    r"astronoom|astronom|ingenieur|uitgever|vertaler|verzetsstrijder)"
    # De vrouwelijke vorm en het meervoud erbij: "astronome", "journaliste",
    # "pianiste", "schrijvers". Annie Cannon viel af omdat de lead "een
    # Amerikaans astronome" zegt en de lijst alleen "astronoom" kende. Elke
    # vorm apart opschrijven is een lijst die nooit af is.
    r"(?:e|es|s|ster|trice)?\b",
    re.IGNORECASE)

VRAAG_PERSOON = [
    "Wie is {t}?", "Wie was {t}?", "Wie is {t} eigenlijk?",
    "Kun je me vertellen wie {t} is?", "Wat weet je over {t}?",
    "Vertel eens iets over {t}.", "Waar is {t} bekend van?",
    "Kun je iets vertellen over {t}?", "Wat kun je me over {t} vertellen?",
    "Wie is dat, {t}?", "{t}, wie is dat?", "Wat voor iemand is {t}?",
]

# Deze vormen passen bij élk onderwerp dat geen mens is: een bedrijf, een film,
# een plaats, een begrip.
VRAAG_DING = [
    "Wat is {t}?", "Wat is {t} precies?",
    "Kun je uitleggen wat {t} is?", "Wat weet je over {t}?",
    "Vertel eens iets over {t}.", "Kun je iets vertellen over {t}?",
    "Wat kun je me over {t} vertellen?", "Wat houdt {t} in?",
    "Waar gaat {t} over?",
    "{t}, wat is dat?", "Leg eens uit wat {t} is.",
]

# "Wat betekent X?" en "Wat wordt bedoeld met X?" vragen naar de betekenis van
# een wóórd, niet naar een ding. Bij een eigennaam is dat de verkeerde vraag:
# "Wat betekent Donny Gorter?" en "Wat betekent Grande Vannerie Flandria?"
# vraagt naar een etymologie en krijgt een biografie of een bedrijfsprofiel.
# Ze staan daarom apart en gaan alleen naar onderwerpen die het artikel zelf
# als soortnaam behandelt. Zie _is_begrip.
VRAAG_BEGRIP = VRAAG_DING + [
    "Wat betekent {t}?", "Wat wordt bedoeld met {t}?",
    "Wat betekent het woord {t}?",
]

# De categorie waar het onderwerp in valt, zoals de inleiding hem zelf noemt.
# Dit wordt de denkstap, en hij is dus afgeleid uit de tekst en niet verzonnen.
_CATEGORIE = re.compile(
    r"\b(?:is|was|zijn|waren)\s+((?:een|de|het)\s+[a-zà-ÿ][^.,;:()]{4,60}?)"
    r"(?=[.,;:()]|\s+die\b|\s+dat\b|\s+waar\b|\s+met\b|\s+in\b|\s+uit\b|\s+van\b)")

_ZINSEIND = re.compile(r"(?<=[.!?])\s+")

# De placeholders die `src/data/pii.py` achterlaat.
_PLACEHOLDER = re.compile(
    r"\[(?:NAAM|POSTCODE|EMAIL|TELEFOON|BSN|IBAN|ADRES|KENTEKEN|"
    r"BETAALKAART|GEBOORTEDATUM)\]")

# Openingen die geen inleiding zijn maar navigatie of opmaakrestanten.
_SLECHTE_START = re.compile(
    r"^(?:zie ook|externe link|deze pagina|dit artikel|lijst van|overzicht van|"
    r"doorverwijs|\d+\s*\.|[-*•])", re.IGNORECASE)


def lead(tekst: str, max_tekens: int = 600) -> str | None:
    """De eerste alinea van het artikel, afgekapt op een zinsgrens."""
    alineas = [a.strip() for a in tekst.split("\n\n") if a.strip()]
    if len(alineas) < 2:
        return None
    stuk = " ".join(alineas[1].split())
    if _SLECHTE_START.match(stuk) or "." not in stuk:
        return None
    if len(stuk) <= max_tekens:
        return stuk
    # Hele zinnen houden. Een antwoord dat middenin ophoudt leert het model dat
    # antwoorden zo mogen eindigen, en dat is een fout die overal terugkomt.
    uit = ""
    for zin in _ZINSEIND.split(stuk):
        if uit and len(uit) + 1 + len(zin) > max_tekens:
            break
        uit = f"{uit} {zin}".strip()
    return uit or None


def _noemt_onderwerp(titel: str, tekst: str) -> bool:
    """Gaat deze alinea aantoonbaar over dít onderwerp?

    Zonder deze controle komen er artikelen in waarvan de eerste alinea over
    iets anders begint, en dan traint het model op een antwoord dat niet bij de
    vraag hoort. Het langste woord uit de titel is de eis: bij "Arabische Liga"
    is dat "Arabische", en dat staat in elke echte inleiding.
    """
    woorden = [w for w in re.findall(r"[\wà-ÿ]{4,}", titel.casefold())]
    if not woorden:
        return titel.casefold() in tekst.casefold()
    langste = max(woorden, key=len)
    return langste in tekst.casefold()


def _categorie(titel: str, tekst: str) -> str | None:
    """De soort waar de definiërende zin het onderwerp onder schaart.

    Alleen de eerste zin, en dat is sinds 05-09-2026 zo. `search` liep over de
    hele lead, dus zodra de eerste zin geen "is een ..." had pakte hij de
    volgende zin die dat wel had. Bij Tom van de Looi leverde dat op:

        Onderwerp: Tom van de Looi. Soort: een zoon van Erwin.

    uit "Hij is een zoon van Erwin van de Looi", drie zinnen verderop. Een
    voetballer wordt zo een zoon, en het denkblok beweert iets dat niet de
    categorie is. Een categorie hoort in de definiërende zin te staan; staat
    hij daar niet, dan is er geen en krijgt dit voorbeeld geen denkstap.
    """
    eerste = _ZINSEIND.split(tekst, maxsplit=1)[0]
    m = _CATEGORIE.search(eerste)
    if not m:
        return None
    cat = " ".join(m.group(1).split())
    return cat if 8 <= len(cat) <= 70 else None


def _is_persoon(tekst: str) -> bool:
    return (bool(_PERSOON.search(tekst[:200]))
            or bool(_PERSOON_GEBOORTE.search(tekst[:200]))
            or bool(_PERSOON_WOORD.search(tekst[:160])))


def _is_begrip(titel: str, tekst: str) -> bool:
    """Behandelt het artikel de titel als soortnaam of als eigennaam?

    MediaWiki zet de eerste letter van elke titel op een hoofdletter, dus aan de
    titel is niets te zien: "Fotosynthese" en "Donny Gorter" staan er allebei
    met een hoofdletter (gemeten: 0 van de 4.000 titels begint klein). Wat het
    wél verraadt is hoe de lopende tekst het woord schrijft. Een soortnaam komt
    verderop met een kleine letter terug ("bij de fotosynthese"); een eigennaam
    houdt zijn hoofdletter overal.

    De eerste zin telt niet mee, want die begint per definitie met een
    hoofdletter en zegt dus niets.
    """
    if len(titel.split()) > 3:
        return False
    staart = tekst[len(titel):] if tekst.startswith(titel) else tekst
    # Met een kale `in` telde "Alpen" als begrip omdat "alpen" in "Zeealpen" en
    # "alpengebied" zit. De woordgrenzen moeten er dus omheen.
    klein = titel[0].lower() + titel[1:]
    return bool(re.search(rf"\b{re.escape(klein)}\b", staart))


def _vraag(titel: str, persoon: bool, rng: random.Random,
           begrip: bool = False) -> str:
    lijst = VRAAG_PERSOON if persoon else (VRAAG_BEGRIP if begrip else VRAAG_DING)
    vorm = rng.choice(lijst).format(t=titel)
    aanhef = rng.choice(AANHEF)
    if aanhef and aanhef.rstrip().endswith((",", ":")) and vorm[:1].isupper():
        # Alleen verkleinen als het geen eigennaam is; die staat vooraan bij
        # "{t}, wie is dat?" en hoort zijn hoofdletter te houden.
        eerste = vorm.split(" ", 1)[0].rstrip("?,.")
        if eerste.lower() in ("wie", "wat", "kun", "vertel", "waar", "leg"):
            vorm = vorm[0].lower() + vorm[1:]
    return f"{aanhef}{vorm}"


def bouw(doel: int = 80_000, seed: int = 20260818, uit_pad: Path | None = None,
         shards: list[Path] | None = None, min_lead: int = 90,
         max_lead: int = 600, denkkans: float = 0.5) -> Path:
    rng = random.Random(seed)
    shards = shards if shards is not None else sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}.")

    stat: Counter = Counter()
    uit: list[dict] = []
    for shard in shards:
        for doc in read_jsonl(shard):
            if doc.get("source") != "wikipedia":
                continue
            stat["artikelen"] += 1
            tekst = doc.get("text") or ""
            titel = tekst.split("\n", 1)[0].strip()
            # Titels met een verduidelijking tussen haakjes ("Zoen (kus)",
            # "Judaspenning (geslacht)") leveren een vraag op die niemand zo
            # stelt, en zonder die haakjes is de vraag dubbelzinnig. Allebei
            # slecht, dus die artikelen gaan er niet in.
            if not (2 <= len(titel) <= 60) or "(" in titel:
                stat["titel onbruikbaar"] += 1
                continue
            alinea = lead(tekst, max_lead)
            if not alinea or len(alinea) < min_lead:
                stat["geen bruikbare inleiding"] += 1
                continue
            if not _noemt_onderwerp(titel, alinea):
                stat["inleiding noemt het onderwerp niet"] += 1
                continue
            # De inleiding is hier het hele antwoord, dus een PII-placeholder
            # erin wordt letterlijk aangeleerd: het model schrijft dan "[NAAM]"
            # op de plek waar het een naam nodig heeft. Wikipedia krijgt geen
            # naamvervanging (zie `pii.BELEID`), maar er zit wel geciteerde
            # tekst uit andere bronnen in. 37 van de 80.000 artikelen.
            if _PLACEHOLDER.search(alinea):
                stat["placeholder in de inleiding"] += 1
                continue

            persoon = _is_persoon(alinea)
            denken = None
            cat = _categorie(titel, alinea)
            if cat and rng.random() < denkkans:
                # De denkstap komt uit de tekst zelf. Verzinnen zou hier
                # precies de fout zijn die deze taak moet voorkomen.
                denken = rng.choice([
                    f"De vraag gaat over {titel}: {cat}.",
                    f"{titel} is {cat}. Dat is wat ik erover weet.",
                    f"Even nagaan wat {titel} is: {cat}.",
                    f"Onderwerp: {titel}. Soort: {cat}.",
                ])

            begrip = not persoon and _is_begrip(titel, tekst)
            v = dialoog(_vraag(titel, persoon, rng, begrip), alinea,
                        denken=denken)
            v.update(taak="wikifeit",
                     onderwerp="persoon" if persoon else "onderwerp",
                     bron=f"wikipedia:{doc.get('id', '')}",
                     groep=f"wikipedia:{doc.get('id', '')}")
            uit.append(v)
            stat["gehouden"] += 1
            if len(uit) >= doel:
                break
        if len(uit) >= doel:
            break

    if not uit:
        raise SystemExit("Geen wikifeiten gemaakt.")
    rng.shuffle(uit)

    uit_pad = uit_pad or (UIT_DIR / "wikifeiten.jsonl.gz")
    uit_pad.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(uit_pad, "wt", encoding="utf-8") as f:
        for v in uit:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")

    met_denken = sum(1 for v in uit if "<|denken|>" in v["antwoord"])
    personen = sum(1 for v in uit if v["onderwerp"] == "persoon")
    lengtes = sorted(len(v["antwoord"]) for v in uit)
    print("\n[wikifeiten] Wie/wat is X, met de inleiding als antwoord")
    for sleutel, n in stat.most_common():
        print(f"  {sleutel:<34}{n:>9,}")
    print(f"  {'waarvan over een persoon':<34}{personen:>9,} "
          f"({100*personen/len(uit):.1f}%)")
    print(f"  {'met een denkstap':<34}{met_denken:>9,} "
          f"({100*met_denken/len(uit):.1f}%)")
    print(f"  {'antwoordlengte mediaan':<34}{lengtes[len(lengtes)//2]:>9,} tekens")
    print(f"  {'totaal':<34}{len(uit):>9,}   in {uit_pad.name}")
    return uit_pad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--doel", type=int, default=80_000)
    p.add_argument("--seed", type=int, default=20260818)
    p.add_argument("--max-lead", type=int, default=600)
    p.add_argument("--denkkans", type=float, default=0.5)
    p.add_argument("--uit", default=None)
    a = p.parse_args()
    bouw(a.doel, a.seed, Path(a.uit) if a.uit else None,
         max_lead=a.max_lead, denkkans=a.denkkans)
