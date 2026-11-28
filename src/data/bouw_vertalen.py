"""Vertaalparen Nederlands-Engels, uit bronnen die we al hebben.

Waarom vertalen als taak
------------------------
Het leert het model iets dat geen enkele andere taak in deze mix leert:
betekenis los van vorm. Bij elke andere opdracht kan het model wegkomen met
oppervlaktepatronen (het antwoord staat in de context, of de vorm ligt vast).
Bij vertalen moet er echt iets overgezet worden, en het is verifieerbaar: de
uitlijning is gegeven, dus we verzinnen geen doelen.

Het tweede punt is de mix. Vanaf de volgende ronde is het basismodel voor de
helft Engelstalig getraind. Vertaalparen zijn de goedkoopste manier om die twee
helften aan elkaar te knopen in plaats van er twee losse talen van te maken.

De drie bronnen, en wat ze elk toevoegen
----------------------------------------
    tatoeba    79.548 zinsparen, CC BY 2.0. Kort en alledaags: "Laten we iets
               proberen." Dat register staat nergens anders in dit corpus, want
               overheidsteksten bevatten geen spreektaal. Klein maar het meest
               waardevolle deel.
    europarl   Het tweetalige archief dat al op schijf staat (`nl-en.tgz`), per
               zin uitgelijnd. Parlementair register, ruim 1,9 miljoen
               zinsparen. Hergebruik volgens besluit 2011/833/EU.
    eurlex     Hetzelfde EU-document in beide talen, uit `fetch_eurlex.py`.
               Documentniveau en niet zinsniveau, dus alleen bruikbaar voor
               losse alinea's; staat hier klaar en wordt overgeslagen als de
               bestanden er nog niet zijn.

Wat we níet doen: OpenSubtitles. Dat zou het beste informele register geven en
het staat in elke vertaalcollectie, maar ondertitels zijn afgeleide werken van
films en die licentie klopt niet. Ook geen vertaalgeheugens zoals DGT-TM: losse
segmenten zonder context leren minder dan hele zinnen, en we hebben het volume
niet nodig.

Controle
--------
Een vertaalpaar is alleen bruikbaar als het echt een paar is. Wat eruit gaat:

    leeg of te kort               een zin van drie tekens leert niets
    identiek in beide talen       meestal een getal, een naam of een fout
    lengteverhouding scheef       onder 0,5 of boven 2,0 is de uitlijning stuk

Die laatste is de belangrijkste. Bij een verschoven uitlijning staat er een
Nederlandse zin naast een Engelse die er niet bij hoort, en dat leert het model
iets dat gewoon niet waar is.

Beide richtingen
----------------
Elk paar levert twee voorbeelden: NL naar EN en EN naar NL. De collectie volgt
de **doeltaal**, want dat is wat het model moet produceren.

Gebruik
-------
    python -m src.data.bouw_vertalen
    python -m src.data.bouw_vertalen --bronnen tatoeba --doel 40000
    python -m src.data.bouw_vertalen --controleer
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import tarfile
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import CORPUS_DIR, read_jsonl, write_jsonl  # noqa: E402
from src.prompt import dialoog  # noqa: E402

RUW = ROOT / "data" / "raw" / "vertalen"
EUROPARL = ROOT / "data" / "raw" / "europarl" / "nl-en.tgz"
UIT = ROOT / "data" / "instructie" / "vertalen.jsonl.gz"

TATOEBA_URL = ("https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/"
               "moses/en-nl.txt.zip")

# De opdracht in de doeltaal, want dat is hoe iemand het zou vragen. De eerste
# van elke lijst is de kale vorm en krijgt het grootste aandeel.
OPDRACHTEN = {
    ("nl", "en"): [
        "Vertaal naar het Engels:\n\n{tekst}",
        "Hoe zeg je dit in het Engels?\n\n{tekst}",
        "{tekst}\n\nGeef de Engelse vertaling.",
        "Zet de volgende zin om naar het Engels.\n\n{tekst}",
    ],
    ("en", "nl"): [
        "Translate into Dutch:\n\n{tekst}",
        "How would you say this in Dutch?\n\n{tekst}",
        "{tekst}\n\nGive the Dutch translation.",
        "Vertaal naar het Nederlands:\n\n{tekst}",
    ],
}

TAAL_COLLECTIE = {"nl": "nederlands", "en": "engels"}


def bruikbaar(nl: str, en: str, min_tekens: int) -> bool:
    if len(nl) < min_tekens or len(en) < min_tekens:
        return False
    if nl == en:
        return False
    verhouding = len(nl) / max(len(en), 1)
    return 0.5 <= verhouding <= 2.0


def uit_tatoeba(min_tekens: int) -> list[tuple[str, str]]:
    RUW.mkdir(parents=True, exist_ok=True)
    pad = RUW / "tatoeba-en-nl.zip"
    if not pad.exists():
        print("  tatoeba ophalen...", flush=True)
        urllib.request.urlretrieve(TATOEBA_URL, pad)
    with zipfile.ZipFile(pad) as z:
        en = z.read("Tatoeba.en-nl.en").decode("utf-8").splitlines()
        nl = z.read("Tatoeba.en-nl.nl").decode("utf-8").splitlines()
    return [(n.strip(), e.strip()) for n, e in zip(nl, en)
            if bruikbaar(n.strip(), e.strip(), min_tekens)]


def uit_europarl(min_tekens: int, maximaal: int) -> list[tuple[str, str]]:
    if not EUROPARL.exists():
        print(f"  europarl overgeslagen: {EUROPARL} staat er niet")
        return []
    kolommen: dict[str, list[str]] = {}
    with tarfile.open(EUROPARL, "r:gz") as tar:
        for lid in tar:
            if not lid.isfile() or not lid.name.endswith((".nl", ".en")):
                continue
            f = tar.extractfile(lid)
            if f is None:
                continue
            kolommen[lid.name[-2:]] = f.read().decode("utf-8", "replace").splitlines()
    if "nl" not in kolommen or "en" not in kolommen:
        return []
    # Regelnummers zijn de uitlijning. Zijn de bestanden niet even lang, dan is
    # er iets mis en gebruiken we ze niet: een verschoven paar is erger dan geen
    # paar.
    if len(kolommen["nl"]) != len(kolommen["en"]):
        print(f"  europarl overgeslagen: {len(kolommen['nl']):,} nl-regels tegen "
              f"{len(kolommen['en']):,} en-regels, uitlijning onbetrouwbaar")
        return []
    uit = []
    nl, en = kolommen["nl"], kolommen["en"]
    verschoven = 0
    for i, (n, e) in enumerate(zip(nl, en)):
        n, e = n.strip(), e.strip()
        if not bruikbaar(n, e, min_tekens):
            continue
        if _verschoven(n, en, i):
            verschoven += 1
            continue
        uit.append((n, e))
        if len(uit) >= maximaal:
            break
    print(f"  europarl: {verschoven:,} paren weg omdat een buurregel beter paste")
    return uit


# Een verschoven uitlijning is aan de buren te zien. Gevonden in de steekproef
# van 14-09-2026: "Elke dag komen ongeveer 25 000 mensen om van honger" stond
# naast "Europe must not continue its tacit acceptance of this situation", en
# de Engelse regel erboven was "Around 25 000 human beings die every day of
# starvation". Gemeten op 20.000 willekeurige paren: bij 0,7% past een buurregel
# duidelijk beter, en daarvan was ongeveer de helft echt verschoven. Weggooien
# kost dus 0,35% goede paren; houden kost evenveel paren die iets onwaars leren.
# Wat dit niet vangt: een verschoven paar zonder getallen, namen of gedeelde
# woordstammen. Dat is met ankers niet te zien.
_GETAL = re.compile(r"\d+")
_NAAM = re.compile(r"(?<=[a-zà-ÿ,;:] )([A-ZÀ-Þ][\wà-ÿ]{3,})")
_STAM = re.compile(r"[a-zà-ÿ]{5,}")


def _ankers(t: str):
    return (Counter(_GETAL.findall(t)), {w[:5].lower() for w in _NAAM.findall(t)},
            {w[:5] for w in _STAM.findall(t.lower())})


def _passend(a, b) -> int:
    ga, na, wa = a
    gb, nb, wb = b
    return (3 * sum((ga & gb).values()) - 2 * sum((ga - gb).values())
            - 2 * sum((gb - ga).values()) + 2 * len(na & nb) + len(wa & wb))


def _verschoven(nl_zin: str, en: list[str], i: int) -> bool:
    a = _ankers(nl_zin)
    hier = _passend(a, _ankers(en[i]))
    buren = [en[j] for j in (i - 1, i + 1) if 0 <= j < len(en)]
    return any(_passend(a, _ankers(b)) >= hier + 3 for b in buren)


def uit_eurlex(min_tekens: int, maximaal: int) -> list[tuple[str, str]]:
    """Alinea's uit hetzelfde EU-document in beide talen.

    Documentniveau, dus we lijnen op alineanummer uit en houden alleen documenten
    waarvan beide talen evenveel alinea's hebben. Dat is streng en het moet: bij
    een ongelijk aantal is niet te zeggen welke alinea bij welke hoort.
    """
    nl_pad = CORPUS_DIR / "eurlex.jsonl.gz"
    en_pad = CORPUS_DIR / "eurlex_en.jsonl.gz"
    if not nl_pad.exists() or not en_pad.exists():
        print("  eurlex overgeslagen: nog niet opgehaald")
        return []
    engels = {d["meta"].get("celex") if isinstance(d.get("meta"), dict) else None:
              d["text"] for d in read_jsonl(en_pad)}
    uit = []
    for d in read_jsonl(nl_pad):
        meta = d.get("meta") if isinstance(d.get("meta"), dict) else {}
        tekst_en = engels.get(meta.get("celex"))
        if not tekst_en:
            continue
        anl = [a.strip() for a in d["text"].split("\n\n") if a.strip()]
        aen = [a.strip() for a in tekst_en.split("\n\n") if a.strip()]
        if len(anl) != len(aen):
            continue
        for n, e in zip(anl, aen):
            if bruikbaar(n, e, min_tekens):
                uit.append((n, e))
            if len(uit) >= maximaal:
                return uit
    return uit


def maak_rijen(paren: list[tuple[str, str]], bron: str, rng: random.Random,
               kaal_aandeel: float = 0.4) -> list[dict]:
    uit = []
    for i, (nl, en) in enumerate(paren):
        for (van, naar), tekst, doel in (("nl", "en"), nl, en), (("en", "nl"), en, nl):
            sjablonen = OPDRACHTEN[(van, naar)]
            sjabloon = (sjablonen[0] if rng.random() < kaal_aandeel
                        else rng.choice(sjablonen[1:]))
            uit.append({**dialoog(sjabloon.format(tekst=tekst), doel),
                        "taak": "vertalen", "soort": f"{bron}:{van}-{naar}",
                        "bron": bron, "groep": f"{bron}:{i}",
                        "collectie": TAAL_COLLECTIE[naar], "taal": naar})
    return uit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bronnen", default="tatoeba,europarl,eurlex")
    # 12.000 paren per bron en niet meer. Elk paar levert twee voorbeelden, dus
    # dit is 48.000 rijen op een mix van ruim een half miljoen: ongeveer 8%.
    # Met de standaard van 60.000 die hier eerst stond werd het 240.000 rijen en
    # dus bijna een derde van de hele finetuning, en dan traint het model vooral
    # vertalen. Een taak die in geen enkele benchmark voorkomt hoort niet de
    # grootste van de mix te zijn.
    p.add_argument("--doel", type=int, default=12000,
                   help="max paren per bron (elk paar geeft twee voorbeelden)")
    p.add_argument("--min-tekens", type=int, default=15)
    p.add_argument("--seed", type=int, default=20250815)
    p.add_argument("--controleer", action="store_true")
    a = p.parse_args()

    rng = random.Random(a.seed)
    gekozen = [b.strip() for b in a.bronnen.split(",")]
    print("Vertaalparen NL-EN (CC BY 2.0 / EU-hergebruik 2011/833/EU)")

    alles: list[dict] = []
    for bron in gekozen:
        paren = {"tatoeba": lambda: uit_tatoeba(a.min_tekens),
                 "europarl": lambda: uit_europarl(a.min_tekens, a.doel),
                 "eurlex": lambda: uit_eurlex(a.min_tekens, a.doel),
                 }.get(bron, list)()
        paren = paren[:a.doel]
        rijen = maak_rijen(paren, bron, rng)
        print(f"  {bron:<10}{len(paren):>8,} paren -> {len(rijen):>8,} voorbeelden")
        alles.extend(rijen)

    rng.shuffle(alles)
    per_collectie: dict[str, int] = {}
    for r in alles:
        per_collectie[r["collectie"]] = per_collectie.get(r["collectie"], 0) + 1
    print(f"  {'samen':<10}{'':>8}    {len(alles):>8,} voorbeelden  "
          + ", ".join(f"{k}: {v:,}" for k, v in sorted(per_collectie.items())))

    if a.controleer:
        print("\n  --controleer: niets weggeschreven.")
    else:
        write_jsonl(UIT, alles)
        print(f"\n  -> {UIT.relative_to(ROOT)}")
