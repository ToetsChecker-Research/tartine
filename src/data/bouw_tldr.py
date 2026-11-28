"""Samenvatparen uit `openai/summarize_from_feedback`, alleen de menselijke helft.

Twee waarschuwingen vooraf, want deze bron is de enige in dit project die niet
aan de eigen eisen voldoet.

**1. De licentie is niet in orde.** De HF-kaart noemt er geen, en de inhoud is
niet van OpenAI: het zijn Reddit-posts uit het TL;DR-corpus, plus artikelen van
CNN en de Daily Mail. Reddit-tekst is auteursrechtelijk van de schrijvers, en
nieuwsartikelen zijn dat sowieso. Dit is dus materiaal waarvan wij bij andere
projecten zeggen dat het er niet in hoort. Het gaat er hier bewust toch in, op
verzoek, en het is daarom apart te filteren: collectie `bench`, bron `tldr`.
Wie de dataset publiceert zonder deze bron filtert die eruit; wie hem meepakt
moet het in de datasheet zetten. De CNN- en Daily Mail-batches gaan er wél uit,
want daar is geen enkel argument voor.

**2. Het meeste is modeluitvoer en niet menselijk.** Dat staat niet op de
kaart en het is het belangrijkste feit over deze set. Gemeten op batch3 van de
23:

    sup1 (uitvoer van een GPT-3-model uit 2020)   23.253 samenvattingen
    ref  (de TL;DR van de schrijver zelf)          7.947 samenvattingen

De samenvatting die de beoordelaar koos is in 59% van de gevallen die
modeluitvoer. Wie hier "de gekozen samenvatting" uit haalt, traint dus vooral
op wat een model uit 2020 schreef. Dat is destilleren uit een model dat op
geschraapte data is getraind, en dat is precies waar dit project van af wil:
het levert geen nieuwe kennis op en het maakt de herkomstclaim waardeloos.

Daarom houdt deze bouwer alleen `policy == "ref"` over. Dat is de TL;DR die de
schrijver van de post er zelf onder zette: door een mens geschreven, over zijn
eigen tekst, en precies de vorm die we zoeken.

Wat het oplevert
----------------
Elke post komt meerdere keren voor (hij is meerdere keren beoordeeld), dus er
wordt ontdubbeld op post-id. Wat overblijft is een samenvattaak in het Engels
met een menselijk doel.

Gebruik
-------
    python -m src.data.bouw_tldr
    python -m src.data.bouw_tldr --controleer      # tel alleen
    python -m src.data.bouw_tldr --ruw-weg         # batches na afloop wissen
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import write_jsonl  # noqa: E402
from src.prompt import dialoog  # noqa: E402

RUW = ROOT / "data" / "raw" / "tldr"
UIT = ROOT / "data" / "instructie" / "tldr.jsonl.gz"
BASIS = ("https://openaipublic.blob.core.windows.net/summarize-from-feedback"
         "/dataset/comparisons")

BRON = "tldr"

# Woorden van vier letters of meer; korter is vrijwel alleen functiewoord en
# dat matcht overal.
_INHOUDSWOORD = re.compile(r"[a-z0-9']{4,}")

# De Reddit-batches. `batch0_cnndm`, `cnndm0` en `cnndm2` staan er met opzet
# niet bij: dat zijn CNN- en Daily Mail-artikelen, en daar valt geen enkel
# licentieverhaal bij te verzinnen. `edit_b2_eval_test` is een evaluatiebatch
# en hoort niet in trainingsdata.
BATCHES = ["batch3", "batch4", "batch5", "batch6", "batch7", "batch8",
           "batch9", "batch10", "batch11", "batch12", "batch13", "batch14",
           "batch15", "batch16", "batch17", "batch18", "batch19", "batch20",
           "batch22"]

OPDRACHTEN = [
    "Summarise the following post in one or two sentences.\n\n{tekst}",
    "{tekst}\n\nWrite a short TL;DR of the post above.",
    "Give the gist of this post in a sentence.\n\n{tekst}",
    "{tekst}\n\nSummarise it briefly.",
]


def download(verplicht: bool = True) -> list[Path]:
    RUW.mkdir(parents=True, exist_ok=True)
    paden = []
    for naam in BATCHES:
        doel = RUW / f"{naam}.json"
        if not doel.exists():
            if not verplicht:
                continue
            print(f"  ophalen {naam} ...", flush=True)
            urllib.request.urlretrieve(f"{BASIS}/{naam}.json", doel)
        paden.append(doel)
    return paden


def bouw(paden: list[Path], min_post: int, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    gezien: set[str] = set()
    telling = {"regels": 0, "ref": 0, "modeluitvoer": 0, "dubbel": 0,
               "post_te_kort": 0, "geen_samenvatting": 0,
               "gaat_niet_over_de_post": 0}
    uit: list[dict] = []

    for pad in paden:
        with pad.open(encoding="utf-8") as f:
            for regel in f:
                telling["regels"] += 1
                try:
                    d = json.loads(regel)
                except json.JSONDecodeError:
                    continue
                info = d.get("info") or {}
                post = (info.get("post") or "").strip()
                post_id = info.get("id") or ""

                for s in d.get("summaries", []):
                    if s.get("policy") != "ref":
                        telling["modeluitvoer"] += 1
                        continue
                    telling["ref"] += 1
                    tekst = (s.get("text") or "").strip()
                    if not tekst:
                        telling["geen_samenvatting"] += 1
                        continue
                    if post_id in gezien:
                        telling["dubbel"] += 1
                        continue
                    if len(post) < min_post:
                        telling["post_te_kort"] += 1
                        continue
                    # Een samenvatting die niet korter is dan de bron is geen
                    # samenvatting. Dezelfde eis als bij de Nederlandse
                    # samenvatdata; zie GOAL over wat verifieerbaar moet zijn.
                    if len(tekst) >= len(post) * 0.5:
                        telling["geen_samenvatting"] += 1
                        continue
                    # ... en een samenvatting die geen woord met de post deelt
                    # gaat er niet over. Reddit-TL;DR's zijn vaak een grap of
                    # een sneer aan de lezer in plaats van een samenvatting.
                    # Gemeten 05-09-2026 over de 18.373 paren die er stonden:
                    # 3,8% haalde geen 30% dekking van zijn inhoudswoorden in
                    # de post, 9,0% geen 40%. De grens staat op 0,25, want
                    # daarboven vallen samenvattingen af die de post wél
                    # samenvatten maar in eigen woorden, en dat is juist de
                    # vaardigheid die we zoeken.
                    kern = set(_INHOUDSWOORD.findall(tekst.lower()))
                    if kern:
                        dekking = len(kern & set(_INHOUDSWOORD.findall(
                            post.lower()))) / len(kern)
                        if dekking < 0.25:
                            telling["gaat_niet_over_de_post"] += 1
                            continue
                    gezien.add(post_id)
                    titel = (info.get("title") or "").strip()
                    body = f"{titel}\n\n{post}" if titel else post
                    uit.append({**dialoog(rng.choice(OPDRACHTEN).format(tekst=body),
                                          tekst),
                                "taak": "samenvatten", "soort": "tldr",
                                "bron": BRON, "groep": f"{BRON}:{post_id}",
                                "collectie": "bench"})
    rng.shuffle(uit)
    return uit, telling


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--min-post", type=int, default=400,
                   help="minimale lengte van de post in tekens")
    p.add_argument("--seed", type=int, default=20250815)
    p.add_argument("--controleer", action="store_true", help="tel alleen")
    p.add_argument("--ruw-weg", action="store_true",
                   help="verwijder de batchbestanden na afloop (600 MB)")
    a = p.parse_args()

    print("TL;DR uit summarize_from_feedback, alleen de menselijke samenvattingen")
    paden = download(verplicht=not a.controleer)
    if not paden:
        raise SystemExit("  Geen batches op schijf. Draai zonder --controleer.")
    voorbeelden, telling = bouw(paden, a.min_post, a.seed)

    print(f"\n  beoordelingen gelezen : {telling['regels']:,}")
    print(f"  modeluitvoer (sup*)   : {telling['modeluitvoer']:,}  (niet gebruikt)")
    print(f"  menselijk (ref)       : {telling['ref']:,}")
    print(f"  dubbele posts         : {telling['dubbel']:,}")
    print(f"  post te kort          : {telling['post_te_kort']:,}")
    print(f"  niet korter dan bron  : {telling['geen_samenvatting']:,}")
    print(f"  gaat niet over de post: {telling['gaat_niet_over_de_post']:,}")
    print(f"  geschreven            : {len(voorbeelden):,}")

    if a.controleer:
        print("\n  --controleer: niets weggeschreven.")
    else:
        write_jsonl(UIT, voorbeelden)
        print(f"\n  -> {UIT.relative_to(ROOT)}")
        if a.ruw_weg:
            weg = sum(p.stat().st_size for p in paden)
            for p_ in paden:
                p_.unlink()
            print(f"  {weg / 1e6:.0f} MB ruwe batches verwijderd")
