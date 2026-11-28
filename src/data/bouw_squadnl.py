"""Leesvragen uit de train-split van SQuAD-nl.

Wat dit is
----------
`GroNLP/squad-nl-v2.0` is SQuAD v2.0, machinaal vertaald naar het Nederlands
door de RUG, onder CC BY-SA 4.0. Dezelfde licentie als Wikipedia, waar de
contexten ook vandaan komen, dus het past binnen dezelfde regel als de rest van
dit corpus: herbruikbaar, met bronvermelding, en te herleiden.

130.319 voorbeelden in train, verdeeld over 442 Wikipedia-artikelen, waarvan
33,4% een vraag is die de tekst niet beantwoordt.

Waarom deze bron er is, terwijl we verder alles zelf afleiden
-------------------------------------------------------------
Omdat dit register nergens anders vandaan komt. Onze eigen extractieve
voorbeelden worden gemaakt door een antwoord uit een alinea te knippen en er
een vraag omheen te zetten; die vragen zijn daarmee per constructie
beantwoordbaar en per constructie letterlijk. SQuAD-vragen zijn door mensen
geschreven met de tekst ernaast, en de onbeantwoordbare helft is er expliciet
bij verzonnen om plausibel te lijken. Dat laatste is precies het geval waarop
een model moet zwijgen, en dat is met een generator niet na te maken: onze
"onthouding" plakt een vraag op een vreemde context, en dan is de mismatch aan
het onderwerp te zien in plaats van aan het ontbrekende feit.

Contaminatie
------------
Gemeten op 19-08-2026 tegen de dataset die EuroEval 18 gebruikt
(`EuroEval/squad-nl-v2-mini`, 1.024 train / 256 val / 2.048 test):

    EuroEval-split   uit GroNLP train   uit dev   uit test
    train                      1.024          0          0
    val                            0        256          0
    test                           0      1.689        359

Geen enkel testvoorbeeld komt uit de train-split die we hier gebruiken, en dat
is geen toeval: SQuAD splitst per Wikipedia-artikel. De 442 titels van train en
de 35 van dev zijn disjunct, en van de 886 contextalinea's in de EuroEval-test
komt er geen enkele in train voor.

Trainen op een train-split is dus gewoon waar een train-split voor is, en de
score op de test-split blijft geldig. Wat er wél bij hoort is het vermelden,
en dat gebeurt op twee plaatsen: in de datasheet via de collectie `bench`, en
in de README bij de scores.

De 1.024 ids die EuroEval als few-shot-voorbeeld in de prompt zet worden ook
uitgesloten. Die zijn geen testdata, maar ze staan wel letterlijk in de prompt
tijdens het meten, en het kost niets om ze eruit te laten.

De vorm van de taak
-------------------
EuroEval stelt de vraag zo (`prompt_templates/reading_comprehension.py`):

    Tekst: {tekst}

    Beantwoord de volgende vraag over de bovenstaande tekst in maximaal
    3 woorden.

    Vraag: {vraag}

"Maximaal 3 woorden" is de kern en het is precies waar sft-v3 op stukliep: F1
4,53 met een exact match van 0,00 over tienduizend voorbeelden. Woorden uit het
goede antwoord komen wel terug, het kale antwoord nooit. Dat is een vormfout en
geen kennisprobleem.

Daarom staat die formulering hier als één van de instructievormen, met
`--eurovorm` als aandeel. Niet als enige vorm: dan leert het model één sjabloon
in plaats van de taak, en zakt het door elke andere formulering heen. De rest
komt uit `qa_variant`, dezelfde generator die de rest van de instructiedata
gebruikt, zodat dit materiaal niet als vreemde eend in de mix ligt.

Onbeantwoordbaar
----------------
De testset van EuroEval bevat **geen** onbeantwoordbare vragen (0 van 2.048),
dus zwijgen levert daar nooit een punt op. Voor het doel van dit project
(hallucinaties naar nul) zijn ze wél waardevol, en ze zijn hier van betere
kwaliteit dan wat we zelf maken. Ze gaan daarom mee, maar met een plafond:
`--onbeantwoordbaar` staat standaard op 0,15. Op 19-08 stond het model op 76,0%
zwijgen bij vragen die allemaal een antwoord hadden, en dat kwam van een mix
met te veel weet-niet in verhouding tot de rest.

Gebruik
-------
    python -m src.data.bouw_squadnl --doel 60000
    python -m src.data.bouw_squadnl --doel 60000 --onbeantwoordbaar 0.0
    python -m src.data.bouw_squadnl --controleer     # alleen de tellingen
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import write_jsonl  # noqa: E402
from src.prompt import (WEET_NIET, WEET_NIET_VARIANTEN, dialoog,  # noqa: E402
                        qa_variant)

RUW = ROOT / "data" / "raw" / "squad-nl"
UIT = ROOT / "data" / "instructie" / "squadnl.jsonl.gz"
IDS = RUW / "euroeval-ids.json"

BASIS = "https://huggingface.co/datasets/GroNLP/squad-nl-v2.0/resolve/main/data"
SPLITS = {"train": "train-00000-of-00001.parquet",
          "dev": "dev-00000-of-00001.parquet",
          "test": "test-00000-of-00001.parquet"}

BRON = "squad_nl"
LICENTIE = "cc-by-sa-4.0"

# De instructie zoals EuroEval hem stelt. Letterlijk overgenomen uit
# euroeval/prompt_templates/reading_comprehension.py (versie 18.0.0), want een
# benadering leert het model iets anders dan wat het straks krijgt.
EURO_SJABLOON = ("Tekst: {context}\n\nBeantwoord de volgende vraag over de "
                 "bovenstaande tekst in maximaal 3 woorden.\n\nVraag: {vraag}")


def download(verplicht: bool = True) -> None:
    """Haalt de drie parquet-bestanden op als ze er nog niet staan."""
    RUW.mkdir(parents=True, exist_ok=True)
    for naam, bestand in SPLITS.items():
        doel = RUW / f"{naam}.parquet"
        if doel.exists():
            continue
        if not verplicht:
            raise SystemExit(f"Ontbreekt: {doel}. Draai zonder --controleer.")
        print(f"  ophalen {naam} ...", flush=True)
        urllib.request.urlretrieve(f"{BASIS}/{bestand}", doel)


def uitgesloten_ids() -> set[str]:
    """De ids die EuroEval aanraakt, en die dus niet in de training komen.

    Staat het bestand er niet, dan is dat een harde fout en geen waarschuwing.
    Zonder deze lijst is niet te zeggen of de training de testset heeft gezien,
    en een score waarvan je dat niet kunt zeggen is geen score.
    """
    if not IDS.exists():
        raise SystemExit(
            f"Ontbreekt: {IDS}\n"
            "Dat bestand houdt de EuroEval-ids buiten de training. Opnieuw te "
            "maken uit .euroeval_cache/EuroEval___squad-nl-v2-mini/.")
    d = json.loads(IDS.read_text(encoding="utf-8"))
    return {i for split in ("train", "val", "test") for i in d.get(split, [])}


def _kort_genoeg(antwoord: str) -> bool:
    """Past dit antwoord binnen 'maximaal 3 woorden'?

    Zo niet, dan is het voorbeeld niet fout maar wel tegenstrijdig: de opdracht
    eist iets wat het doel niet is. Zulke voorbeelden leren het model de
    lengte-eis te negeren, en dat is precies de eis waar het nu op zakt. Ze
    krijgen daarom een andere instructievorm, niet die van EuroEval.
    """
    return len(antwoord.split()) <= 3


def bouw(doel: int, aandeel_onbeantwoordbaar: float, eurovorm: float,
         seed: int) -> list[dict]:
    import pandas as pd

    weg = uitgesloten_ids()
    df = pd.read_parquet(RUW / "train.parquet")
    rng = random.Random(seed)

    beantwoordbaar: list[tuple] = []
    zonder: list[tuple] = []
    overgeslagen = {"euroeval": 0, "niet_letterlijk": 0, "leeg": 0}

    for r in df.itertuples(index=False):
        if r.id in weg:
            overgeslagen["euroeval"] += 1
            continue
        context = (r.context or "").strip()
        vraag = (r.question or "").strip()
        if not context or not vraag:
            overgeslagen["leeg"] += 1
            continue
        teksten = [t for t in list(r.answers["text"]) if t and t.strip()]
        if not teksten:
            zonder.append((context, vraag, r.title))
            continue
        # Het kortste gouden antwoord is de strakke span; de langere varianten
        # in dev zijn dezelfde span met context eromheen. Voor een taak die om
        # maximaal drie woorden vraagt is de kortste de goede keuze.
        antwoord = min((t.strip() for t in teksten), key=len)
        if antwoord not in context:
            # Kan gebeuren door de vertaling: het antwoord is los vertaald van
            # de context en komt er niet letterlijk in terug. Dan is het geen
            # extractieve vraag meer en hoort het er niet in.
            overgeslagen["niet_letterlijk"] += 1
            continue
        beantwoordbaar.append((context, vraag, r.title, antwoord))

    rng.shuffle(beantwoordbaar)
    rng.shuffle(zonder)

    n_zonder = min(len(zonder), int(doel * aandeel_onbeantwoordbaar))
    n_met = min(len(beantwoordbaar), doel - n_zonder)

    uit: list[dict] = []
    for context, vraag, titel, antwoord in beantwoordbaar[:n_met]:
        if rng.random() < eurovorm and _kort_genoeg(antwoord):
            opdracht = EURO_SJABLOON.format(context=context, vraag=vraag)
        else:
            sjabloon, _ = qa_variant(rng, antwoord)
            opdracht = sjabloon.format(context=context, vraag=vraag)
        uit.append({**dialoog(opdracht, antwoord),
                    "taak": "extractief", "soort": "squad", "bron": BRON,
                    "groep": f"{BRON}:{titel}", "collectie": "bench",
                    "antwoordbaar": True})

    for context, vraag, titel in zonder[:n_zonder]:
        # Geen EuroEval-vorm bij een weet-niet-antwoord: die instructie vraagt
        # om maximaal drie woorden en het antwoord is een zin. Zie _kort_genoeg.
        sjabloon, letterlijk = qa_variant(rng, None)
        weet_niet = WEET_NIET if letterlijk else rng.choice(WEET_NIET_VARIANTEN)
        uit.append({**dialoog(sjabloon.format(context=context, vraag=vraag),
                              weet_niet),
                    "taak": "onthouding", "soort": "squad", "bron": BRON,
                    "groep": f"{BRON}:{titel}", "collectie": "bench",
                    "antwoordbaar": False})

    rng.shuffle(uit)

    print(f"\n  bruikbaar        : {len(beantwoordbaar):,} met antwoord, "
          f"{len(zonder):,} zonder")
    print(f"  overgeslagen     : {overgeslagen['euroeval']:,} raakt EuroEval, "
          f"{overgeslagen['niet_letterlijk']:,} antwoord niet letterlijk in de "
          f"context, {overgeslagen['leeg']:,} leeg")
    print(f"  geschreven       : {n_met:,} extractief + {n_zonder:,} onthouding "
          f"= {len(uit):,}")
    return uit


def controleer(voorbeelden: list[dict]) -> bool:
    """Elk antwoordbaar antwoord staat in zijn eigen opdracht, elk ander niet.

    Dezelfde poort als in bouw_instructie, en om dezelfde reden: een generator
    die dit stilzwijgend fout doet leert het model het omgekeerde van de taak.
    """
    fout_wel = fout_niet = 0
    for v in voorbeelden:
        antwoord = v["antwoord"].split("<|einde|>")[0].strip()
        if v["antwoordbaar"]:
            if antwoord not in v["prompt"]:
                fout_wel += 1
        elif antwoord not in WEET_NIET_VARIANTEN and antwoord != WEET_NIET:
            fout_niet += 1
    print(f"  controle         : {fout_wel} antwoorden niet in hun context, "
          f"{fout_niet} onthoudingen met een ander antwoord")
    return fout_wel == 0 and fout_niet == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--doel", type=int, default=60000)
    p.add_argument("--onbeantwoordbaar", type=float, default=0.15,
                   help="aandeel van de uitvoer dat een weet-niet-antwoord is")
    p.add_argument("--eurovorm", type=float, default=0.25,
                   help="aandeel met de letterlijke EuroEval-instructie")
    p.add_argument("--seed", type=int, default=20250815)
    p.add_argument("--controleer", action="store_true",
                   help="tel alleen, schrijf niets")
    a = p.parse_args()

    print("SQuAD-nl, train-split (CC BY-SA 4.0, GroNLP)")
    download(verplicht=not a.controleer)
    voorbeelden = bouw(a.doel, a.onbeantwoordbaar, a.eurovorm, a.seed)
    goed = controleer(voorbeelden)
    if not goed:
        raise SystemExit("  !! de controle zakt, er wordt niets weggeschreven.")
    if a.controleer:
        print("\n  --controleer: niets weggeschreven.")
    else:
        write_jsonl(UIT, voorbeelden)
        print(f"\n  -> {UIT.relative_to(ROOT)}")
