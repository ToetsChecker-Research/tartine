"""Instructie- en gespreksdata die door mensen is geschreven.

Waarom deze drie bronnen, en waarom alleen deze
-----------------------------------------------
Alles wat dit project tot nu toe aan instructiedata heeft, komt uit het eigen
corpus via een generator. Dat werkt voor taken die uit een document af te leiden
zijn (een vraag bij een alinea, een samenvatting bij een uitspraak), maar er is
een categorie die zo niet te maken is: iemand die iets vraagt omdat hij het wil
weten, en iemand die antwoordt zoals een mens dat doet. Losse conversatie,
uitleg op maat, een vervolgvraag. Dat staat in geen enkel overheidsdocument.

De enige schone route daarnaartoe is data die mensen zelf hebben geschreven
onder een permissieve licentie. Er zijn er drie die dat echt zijn:

    aya       CohereLabs/aya_dataset, Apache 2.0. 202.362 paren, geschreven
              door ongeveer 3.000 vrijwilligers in 65 talen. Waarvan 1.733
              Nederlands, en dat is de enige door mensen geschreven
              Nederlandstalige instructiedata die vrij beschikbaar is.
              `annotation_type` scheidt origineel werk (137.092) van
              herannotaties (65.270); standaard nemen we alleen het originele.
    oasst     OpenAssistant/oasst1, Apache 2.0. Gespreksbomen van vrijwilligers
              die de licentie bij het aanmelden hebben aanvaard. 88.838
              berichten, waarvan 41.305 Engels. Nederlands: nul. De boom geeft
              ons echte meerbeurtsgesprekken, en het veld `synthetic` markeert
              wat een model heeft geschreven; dat gaat eruit.
    dolly     databricks/databricks-dolly-15k, CC BY-SA 3.0. 15.000 opdrachten,
              geschreven door medewerkers van Databricks. Engels. De contexten
              bij de leesvragen komen uit Wikipedia, en daar komt de BY-SA
              vandaan.

Wat er níet in gaat, hoe verleidelijk ook: Alpaca, UltraChat, OpenHermes,
Capybara en de rest van de "distilled from GPT-4"-familie. Dat is uitvoer van
een model dat op geschraapte data is getraind. Het levert geen kennis op die er
niet al was, en het kost precies het argument waar dit project op staat.

Aya Collection (de grote broer van Aya Dataset) staat er ook niet in: dat zijn
bestaande datasets die zijn omgezet naar sjablonen, plus machinale vertalingen.
De licentie staat op Apache 2.0 maar de herkomst is per deel anders.

De taal bepaalt de collectie
----------------------------
Een Nederlands Aya-voorbeeld krijgt `nederlands`, een Engels `engels`. Dat is
het hele punt van dat veld: straks moet je kunnen kiezen of je de Engelse
instructiedata meeneemt of niet, zonder per bron te hoeven weten wat erin zit.

Gebruik
-------
    python -m src.data.bouw_vaardigheden
    python -m src.data.bouw_vaardigheden --talen nl        # alleen Nederlands
    python -m src.data.bouw_vaardigheden --bronnen aya,dolly
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import write_jsonl  # noqa: E402
from src.prompt import dialoog  # noqa: E402

RUW = ROOT / "data" / "raw" / "vaardigheden"
UIT = ROOT / "data" / "instructie" / "vaardigheden.jsonl.gz"

BESTANDEN = {
    "aya": ("aya.parquet",
            "https://huggingface.co/datasets/CohereLabs/aya_dataset/"
            "resolve/main/data/train-00000-of-00001.parquet"),
    "oasst": ("oasst1.jsonl.gz",
              "https://huggingface.co/datasets/OpenAssistant/oasst1/"
              "resolve/main/2023-04-12_oasst_ready.messages.jsonl.gz"),
    "dolly": ("dolly.jsonl",
              "https://huggingface.co/datasets/databricks/databricks-dolly-15k/"
              "resolve/main/databricks-dolly-15k.jsonl"),
}

# Aya schrijft de taal voluit, wij werken met codes.
AYA_TAAL = {"Dutch": "nl", "English": "en"}

TAAL_COLLECTIE = {"nl": "nederlands", "en": "engels"}


def download(bronnen: list[str]) -> None:
    RUW.mkdir(parents=True, exist_ok=True)
    for naam in bronnen:
        bestand, url = BESTANDEN[naam]
        doel = RUW / bestand
        if doel.exists():
            continue
        print(f"  ophalen {naam} ...", flush=True)
        urllib.request.urlretrieve(url, doel)


def _rij(vraag: str, antwoord: str, taak: str, bron: str, groep: str,
         taal: str, eerder: list[tuple[str, str]] | None = None) -> dict:
    return {**dialoog(vraag.strip(), antwoord.strip(), eerder=eerder),
            "taak": taak, "soort": bron, "bron": bron, "groep": groep,
            "collectie": TAAL_COLLECTIE[taal], "taal": taal,
            "beurten": len(eerder or ()) + 1}


def uit_aya(talen: set[str], alleen_origineel: bool) -> list[dict]:
    import pandas as pd
    df = pd.read_parquet(RUW / "aya.parquet")
    uit = []
    for r in df.itertuples(index=False):
        taal = AYA_TAAL.get(r.language)
        if taal not in talen:
            continue
        if alleen_origineel and r.annotation_type != "original-annotations":
            continue
        vraag, antwoord = (r.inputs or "").strip(), (r.targets or "").strip()
        if len(vraag) < 5 or len(antwoord) < 5:
            continue
        # Groeperen op de annotator: dezelfde persoon schrijft meerdere
        # voorbeelden in dezelfde stijl, en die horen niet over de train- en
        # val-split verdeeld te raken.
        uit.append(_rij(vraag, antwoord, "gesprek", "aya",
                        f"aya:{r.user_id}", taal))
    return uit


def uit_oasst(talen: set[str], max_eerdere: int = 3,
              max_kop: int = 3000) -> list[dict]:
    """Bouwt gespreksvoorbeelden uit de bomen, mét de beurten die eraan vooraf gaan.

    Wat hier tot 05-09-2026 misging. De boom werd platgeslagen door op datum te
    sorteren, en elke assistentbeurt kreeg de laatst gelezen gebruikersbeurt als
    vraag. Voor de wortel van de boom klopt dat; daaronder niet. Geteld over de
    24.728 bruikbare paren in `en` en `nl`:

        vraag staat aan de wortel        11.292   45,7%
        vraag staat dieper in de boom    13.436   54,3%

    Die 54,3% werd weggeschreven als losse vraag zonder het gesprek eromheen,
    en dan staat er in de trainingsdata "Tell me more about the film." met een
    beschrijving van Monty Python and the Holy Grail eronder. Het model kan dat
    alleen goed krijgen door een film te verzinnen.

    Nu loopt het pad terug naar de wortel en gaan de afgeronde beurten mee in
    de prompt. Dat kost niets aan voorbeelden en levert er iets bij op wat er
    nog helemaal niet was: de dataset kende tot nu toe geen enkel voorbeeld met
    meer dan één beurt.

    `parent_id` staat wél in de export, anders dan het commentaar hier eerder
    beweerde; alleen wortelberichten hebben hem niet.
    """
    berichten: dict[str, dict] = {}
    with gzip.open(RUW / "oasst1.jsonl.gz", "rt", encoding="utf-8") as f:
        for regel in f:
            d = json.loads(regel)
            berichten[d["message_id"]] = d

    def bruikbaar(m: dict | None) -> bool:
        return bool(m and not m.get("deleted") and not m.get("synthetic")
                    and m.get("lang") in talen
                    and len((m.get("text") or "").strip()) >= 5)

    def pad_naar_wortel(m: dict) -> list[dict] | None:
        """De keten wortel -> ... -> m, of None als er een schakel ontbreekt."""
        keten = [m]
        for _ in range(2 * max_eerdere + 2):
            ouder = berichten.get(keten[-1].get("parent_id") or "")
            if ouder is None:
                break
            if not bruikbaar(ouder):
                return None
            keten.append(ouder)
        if berichten.get(keten[-1].get("parent_id") or "") is not None:
            return None                 # te diep; die laten we lopen
        return list(reversed(keten))

    uit = []
    gebruikt: set[str] = set()
    for m in berichten.values():
        if m.get("role") != "assistant" or not bruikbaar(m):
            continue
        ouder = berichten.get(m.get("parent_id") or "")
        if not bruikbaar(ouder) or ouder.get("role") != "prompter":
            continue
        keten = pad_naar_wortel(m)
        if keten is None or len(keten) % 2 != 0:
            continue
        # Eén antwoord per vraag: OASST bewaart alle varianten die de
        # vrijwilligers hebben geschreven en die zijn niet allemaal even goed.
        sleutel = m.get("parent_id") or ""
        if sleutel in gebruikt:
            continue
        gebruikt.add(sleutel)

        beurten = [(keten[i]["text"].strip(), keten[i + 1]["text"].strip())
                   for i in range(0, len(keten) - 2, 2)]
        # De kop kort houden: `finetune._knip` snijdt lange prompts af, en dan
        # valt juist de laatste vraag weg.
        while beurten and sum(len(v) + len(a) for v, a in beurten) > max_kop:
            beurten.pop(0)
        uit.append(_rij(ouder["text"], m["text"], "gesprek", "oasst",
                        f"oasst:{m.get('message_tree_id', '')}", m["lang"],
                        eerder=beurten or None))
    return uit


def uit_dolly(talen: set[str]) -> list[dict]:
    if "en" not in talen:
        return []
    uit = []
    with (RUW / "dolly.jsonl").open(encoding="utf-8") as f:
        for i, regel in enumerate(f):
            d = json.loads(regel)
            opdracht = (d.get("instruction") or "").strip()
            context = (d.get("context") or "").strip()
            antwoord = (d.get("response") or "").strip()
            if len(opdracht) < 5 or len(antwoord) < 2:
                continue
            vraag = f"{opdracht}\n\n{context}" if context else opdracht
            # De categorie van Dolly zegt wat voor taak het is, en die nemen we
            # over: dan valt straks te meten of het model op leesvragen anders
            # scoort dan op open vragen.
            taak = {"closed_qa": "extractief", "summarization": "samenvatten",
                    "information_extraction": "extractief",
                    "open_qa": "openvraag", "general_qa": "openvraag",
                    "classification": "meerkeuze",
                    "brainstorming": "gesprek", "creative_writing": "gesprek"
                    }.get(d.get("category", ""), "gesprek")
            uit.append(_rij(vraag, antwoord, taak, "dolly", f"dolly:{i}", "en"))
    return uit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bronnen", default="aya,oasst,dolly")
    p.add_argument("--talen", default="nl,en")
    p.add_argument("--alle-aya", action="store_true",
                   help="ook de herannotaties van Aya, niet alleen origineel werk")
    p.add_argument("--seed", type=int, default=20250815)
    p.add_argument("--controleer", action="store_true")
    a = p.parse_args()

    bronnen = [b.strip() for b in a.bronnen.split(",") if b.strip() in BESTANDEN]
    talen = {t.strip() for t in a.talen.split(",")}
    print("Instructie- en gespreksdata van mensen (Apache 2.0 / CC BY-SA 3.0)")
    download(bronnen)

    alles: list[dict] = []
    for bron in bronnen:
        rijen = {"aya": lambda: uit_aya(talen, not a.alle_aya),
                 "oasst": lambda: uit_oasst(talen),
                 "dolly": lambda: uit_dolly(talen)}[bron]()
        per_taal: dict[str, int] = {}
        for r in rijen:
            per_taal[r["taal"]] = per_taal.get(r["taal"], 0) + 1
        print(f"  {bron:<8}{len(rijen):>8,}  " +
              ", ".join(f"{t}: {n:,}" for t, n in sorted(per_taal.items())))
        alles.extend(rijen)

    random.Random(a.seed).shuffle(alles)
    print(f"  {'samen':<8}{len(alles):>8,}")

    if a.controleer:
        print("\n  --controleer: niets weggeschreven.")
    else:
        write_jsonl(UIT, alles)
        print(f"\n  -> {UIT.relative_to(ROOT)}")
