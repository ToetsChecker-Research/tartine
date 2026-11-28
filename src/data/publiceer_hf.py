"""Zet het schone corpus om naar parquet en zet het klaar voor de Hub.

Waarom dit bestaat
------------------
De dataset is het tweede doel van dit project en op termijn het duurzame doel:
een model veroudert, een schoon en gedocumenteerd corpus niet. Zolang het corpus
alleen als `data/schoon/*.jsonl.gz` op een laptop staat is het van niemand. Dit
bestand is de brug tussen die bestanden en een dataset die iemand anders met een
regel kan laden:

    from datasets import load_dataset
    ds = load_dataset("<gebruiker>/boterham-nl", "wikipedia", split="train")

Waarom parquet en niet de jsonl.gz zoals ze er liggen
-----------------------------------------------------
De Hub kan gzip-jsonl lezen, dus dit had ook een kopieeropdracht kunnen zijn.
Drie redenen om het toch om te zetten:

1. De datasetviewer werkt alleen op parquet met een vast schema. Zonder viewer
   kan niemand de dataset bekijken voordat hij hem downloadt, en dat is precies
   de drempel die we niet willen.
2. `meta` is per bron een ander woordenboek. Een parquetkolom heeft één type,
   dus gaat `meta` er als JSON-tekst in. Dat is bewust: het schema blijft
   stabiel als er morgen een bron bijkomt met andere velden.
3. Kolomsgewijs met zstd is het ongeveer een derde kleiner dan gzip-jsonl, en
   een lezer die alleen `source` en `id` nodig heeft leest de tekst niet mee.

Indeling op de Hub
------------------
    data/<collectie>/<bron>-NNNN.parquet
    instructie/<split>/<taak>-NNNN.parquet
    README.md          datasetkaart met de tabel per bron
    HERKOMST.json      dezelfde tabel machineleesbaar

Elke bron is een eigen config, zodat iemand die alleen rechtspraak wil niet het
hele corpus hoeft te trekken. Daarnaast zijn er verzamelconfigs per collectie:
`nederlands` (de standaard) en `engels`, en `instructie` voor de
finetuningdata, met een config per taak.

Wat er niet mee gaat
--------------------
Een document gaat alleen mee als zijn licentie in `OPEN_LICENTIES` staat. Dat
houdt de examens eruit (hergebruik mag alleen ongewijzigd, en wij schonen de
tekst) en elk wikiwijs-arrangement waarvan de licentievelden elkaar
tegenspreken (zie `fetch_wikiwijs.py`). Het trainingscorpus houdt ze wel.

Gebruik
-------
    # snelle proefdataset uit een bestaande corpusbouw, hooguit 2.000 per bron
    python -m src.data.publiceer_hf --map data/schoon-vorig-25-08 --uit export/dataset-monster --per-bron-max 2000

    # het echte werk, zodra bouw_corpus.py klaar is
    python -m src.data.publiceer_hf --uit export/dataset

    # en dan pas naar buiten (vraagt HF_TOKEN uit de omgeving of uit .env)
    python -m src.data.publiceer_hf --uit export/dataset --push jouw-naam/boterham-nl

`--push` is met opzet een aparte stap en geen automatisch staartje van de
omzetting: uploaden is de enige handeling hier die niet terug te draaien is.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import (BRON_LICENTIE, LICENSES,  # noqa: E402
                             OPEN_LICENTIES, collectie_van, human,
                             licentiecode, read_jsonl)
from src.prompt import (ASSISTENT, EINDE, GEBRUIKER, SYSTEEM,  # noqa: E402
                        splits_denken)
from src.wakker import blijf_wakker  # noqa: E402

SCHOON_DIR = ROOT / "data" / "schoon"
UIT_DIR = ROOT / "export" / "dataset"
INSTRUCTIE = ROOT / "data" / "instructie" / "alles.jsonl.gz"
# Licentie per document voor de bronnen die er geen vaste hebben. Wordt tijdens
# het omzetten van het corpus gevuld en door de instructiestap gelezen, zodat
# die ook los te draaien is.
PER_DOCUMENT = ROOT / "data" / "state" / "licentie_per_document.json"

# Tekens per token, gemeten op 16-09-2026: 10.282.004.865 tokens (train plus
# val) over 35.647 MB tekst met de eigen tokenizer.
TEKENS_PER_TOKEN = 3.47

# De licentie van wat dit project zelf maakt: gegenereerde sommen, onzinvragen
# en de handgeschreven kennisvragen.
EIGEN_LICENTIE = "cc-by-4.0"

# Licenties van de instructiebronnen die niet uit het corpus komen. Staat een
# bron hier niet en ook niet in BRON_LICENTIE, dan wordt zijn licentie per
# document opgezocht in PER_DOCUMENT.
INSTRUCTIE_LICENTIE = {
    "squad_nl": "cc-by-sa-4.0",
    "gsm8k": "mit",
    "dolly": "cc-by-sa-3.0",
    "oasst": "apache-2.0",
    "aya": "apache-2.0",
    "tatoeba": "cc-by-2.0",
    "handgeschreven": EIGEN_LICENTIE,
}

# `gegenereerd` is per taak iets anders. Meerkeuze haalt definities en
# synoniemen uit Wiktionary; grammatica bouwt op corpuszinnen (waaronder
# Wikipedia) en de verbuigingstabellen van Wiktionary, en legt niet per zin vast
# waar die vandaan kwam. Beide dus onder de strengste licentie die erin kan
# zitten.
GEGENEREERD_LICENTIE = {
    "meerkeuze": "cc-by-sa-4.0",
    "grammatica": "cc-by-sa-4.0",
    "som": EIGEN_LICENTIE,
    "onbegrepen": EIGEN_LICENTIE,
    # Ronde 2 tot 4. Onbestaand, opdracht en gesprek komen uit eigen
    # sjablonen (verzonnen namen, brieven, begroetingen). Taal sorteert en telt
    # woorden en zinnen uit Wiktionary en Wikipedia, dus net als meerkeuze
    # onder de strengste licentie die erin kan zitten.
    "onbestaand": EIGEN_LICENTIE,
    "opdracht": EIGEN_LICENTIE,
    "gesprek": EIGEN_LICENTIE,
    "taal": "cc-by-sa-4.0",
}

# Eén op de vijftig groepen gaat naar validation. Op groep en niet op rij, om
# dezelfde reden als in finetune.splits_op_groep: twaalf formuleringen van
# hetzelfde feit horen niet aan beide kanten te staan.
VALIDATIE_DEEL = 50

INSTRUCTIE_VELDEN = {"prompt", "antwoord", "taak", "bron", "collectie", "groep",
                     "soort", "taal", "antwoordbaar"}

INSTRUCTIE_SCHEMA = pa.schema([
    ("messages", pa.list_(pa.struct([("role", pa.string()),
                                     ("content", pa.large_string())]))),
    ("reasoning", pa.large_string()),
    ("task", pa.string()),
    ("kind", pa.string()),
    ("answerable", pa.bool_()),
    ("language", pa.string()),
    ("source", pa.string()),
    ("source_document", pa.string()),
    ("license", pa.string()),
    ("collection", pa.string()),
    ("group", pa.string()),
    ("prompt_raw", pa.large_string()),
    ("completion_raw", pa.large_string()),
    ("meta", pa.string()),
])

# Een parquetbestand per bron loopt door tot een van deze twee vol is. 400 MB
# ruwe tekst is op schijf ongeveer 120 MB met zstd: klein genoeg om een
# afgebroken upload te hervatten, groot genoeg om niet duizenden bestanden te
# maken. De grens staat ook in tekens en niet alleen in rijen, want een bron met
# documenten van 300 kB (rechtspraak kent ze) zou bij 100.000 rijen 30 GB in het
# geheugen zetten voordat er iets wordt weggeschreven.
RIJEN_PER_BESTAND = 100_000
TEKENS_PER_BESTAND = 400_000_000

SCHEMA = pa.schema([
    ("text", pa.large_string()),
    ("source", pa.string()),
    ("license", pa.string()),
    ("id", pa.string()),
    ("url", pa.string()),
    ("collection", pa.string()),
    ("meta", pa.string()),
])


def licentie_van_document(doc: dict, bron: str) -> str:
    """De centrale tabel eerst, want oudere records dragen nog de code van toen."""
    return licentiecode(BRON_LICENTIE.get(bron) or doc.get("license") or "")


def reden_om_over_te_slaan(doc: dict, licentie: str) -> str | None:
    if licentie not in OPEN_LICENTIES:
        return f"licentie {licentie or 'onbekend'} is niet open"
    meta = doc.get("meta") or {}
    if isinstance(meta, dict) and meta.get("licentie_conflict"):
        return "licentievelden spreken elkaar tegen"
    return None


def getal(n: float) -> str:
    """Nederlandse duizendtallen: 1.234.567."""
    return f"{int(n):,}".replace(",", ".")


class Schrijver:
    """Verzamelt de rijen van één bron en schrijft ze in stukken weg."""

    def __init__(self, uit: Path, collectie: str, bron: str):
        self.uit = uit
        self.collectie = collectie
        self.map = uit / "data" / collectie
        self.map.mkdir(parents=True, exist_ok=True)
        self.bron = bron
        self.deel = 0
        self.rijen: list[dict] = []
        self.tekens = 0
        self.docs = 0
        self.tekens_totaal = 0
        self.licenties: Counter[str] = Counter()
        self.bestanden: list[str] = []

    def bij(self, doc: dict, licentie: str) -> None:
        tekst = doc.get("text") or ""
        meta = doc.get("meta")
        self.rijen.append({
            "text": tekst,
            "source": self.bron,
            "license": licentie,
            "id": doc.get("id") or "",
            "url": doc.get("url") or "",
            "collection": self.collectie,
            "meta": json.dumps(meta, ensure_ascii=False) if meta else "",
        })
        self.tekens += len(tekst)
        self.tekens_totaal += len(tekst)
        self.docs += 1
        self.licenties[licentie] += 1
        if len(self.rijen) >= RIJEN_PER_BESTAND or self.tekens >= TEKENS_PER_BESTAND:
            self.spoel()

    def spoel(self) -> None:
        if not self.rijen:
            return
        pad = self.map / f"{self.bron}-{self.deel:04d}.parquet"
        tabel = pa.Table.from_pylist(self.rijen, schema=SCHEMA)
        pq.write_table(tabel, pad, compression="zstd", compression_level=6)
        self.bestanden.append(pad.relative_to(self.uit).as_posix())
        self.deel += 1
        self.rijen = []
        self.tekens = 0


def omzetten(bron_map: Path, uit: Path, per_bron_max: int | None,
             alleen_collectie: str | None) -> dict:
    shards = sorted(bron_map.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(
            f"Geen shards in {bron_map}. Bouw eerst het corpus:\n"
            f"    python scripts/bouw_corpus.py --processen 8 --hervat")

    # Een vorige omzetting kan bronnen of delen hebben die er nu niet meer
    # zijn, en de configs pakken alles op wat er ligt.
    for oud in (uit / "data").rglob("*.parquet"):
        oud.unlink()
    schrijvers: dict[str, Schrijver] = {}
    weggelaten: dict[str, Counter] = defaultdict(Counter)
    per_document: dict[str, str] = {}
    gezien = 0
    begin = time.time()
    for n, shard in enumerate(shards):
        for doc in read_jsonl(shard):
            gezien += 1
            bron = (doc.get("source") or "onbekend").split(":", 1)[0]
            # Strikt: een bron zonder plek in de tabel zou anders stil in de
            # Nederlandse bak belanden, en dat is op 16-09-2026 gebeurd.
            collectie = collectie_van(bron)
            if alleen_collectie and collectie != alleen_collectie:
                continue
            licentie = licentie_van_document(doc, bron)
            if bron not in BRON_LICENTIE and doc.get("id"):
                per_document[doc["id"]] = licentie
            reden = reden_om_over_te_slaan(doc, licentie)
            if reden:
                weggelaten[bron][reden] += 1
                continue
            s = schrijvers.get(bron)
            if s is None:
                s = schrijvers[bron] = Schrijver(uit, collectie, bron)
            if per_bron_max is not None and s.docs >= per_bron_max:
                continue
            s.bij(doc, licentie)
            if gezien % 200_000 == 0:
                weg = sum(x.docs for x in schrijvers.values())
                print(f"  {getal(gezien)} gelezen, {getal(weg)} weggeschreven, "
                      f"{time.time() - begin:.0f}s", flush=True)
        # Bij een monster hoeft niet het hele corpus door de lezer. Pas stoppen
        # na de eerste shard, want daarvoor is niet bekend welke bronnen er zijn.
        if (per_bron_max is not None and n >= 1 and schrijvers
                and all(x.docs >= per_bron_max for x in schrijvers.values())):
            print(f"  monster vol na {n + 1} van de {len(shards)} shards")
            break

    for s in schrijvers.values():
        s.spoel()
    if per_bron_max is None and not alleen_collectie:
        PER_DOCUMENT.parent.mkdir(parents=True, exist_ok=True)
        PER_DOCUMENT.write_text(json.dumps(per_document, ensure_ascii=False),
                                encoding="utf-8")

    rapport = {
        "gemaakt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "uit_map": str(bron_map),
        "documenten_gelezen": gezien,
        "monster": per_bron_max,
        "bronnen": {},
        "weggelaten": {b: dict(c) for b, c in sorted(weggelaten.items())},
    }
    for bron, s in sorted(schrijvers.items()):
        rapport["bronnen"][bron] = {
            "collectie": s.collectie,
            "documenten": s.docs,
            "tekens": s.tekens_totaal,
            "licenties": dict(s.licenties),
            "bestanden": len(s.bestanden),
        }
    return rapport


_ROLLEN = {GEBRUIKER: "user", ASSISTENT: "assistant", SYSTEEM: "system"}
_BEURT = re.compile("(" + "|".join(re.escape(t) for t in _ROLLEN) + ")\n")


def berichten(prompt: str, antwoord: str) -> tuple[list[dict], str]:
    """(messages, reasoning) uit een prompt en antwoord in het eigen formaat.

    De eigen tokens zijn voor wie het model wil nabouwen; een onderzoeker wil
    een gesprek in de vorm die elke chattemplate kent. Beide gaan mee.
    """
    delen = _BEURT.split(prompt)
    uit: list[dict] = []
    for i in range(1, len(delen) - 1, 2):
        inhoud = delen[i + 1]
        if inhoud.endswith("\n"):
            inhoud = inhoud[:-1]
        inhoud = inhoud.removesuffix(EINDE)
        uit.append({"role": _ROLLEN[delen[i]], "content": inhoud})
    if uit and uit[-1]["role"] == "assistant" and not uit[-1]["content"]:
        uit.pop()
    denken, antw = splits_denken(antwoord)
    uit.append({"role": "assistant", "content": antw})
    return uit, denken


def licentie_van_voorbeeld(v: dict, per_document: dict[str, str]) -> tuple[str, str]:
    """(licentie, brondocument) van een instructievoorbeeld."""
    bron = v.get("bron") or ""
    kort = bron.split(":", 1)[0]
    groep = v.get("groep") or ""
    # Bij vertalen is de groep een paarnummer en geen document.
    document = (groep.split(":", 1)[1]
                if groep.startswith(kort + ":") and v.get("taak") != "vertalen" else "")
    if kort == "gegenereerd":
        return GEGENEREERD_LICENTIE.get(v.get("taak"), ""), ""
    if kort in INSTRUCTIE_LICENTIE:
        return INSTRUCTIE_LICENTIE[kort], document
    if kort in BRON_LICENTIE:
        return licentiecode(BRON_LICENTIE[kort]), document
    return per_document.get(document, ""), document


def instructie_omzetten(uit: Path, pad: Path = INSTRUCTIE,
                        max_rijen: int | None = None,
                        map_naam: str = "instructie") -> dict:
    if not pad.exists():
        raise SystemExit(f"Geen {pad}. Draai eerst scripts/ronde.py --tot samenvoegen")
    if not PER_DOCUMENT.exists():
        raise SystemExit(
            f"Geen {PER_DOCUMENT.name}. Die wordt geschreven bij een volledige "
            f"omzetting van het corpus; draai eerst zonder --alleen-instructie.")
    per_document = json.loads(PER_DOCUMENT.read_text(encoding="utf-8"))

    doel = uit / map_naam
    if doel.exists():
        for oud in doel.rglob("*.parquet"):
            oud.unlink()
    rijen: dict[tuple[str, str], list[dict]] = defaultdict(list)
    delen: Counter = Counter()
    tel: dict[str, Counter] = defaultdict(Counter)
    licenties: dict[str, Counter] = defaultdict(Counter)
    weggelaten: Counter = Counter()
    gezien = 0

    def spoel(sleutel: tuple[str, str]) -> None:
        split, taak = sleutel
        map_ = doel / split
        map_.mkdir(parents=True, exist_ok=True)
        tabel = pa.Table.from_pylist(rijen[sleutel], schema=INSTRUCTIE_SCHEMA)
        pq.write_table(tabel, map_ / f"{taak}-{delen[sleutel]:04d}.parquet",
                       compression="zstd", compression_level=6)
        delen[sleutel] += 1
        rijen[sleutel] = []

    for v in read_jsonl(pad):
        gezien += 1
        if max_rijen is not None and gezien > max_rijen:
            break
        licentie, document = licentie_van_voorbeeld(v, per_document)
        if licentie not in OPEN_LICENTIES:
            weggelaten[f"{v.get('bron', '?').split(':', 1)[0]}: "
                       f"licentie {licentie or 'onbekend'}"] += 1
            continue
        taak = v["taak"]
        groep = v.get("groep") or v["prompt"]
        split = ("validation" if zlib.crc32(groep.encode("utf-8")) % VALIDATIE_DEEL == 0
                 else "train")
        messages, denken = berichten(v["prompt"], v["antwoord"])
        rest = {k: w for k, w in v.items() if k not in INSTRUCTIE_VELDEN}
        rijen[(split, taak)].append({
            "messages": messages,
            "reasoning": denken,
            "task": taak,
            "kind": v.get("soort") or "",
            "answerable": v.get("antwoordbaar"),
            "language": v.get("taal") or ("en" if v.get("collectie") == "engels" else "nl"),
            "source": v.get("bron", "").split(":", 1)[0],
            "source_document": document,
            "license": licentie,
            "collection": v.get("collectie") or "",
            "group": v.get("groep") or "",
            "prompt_raw": v["prompt"],
            "completion_raw": v["antwoord"],
            "meta": json.dumps(rest, ensure_ascii=False) if rest else "",
        })
        tel[taak][split] += 1
        licenties[taak][licentie] += 1
        if len(rijen[(split, taak)]) >= RIJEN_PER_BESTAND:
            spoel((split, taak))
    for sleutel in list(rijen):
        if rijen[sleutel]:
            spoel(sleutel)

    return {
        "gemaakt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "bestand": pad.name,
        "gelezen": gezien,
        "taken": {t: {"train": c["train"], "validation": c["validation"],
                      "licenties": dict(licenties[t])}
                  for t, c in sorted(tel.items())},
        "weggelaten": dict(weggelaten),
    }


def _yaml_kop(rapport: dict, naam: str) -> str:
    """De YAML-kop van de datasetkaart.

    Niet decoratief: `configs` bepaalt wat `load_dataset` kan laden en wat de
    viewer laat zien. Staat een bron er niet in, dan bestaat hij voor een
    gebruiker niet.
    """
    bronnen = rapport["bronnen"]
    per_collectie: dict[str, list[str]] = defaultdict(list)
    for bron, r in bronnen.items():
        per_collectie[r["collectie"]].append(bron)

    docs = sum(r["documenten"] for r in bronnen.values())
    if docs < 1_000:
        maat = "n<1K"
    elif docs < 10_000:
        maat = "1K<n<10K"
    elif docs < 100_000:
        maat = "10K<n<100K"
    elif docs < 1_000_000:
        maat = "100K<n<1M"
    elif docs < 10_000_000:
        maat = "1M<n<10M"
    else:
        maat = "10M<n<100M"

    regels = ["---", "language:", "- nl"]
    if "engels" in per_collectie:
        regels.append("- en")
    regels += [
        "license: other",
        "license_name: publiek-domein-en-cc",
        "task_categories:",
        "- text-generation",
        "- question-answering",
        "- summarization",
        "- translation",
        f"pretty_name: {naam}",
        "size_categories:",
        f"- {maat}",
        "configs:",
    ]
    for collectie in ("nederlands", "engels", "bench"):
        if collectie not in per_collectie:
            continue
        regels.append(f"- config_name: {collectie}")
        regels.append("  data_files:")
        regels.append("  - split: train")
        regels.append(f"    path: data/{collectie}/*.parquet")
        if collectie == "nederlands":
            regels.append("  default: true")
    for bron, r in sorted(bronnen.items()):
        regels.append(f"- config_name: {bron}")
        regels.append("  data_files:")
        regels.append("  - split: train")
        regels.append(f"    path: data/{r['collectie']}/{bron}-*.parquet")
    instructie = rapport.get("instructie")
    if instructie:
        taken = [("instructie", "*")] + [(f"instructie-{t}", t)
                                          for t in instructie["taken"]]
        for naam, patroon in taken:
            regels.append(f"- config_name: {naam}")
            regels.append("  data_files:")
            for split in ("train", "validation"):
                regels.append(f"  - split: {split}")
                regels.append(f"    path: instructie/{split}/{patroon}-*.parquet")
    for naam, extra in sorted((rapport.get("instructie_extra") or {}).items()):
        regels.append(f"- config_name: {naam}")
        regels.append("  data_files:")
        for split in ("train", "validation"):
            regels.append(f"  - split: {split}")
            regels.append(f"    path: {naam}/{split}/*-*.parquet")
    regels.append("---")
    return "\n".join(regels)


INSTRUCTIE_KAART = """
## Instructiedata

Voorbeelden om een model op te finetunen, afgeleid uit de documenten hierboven
en uit een paar door mensen geschreven sets met een open licentie. Er is geen
taalmodel gebruikt om ze te maken. De vragen komen uit sjablonen of uit de bron
zelf (Kamervragen met het antwoord van de minister, door mensen geschreven
sets), de antwoorden uit de brontekst, en wat af te leiden is, is achteraf
gecontroleerd.

{tabel}
{weg}
**Hoe er gecontroleerd is.** Een extractief antwoord staat letterlijk in de
tekst die erbij hoort. Een onthoudingsvoorbeeld ("Dat staat er niet in") heeft
een tekst waarin geen antwoord van de gevraagde soort voorkomt, en heeft een
antwoordbare tweeling met dezelfde opdracht. Elke gegenereerde som is
nagerekend. De samenvattingen van rechtspraak zijn de inhoudsindicaties die bij
een uitspraak gepubliceerd worden, en ze zijn weggelaten als ze te veel noemen
dat niet in de uitspraak zelf staat.
Voorbeelden die een 13-gram delen met een EuroEval-testitem zijn eruit.

**Split.** Eén op de {deel} groepen staat in `validation`, gekozen op de crc32
van de kolom `group`. Een groep is het brondocument of het feit, dus
formuleringen van dezelfde vraag staan nooit aan beide kanten.

**Collecties.** `bench` is de train-split van SQuAD-nl en GSM8K. Wie wil
aantonen dat een model geen enkel benchmarkvoorbeeld heeft gezien, laat die
weg.

**Eigen werk.** Gegenereerde sommen, onzinvragen en de handgeschreven
kennisvragen vallen onder `{eigen}`.

| kolom | inhoud |
|---|---|
| `messages` | het gesprek als `role`/`content`, klaar voor een chattemplate |
| `reasoning` | de denkstappen vóór het antwoord, leeg als die er niet zijn |
| `task` | de taak, gelijk aan de config `instructie-<taak>` |
| `kind` | de soort binnen de taak (datum, bedrag, foutsoort, ...) |
| `answerable` | bij lees- en onthoudingsvragen: staat het antwoord in de tekst |
| `language` | `nl` of `en` |
| `source` | waar de tekst vandaan komt |
| `source_document` | het `id` van het brondocument in het corpus, als dat er is |
| `license` | licentiecode van dit voorbeeld |
| `collection` | `nederlands`, `engels` of `bench` |
| `group` | sleutel voor de split |
| `prompt_raw`, `completion_raw` | het voorbeeld in het eigen promptformaat met speciale tokens |
| `meta` | overige velden als JSON-tekst |
"""


# Latere finetunerondes staan als eigen config naast `instructie`, en die
# blijft zoals hij gepubliceerd is. Wie met ronde 1 werkte, moet dezelfde data
# terug kunnen vinden; een nieuwere ronde is een andere set en geen correctie
# op de vorige.
EXTRA_INSTRUCTIE_KAART = {
    "instructie-r4": """
### Ronde 4 (`{config}`)

De finetunedata van ronde 4 van Boterham 0.5B, november 2026. Waar
`instructie` de data van ronde 1 is, is dit de mix waarop het gepubliceerde
model het laatst getraind is. Hij gebruikt dezelfde soorten
bronnen en dezelfde controles, met taken die in ronde 1 ontbraken:

- `ner`: namen van personen, plaatsen en organisaties uit Wikipedia, in de
  vorm van CoNLL-nl;
- `sentiment`: het oordeel van de spreker zelf in Kamerdebatten;
- `vervolg`: de volgende zin binnen hetzelfde stuk tekst;
- `formaat`: leesvragen uit SQuAD-nl in andere antwoordvormen;
- `rag`: vragen bij genummerde passages, met de passage als bron;
- `uitleg` en `doorvragen`: uitleg en vervolgvragen bij Wikipedia en
  Rijksoverheid.nl;
- `onbestaand`: vragen over dingen die niet bestaan, gecontroleerd tegen alle
  Wikipedia-titels.

Exacte dubbelen zijn eruit, per prompt staan hooguit drie antwoorden, en
voorbeelden die op een EuroEval-testitem of een eigen toetsvraag lijken zijn
weggelaten. De split is dezelfde als bij `instructie`: op de crc32 van `group`.

{tabel}
{weg}""",
}


def datasetkaart(rapport: dict, naam: str) -> str:
    bronnen = rapport["bronnen"]
    docs = sum(r["documenten"] for r in bronnen.values())
    tekens = sum(r["tekens"] for r in bronnen.values())
    tokens = int(tekens / TEKENS_PER_TOKEN)
    per_collectie: Counter = Counter()
    for r in bronnen.values():
        per_collectie[r["collectie"]] += r["tekens"]

    tabel = ["| bron | collectie | documenten | tekens | licentie |",
             "|---|---|---:|---:|---|"]
    gebruikt: set[str] = set()
    for bron, r in sorted(bronnen.items(), key=lambda kv: -kv[1]["tekens"]):
        gebruikt.update(r["licenties"])
        lic = ", ".join(f"`{c}`" for c in sorted(r["licenties"]))
        tabel.append(f"| `{bron}` | {r['collectie']} | {getal(r['documenten'])} | "
                     f"{getal(r['tekens'])} | {lic} |")
    collecties = ", ".join(f"{c} {100 * n / max(tekens, 1):.0f}%"
                           for c, n in per_collectie.most_common())

    weg = rapport.get("weggelaten") or {}
    weg_regels = [f"| `{b}` | {reden} | {getal(n)} |"
                  for b, redenen in weg.items() for reden, n in redenen.items()]
    weggelaten = ""
    if weg_regels:
        weggelaten = "\n".join(
            ["Deze documenten zitten wel in het trainingscorpus, maar niet in deze "
             "publicatie:", "", "| bron | reden | documenten |", "|---|---|---:|"]
            + weg_regels)

    instructie = rapport.get("instructie")
    instructiedeel = ""
    if instructie:
        rijen = ["| taak | train | validation | licenties |", "|---|---:|---:|---|"]
        tr = va = 0
        for taak, t in instructie["taken"].items():
            gebruikt.update(t["licenties"])
            tr += t["train"]
            va += t["validation"]
            lic = ", ".join(f"`{c}`" for c in sorted(t["licenties"]))
            rijen.append(f"| `{taak}` | {getal(t['train'])} | "
                         f"{getal(t['validation'])} | {lic} |")
        rijen.append(f"| **totaal** | **{getal(tr)}** | **{getal(va)}** | |")
        iweg = instructie.get("weggelaten") or {}
        iweg_tekst = ""
        if iweg:
            iweg_tekst = ("\nNiet meegenomen omdat de licentie niet vast te stellen "
                          "of niet open is: " + ", ".join(
                              f"{k} ({getal(n)})" for k, n in sorted(iweg.items())) + ".\n")
        instructiedeel = INSTRUCTIE_KAART.format(
            tabel="\n".join(rijen), weg=iweg_tekst, naam=naam,
            eigen=EIGEN_LICENTIE, deel=VALIDATIE_DEEL)
    for extra_naam, extra in sorted((rapport.get("instructie_extra") or {}).items()):
        rijen = ["| taak | train | validation | licenties |", "|---|---:|---:|---|"]
        tr = va = 0
        for taak, t in extra["taken"].items():
            gebruikt.update(t["licenties"])
            tr += t["train"]
            va += t["validation"]
            lic = ", ".join(f"`{c}`" for c in sorted(t["licenties"]))
            rijen.append(f"| `{taak}` | {getal(t['train'])} | "
                         f"{getal(t['validation'])} | {lic} |")
        rijen.append(f"| **totaal** | **{getal(tr)}** | **{getal(va)}** | |")
        eweg = extra.get("weggelaten") or {}
        eweg_tekst = ""
        if eweg:
            eweg_tekst = ("\nNiet meegenomen omdat de licentie niet vast te stellen "
                          "of niet open is: " + ", ".join(
                              f"{k} ({getal(n)})" for k, n in sorted(eweg.items())) + ".\n")
        instructiedeel += EXTRA_INSTRUCTIE_KAART.get(extra_naam, "").format(
            tabel="\n".join(rijen), weg=eweg_tekst, naam=naam,
            config=extra_naam)

    licentielijst = "\n".join(f"| `{c}` | {LICENSES.get(c, c)} |"
                              for c in sorted(gebruikt))

    monster = ""
    if rapport.get("monster"):
        monster = (
            f"\n> **Dit is een monster.** Per bron staan hier hooguit "
            f"{getal(rapport['monster'])} documenten in, zodat de vorm te "
            f"bekijken is zonder de hele set te trekken. De volledige dataset "
            f"volgt.\n")

    laadvoorbeeld = (
        "```python\n"
        "from datasets import load_dataset\n\n"
        f'nl = load_dataset("{naam}", "nederlands", split="train", streaming=True)\n'
        f'recht = load_dataset("{naam}", "rechtspraak", split="train")\n'
        f'sft = load_dataset("{naam}", "instructie")  # ronde 1, train en validation\n'
        f'r4 = load_dataset("{naam}", "instructie-r4")  # ronde 4\n'
        "```")

    return f"""{_yaml_kop(rapport, naam)}

# {naam}

**In English.** An openly licensed pretraining corpus centred on Dutch, with
an English collection alongside it, plus a verified Dutch instruction set.
Every document is public domain under Dutch or Belgian copyright law, Creative
Commons, or covered by an explicit reuse decision. Nothing is scraped from the
open web and nothing is written by another language model. Each row carries its
own license code, and each instruction example points to the document it was
derived from.

Een tekstcorpus met het Nederlands als kern en een Engelse collectie ernaast,
plus een gecontroleerde Nederlandstalige instructieset. Alles bestaat uit
rechtmatig herbruikbaar materiaal: publiek domein op grond van de Auteurswet,
Creative Commons, of een uitdrukkelijk hergebruikbesluit. Er zit niets in dat
van het open web is geschraapt.
{monster}
Corpus: **{getal(docs)} documenten**, **{getal(tekens)} tekens**, ongeveer
**{getal(tokens)} tokens** (op de eigen tokenizer, {TEKENS_PER_TOKEN} tekens per
token). Verdeling in tekens: {collecties}. Kies de config `nederlands` voor
alleen het Nederlandse deel.

## Waarom deze dataset er is

Goed Nederlands trainingsmateriaal is niet schaars, het is onverzameld. Wat hier
ligt komt uit bronnen die iedereen mag gebruiken en die tot nu toe niet in één
set bij elkaar stonden: rechtspraak, wetgeving, parlementaire stukken en
debatten, Europese teksten, Wikimedia en open lesmateriaal. De set hoort bij een
project dat wil laten zien dat een bruikbaar Nederlands taalmodel te trainen is
zonder staatssteun en zonder geschraapte data.

De dataset is daarbij het eigenlijke product. Een model veroudert binnen een
jaar, een schoon en gedocumenteerd corpus niet.

## Wat er in zit

{chr(10).join(tabel)}

## Hoe het is schoongemaakt

Per document, in deze volgorde:

1. **Normaliseren.** Unicode naar NFC, aanhalingstekens en streepjes
   gelijkgetrokken, harde regeleinden binnen een alinea eruit.
2. **Boilerplate weg.** Kopregels, paginanummers, navigatie en de vaste staart
   van elke bron, per bron apart afgeregeld.
3. **Kwaliteitsfilter.** Te kort, te veel cijfers of leestekens, te weinig
   Nederlands, te veel herhaling binnen een document.
4. **PII wissen.** Namen, adressen, telefoonnummers, rekeningnummers en
   burgerservicenummers worden vervangen door een aanduiding tussen blokhaken.
   Rechtspraak.nl is zelf al gepseudonimiseerd; dit is de tweede lezing.
5. **Decontaminatie.** Documenten die overlappen met de testsets van de
   benchmarks waarop het model gemeten wordt gaan eruit. Vóór het trainen en
   niet erna, want een score op een corpus dat de testset bevat is geen score.
6. **Deduplicatie.** MinHash binnen elke bouwronde. Zie de beperkingen
   hieronder.

{weggelaten}

## Licenties

Elk document en elk instructievoorbeeld draagt zijn eigen licentiecode in de
kolom `license`. Deze codes komen voor:

| code | betekenis |
|---|---|
{licentielijst}

De grondslagen die het vaakst voorkomen zijn artikel 11 en artikel 15b van de
Auteurswet. Artikel 11 zegt dat er geen auteursrecht rust op wetten, besluiten,
verordeningen en rechterlijke uitspraken. Artikel 15b regelt het hergebruik van
ander werk dat door of vanwege de openbare macht openbaar is gemaakt, tenzij het
auteursrecht uitdrukkelijk is voorbehouden. Voor Belgisch materiaal geldt de
tegenhanger in artikel XI.172 van het Wetboek van economisch recht.

Wat dat betekent voor hergebruik: het materiaal is vrij herbruikbaar, maar de
CC BY-SA-delen (Wikimedia, een deel van het lesmateriaal) dragen hun
naamsvermelding en gelijk-delen-verplichting mee. Kijk dus naar de kolom
`license` per document en niet naar één regel bovenaan.

## Velden

| kolom | inhoud |
|---|---|
| `text` | de schoongemaakte tekst |
| `source` | de bron, gelijk aan de confignaam |
| `license` | licentiecode van dit document |
| `id` | stabiele sleutel binnen de bron (ECLI, dossiernummer, paginatitel) |
| `url` | waar het vandaan komt |
| `collection` | `nederlands` of `engels` |
| `meta` | resterende brongegevens als JSON-tekst |
{instructiedeel}
## Bekende beperkingen

- **Deduplicatie per ronde.** Het corpus is in twee rondes gebouwd, en
  bijna-dubbelen tússen die rondes zijn niet gezocht. Exacte dubbelen van
  hetzelfde document zijn uitgesloten doordat elke bron zijn id's bijhoudt.
- **Licentieversies uit de Common Pile.** Bij `doab_en`, `pressbooks_en`,
  `libretexts_en`, `news_en`, `oercommons_en`, `pdreview_en` en `pubmed_en`
  zijn CC-licenties van versie 2.0 tot 3.0 bij het ophalen als 4.0 vastgelegd.
  De oorspronkelijke versie staat in de Common Pile zelf.
- **Register.** Formeel en schriftelijk Nederlands overheerst. Losse
  spreektaal staat er nauwelijks in.
- **Europarl** is deels vertaald Nederlands; het origineel was vaak een andere
  taal.
- **PII.** Het wissen is regelgebaseerd en mist dus gevallen. Rechtspraak.nl
  pseudonimiseert zelf ook.

## Wat er bewust niet in zit

Geen geschraapte websites, geen fora, geen sociale media, geen krantenarchieven
waarvan het auteursrecht nog loopt, en geen tekst die door een ander taalmodel
is gegenereerd. Dat kost register: ontspannen, alledaags Nederlands is in
officiële bronnen schaars. Kamervragen en Handelingen vangen daar een deel van
op, want dat is gewone taal over elk denkbaar onderwerp.

## Laden

{laadvoorbeeld}

## Verantwoording

`HERKOMST.json` naast deze kaart bevat de tellingen per bron en per taak in
machineleesbare vorm.
"""


def openbaar_rapport(rapport: dict) -> dict:
    """Het rapport zonder lokale paden en bestandsnamen.

    HERKOMST.json gaat mee naar de Hub. Het pad van de bouwmap en de naam van
    het bronbestand zeggen buitenstaanders niets en verwijzen naar een
    werkmap die niet openbaar is.
    """
    uit = {k: v for k, v in rapport.items() if k != "uit_map"}
    if isinstance(uit.get("instructie"), dict):
        uit["instructie"] = {k: v for k, v in uit["instructie"].items() if k != "bestand"}
    if isinstance(uit.get("instructie_extra"), dict):
        uit["instructie_extra"] = {
            n: {k: v for k, v in r.items() if k != "bestand"}
            for n, r in uit["instructie_extra"].items()}
    return uit


def schrijf_kaart(uit: Path, rapport: dict, naam: str) -> None:
    rapport = openbaar_rapport(rapport)
    (uit / "HERKOMST.json").write_text(
        json.dumps(rapport, ensure_ascii=False, indent=2), encoding="utf-8")
    (uit / "README.md").write_text(datasetkaart(rapport, naam), encoding="utf-8")


def _token() -> str:
    t = os.environ.get("HF_TOKEN")
    if t:
        return t
    env = ROOT / ".env"
    if env.exists():
        for regel in env.read_text(encoding="utf-8").splitlines():
            if regel.startswith("HF_TOKEN="):
                return regel.split("=", 1)[1].strip()
    raise SystemExit("Geen HF_TOKEN in de omgeving en niet in .env")


def _upload_werker(uit: str, repo: str, prive: bool, token: str,
                   werkers: int) -> None:
    """Doet de upload zelf. Draait in een kindproces, zie `push`."""
    from huggingface_hub import HfApi

    HfApi(token=token).upload_large_folder(
        folder_path=uit, repo_id=repo, repo_type="dataset", private=prive,
        num_workers=werkers, print_report_every=60)


def _verbindingen(pid: int) -> int:
    """Aantal openstaande netwerkverbindingen van dit proces."""
    import psutil

    try:
        return sum(1 for c in psutil.Process(pid).net_connections(kind="tcp")
                   if c.status == psutil.CONN_ESTABLISHED)
    except Exception:
        # Het proces kan net geëindigd zijn, en op sommige systemen mag een
        # proces de verbindingen van een ander niet opvragen. Dan liever geen
        # oordeel dan een verkeerd oordeel: doe alsof er verkeer is.
        return 1


def push(uit: Path, repo: str, prive: bool, werkers: int = 4,
         stilte: int = 1200, pogingen: int = 10, doel=None,
         interval: int = 30) -> None:
    """Uploadt de map, met een hartslag eromheen.

    Waarom die hartslag er is, en wat hij níet is. Op 19-09-2026 leek een
    upload van 11 GB twee uur lang vast te lopen: de teller bleef op 17 van de
    137 bestanden staan, het verkeer zakte naar 1,2 MB per minuut en het proces
    had op het moment van meten geen enkele openstaande verbinding. Die upload
    bleek vijf minuten later gewoon klaar. De teller was misleidend, niet de
    upload: Xet ontdubbelt, dus de meeste bestanden hoeven nauwelijks data over
    de lijn en tellen niet mee in `pre-uploaded`, en de laatste fase is een
    stille reeks commits.

    Wat daarvan overblijft is dit: een upload kan écht hangen, en de
    voortgangsteller zegt dan hetzelfde als wanneer hij bijna klaar is. Deze
    hartslag is de vangnetversie, met een ruime grens (twintig minuten zonder
    ook maar één verbinding) juist omdat een stille periode normaal blijkt te
    zijn. Hij is er om een nacht voor niets te voorkomen, niet om een trage
    upload op te jagen.

    De upload draait daarom in een kindproces en dit proces telt elke halve
    minuut de verbindingen. Blijft dat `stilte` seconden achtereen nul, dan
    gaat het kind eruit en begint er een nieuw. Dat is goedkoop, want
    `upload_large_folder` weet per bestand wat er al ligt en pakt de draad op
    waar hij lag. Zet `stilte` op 0 om het vangnet uit te zetten.

    `werkers` staat op vier en niet op de standaard. Tien gelijktijdige
    uploads op een lijn van 9 Mbit/s betekent dat elke verbinding een tiende
    van de bandbreedte krijgt en dus tien keer zo lang openstaat.
    """
    import multiprocessing as mp

    from huggingface_hub import HfApi

    token = _token()
    HfApi(token=token).create_repo(repo, repo_type="dataset", private=prive,
                                   exist_ok=True)
    adres = f"https://huggingface.co/datasets/{repo}"
    print(f"Uploaden naar {adres} ({werkers} werkers, hartslag "
          f"{stilte // 60} min)", flush=True)

    for poging in range(1, pogingen + 1):
        # `doel` bestaat voor de test: die zet er een nepupload in die
        # blijft hangen, zodat de hartslag te meten is zonder 11 GB en zonder
        # de Hub. In gebruik is het altijd `_upload_werker`.
        kind = mp.Process(target=doel or _upload_werker,
                          args=(str(uit), repo, prive, token, werkers),
                          daemon=False)
        kind.start()
        stil_sinds: float | None = None
        vastgelopen = False
        while kind.is_alive():
            time.sleep(interval)
            if not kind.is_alive():
                break
            if stilte <= 0 or _verbindingen(kind.pid) > 0:
                stil_sinds = None
                continue
            if stil_sinds is None:
                stil_sinds = time.time()
            elif time.time() - stil_sinds >= stilte:
                stil = int(time.time() - stil_sinds)
                print(f"\n!! Geen enkele verbinding in {stil // 60} minuten. "
                      f"De upload hangt; opnieuw beginnen "
                      f"(poging {poging} van {pogingen}).", flush=True)
                kind.terminate()
                kind.join(30)
                if kind.is_alive():
                    kind.kill()
                vastgelopen = True
                break
        kind.join()
        if not vastgelopen and kind.exitcode == 0:
            print(f"Klaar. {adres}")
            return
        if not vastgelopen:
            print(f"\n!! De upload stopte met code {kind.exitcode}. "
                  f"Opnieuw (poging {poging} van {pogingen}).", flush=True)
        time.sleep(10)

    raise SystemExit(
        f"\n!! Na {pogingen} pogingen nog niet klaar. Wat er ligt is niet "
        f"kwijt: draai hetzelfde commando opnieuw en hij pakt de draad op.")


def main() -> None:
    p = argparse.ArgumentParser(description="Corpus naar parquet en naar de Hub")
    p.add_argument("--map", type=Path, default=SCHOON_DIR,
                   help="map met schone shards (standaard data/schoon)")
    p.add_argument("--uit", type=Path, default=UIT_DIR)
    p.add_argument("--per-bron-max", type=int, default=None,
                   help="hooguit zoveel documenten per bron; maakt een monster")
    p.add_argument("--collectie", default=None,
                   help="alleen deze collectie omzetten (nederlands of engels)")
    p.add_argument("--naam", default="boterham-nl",
                   help="naam zoals die in de datasetkaart komt te staan")
    p.add_argument("--push", metavar="REPO", default=None,
                   help="upload de map naar deze dataset-repo op de Hub")
    p.add_argument("--prive", action="store_true",
                   help="maak de repo besloten in plaats van openbaar")
    p.add_argument("--werkers", type=int, default=4,
                   help="gelijktijdige uploads; lager is trager maar stabieler")
    p.add_argument("--stilte", type=int, default=20,
                   help="minuten zonder verbinding voordat de upload opnieuw "
                        "begint; 0 zet dat vangnet uit")
    p.add_argument("--pogingen", type=int, default=10,
                   help="hoe vaak de upload opnieuw mag beginnen")
    p.add_argument("--alleen-kaart", action="store_true",
                   help="niets omzetten, alleen README.md opnieuw schrijven")
    p.add_argument("--alleen-instructie", action="store_true",
                   help="alleen de instructiedata omzetten, het corpus laten staan")
    p.add_argument("--zonder-instructie", action="store_true")
    p.add_argument("--extra-instructie", nargs=2, metavar=("PAD", "CONFIG"),
                   default=None,
                   help="een latere finetuneronde als eigen config naast "
                        "`instructie`, bv. data/instructie/ronde4-schoon.jsonl.gz "
                        "instructie-r4; zet verder niets om")
    a = p.parse_args()

    uit = a.uit if a.uit.is_absolute() else ROOT / a.uit
    bron_map = a.map if a.map.is_absolute() else ROOT / a.map
    uit.mkdir(parents=True, exist_ok=True)
    blijf_wakker("dataset omzetten en uploaden")

    if a.extra_instructie:
        pad, config = Path(a.extra_instructie[0]), a.extra_instructie[1]
        if config not in EXTRA_INSTRUCTIE_KAART:
            raise SystemExit(f"Geen kaarttekst voor {config} in EXTRA_INSTRUCTIE_KAART")
        rapport = json.loads((uit / "HERKOMST.json").read_text(encoding="utf-8"))
        r = instructie_omzetten(uit, ROOT / pad if not pad.is_absolute() else pad,
                                map_naam=config)
        rapport.setdefault("instructie_extra", {})[config] = r
        for taak, t in r["taken"].items():
            print(f"  {config} {taak:<14} {getal(t['train']):>9s} train "
                  f"{getal(t['validation']):>7s} validation")
        for reden, n in r["weggelaten"].items():
            print(f"  {config} weggelaten: {reden} ({getal(n)})")
        schrijf_kaart(uit, rapport, a.naam)
        return

    if a.alleen_kaart or a.alleen_instructie:
        rapport = json.loads((uit / "HERKOMST.json").read_text(encoding="utf-8"))
    else:
        rapport = omzetten(bron_map, uit, a.per_bron_max, a.collectie)
    if a.alleen_instructie or not (a.alleen_kaart or a.zonder_instructie):
        rapport["instructie"] = instructie_omzetten(
            uit, max_rijen=None if a.per_bron_max is None else 20 * a.per_bron_max)
        for taak, t in rapport["instructie"]["taken"].items():
            print(f"  instructie {taak:<14} {getal(t['train']):>9s} train "
                  f"{getal(t['validation']):>7s} validation")
        for reden, n in rapport["instructie"]["weggelaten"].items():
            print(f"  instructie weggelaten: {reden} ({getal(n)})")
    schrijf_kaart(uit, rapport, a.naam)

    docs = sum(r["documenten"] for r in rapport["bronnen"].values())
    tekens = sum(r["tekens"] for r in rapport["bronnen"].values())
    print(f"\n{getal(docs)} documenten, {getal(tekens)} tekens, "
          f"{len(rapport['bronnen'])} bronnen naar {uit}")
    for bron, r in sorted(rapport["bronnen"].items(), key=lambda kv: -kv[1]["tekens"]):
        print(f"  {bron:22s} {getal(r['documenten']):>10s} docs  "
              f"{human(r['tekens']):>8s} tekens")

    if a.push:
        push(uit, a.push, a.prive, werkers=a.werkers,
             stilte=a.stilte * 60, pogingen=a.pogingen)


if __name__ == "__main__":
    main()
