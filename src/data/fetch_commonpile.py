"""Engelse pretrainingdata uit de Common Pile, met een tokenbudget.

Wat de Common Pile is
---------------------
Een verzameling van 8 TB Engelse tekst waarvan de samenstellers per document
de licentie hebben nagelopen: alleen openlijk gelicentieerd en publiek domein
materiaal (EleutherAI e.a., 2025). Dat is precies de standaard die dit project
zichzelf oplegt, en het scheelt ons dat we tien bronnen apart moeten ophalen en
zelf op licentie moeten uitzoeken.

Ze zijn er eerlijk over dat het niet waterdicht is: "license laundering and
inaccurate metadata can cause us to erroneously assign the incorrect license to
some documents". Elk document draagt daarom zijn eigen licentie mee in
`metadata.license`, en die nemen we over in plaats van er een aan te nemen. Wat
geen herkenbare licentie heeft gaat er hier uit.

Waarom niet gewoon alles
------------------------
Omdat het niet past en niet nodig is. De laptop heeft ruim 100 GB vrij en het
doel is 10 miljard Engelse tokens, dus ongeveer 40 GB tekst. Deze fetcher werkt
daarom met een budget in tekens per deelverzameling en stopt zodra het gehaald
is. Shards worden één voor één opgehaald en na verwerking weggegooid, zodat er
nooit meer dan één op de schijf staat.

Welke delen, en waarom juist die
--------------------------------
Het Nederlandse deel van dit corpus is 77% juridisch en parlementair. Er is dus
geen enkele reden om aan de Engelse kant nóg meer formeel proza te stapelen.
Wat ontbreekt is informeel en verhalend: mensen die tegen elkaar praten, en
lopende tekst die niet uit een sjabloon komt.

    stackexchange   31M documenten, 89,7 GB. Vraag en antwoord met commentaar,
                    door mensen geschreven, informeel-technisch. CC BY-SA per
                    document. Dit is de beste schone informele Engelse bron die
                    er bestaat en daarom heeft hij het grootste aandeel.
    gutenberg       Romans en verhalen: dialoog, vertelling, en zinnen die geen
                    enkele overheid ooit zou schrijven. Publiek domein.
    ubuntu_irc      Chatlogs. Nog informeler dan Stack Exchange, met alle
                    rommeligheid die daarbij hoort. Klein gehouden.
    wikimedia       Encyclopedisch, als tegenwicht. Klein, want enwiki halen we
                    al rechtstreeks bij de dump op.
    pubmed          Wetenschappelijke abstracts en artikelen, CC BY. Klein
                    gehouden: het register is formeel, maar de abstracts zijn
                    samenvatparen en dat is een taak waar we data voor zoeken.

Bewust níet: `caselaw_access_project` (Amerikaanse rechtspraak, want juridisch
proza hebben we ruim genoeg), `uspto` (octrooien, extreem formeel en
sjabloonmatig) en `stackv2_edu` (code, apart onderwerp met een eigen afweging).

Gebruik
-------
    python -m src.data.fetch_commonpile --tel
    python -m src.data.fetch_commonpile --budget 40
    python -m src.data.fetch_commonpile --delen stackexchange --budget 20
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import urllib.request
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, RAW_DIR, STATE_DIR,  # noqa: E402
                             Document, Progress, write_jsonl)

STAND_PAD = STATE_DIR / "commonpile.json"


def _stand() -> dict:
    """Welke shards al verwerkt zijn, per deel, met de opbrengst erbij.

    Zonder dit begint een tweede run bovenaan de shardlijst en schrijft hij
    alles nog een keer in dezelfde `.jsonl.gz`, want er wordt aangevuld. Dat is
    op 20-08-2026 bijna gebeurd bij het ophogen van het budget.
    """
    if STAND_PAD.exists():
        return json.loads(STAND_PAD.read_text(encoding="utf-8"))
    return {}


def _bewaar(stand: dict) -> None:
    STAND_PAD.write_text(json.dumps(stand, indent=1), encoding="utf-8")

HF = "https://huggingface.co/api/datasets/common-pile/{repo}"
BESTAND = "https://huggingface.co/datasets/common-pile/{repo}/resolve/main/{naam}"

# naam -> (repo op HuggingFace, aandeel van het budget)
#
# De aandelen zijn een keuze en geen meting: ze volgen uit welk register in dit
# corpus het dunst is. Informeel eerst, formeel als bijvangst.
# De aandelen zijn afgestemd op wat er ís: een deel dat maar 0,3G tekens groot
# is en 5% van het budget krijgt, laat de rest van dat budget liggen, want een
# niet-opgemaakt aandeel wordt niet herverdeeld. Vandaar dat de kleine delen een
# aandeel hebben dat ongeveer hun hele omvang is, en de grote delen de rest.
# Omvang gemeten op 20-08-2026 via de tree-API (gz-bytes maal ruwweg 3).
DELEN = {
    # naam            repo                             aandeel   beschikbaar
    "stackexchange": ("stackexchange_filtered",        0.611), # ~110G tekens
    "doab_en":       ("doab_filtered",                 0.207), # ~10G
    "ubuntu_irc":    ("ubuntu_irc_filtered",           0.061), # ~5,7G
    "gutenberg_en":  ("project_gutenberg_filtered",    0.042), # ~24G
    "pressbooks_en": ("pressbooks_filtered",           0.026), # ~0,6G
    "pubmed_en":     ("pubmed_filtered",               0.020), # ~140G
    "libretexts_en": ("libretexts_filtered",           0.013), # ~0,3G
    "news_en":       ("news_filtered",                 0.013), # ~0,3G
    "oercommons_en": ("oercommons_filtered",           0.004), # ~0,1G
    "pdreview_en":   ("public_domain_review_filtered", 0.003), # ~0,06G
    # Wikipedia zit hier ook in, en daarom staat dit deel NIET in STANDAARD:
    # enwiki halen we zelf uit de dump op (`fetch_wikidump wikipedia_en`), en
    # dezelfde encyclopedie twee keer in dezelfde mix is geen extra kennis maar
    # een dubbeling die pas bij `dedup.py` opvalt, als hij daar al opvalt.
    "wikimedia_en":  ("wikimedia_filtered",            0.000), # ~68G
    # Code. Eigen run met een eigen budget, want het dient een ander doel dan
    # de Engelse prozamix: structuur en redeneren in stappen.
    "code":          ("stackv2_edu_filtered",          1.000), # ~250G
}

# Wat een run zonder --delen ophaalt: alles behalve code.
STANDAARD = [n for n in DELEN if n not in ("code", "wikimedia_en")]

# Licentiecodes die wij kennen, met de vorm waarin de Common Pile ze opschrijft.
# Een document met iets anders erin gaat eruit: liever minder data dan een
# regel in de datasheet die we niet kunnen verdedigen.
# De versie blijft staan. Tot 16-09-2026 werd 2.0 tot 3.0 hier naar 4.0
# opgetild, en in de documenten van vóór die datum is de oorspronkelijke versie
# dus niet meer terug te vinden.
LICENTIEKAART = {
    "cc-by-sa-4.0": "cc-by-sa-4.0", "cc-by-sa-3.0": "cc-by-sa-3.0",
    "cc-by-sa-2.5": "cc-by-sa-2.5", "cc-by-4.0": "cc-by-4.0",
    "cc-by-3.0": "cc-by-3.0", "cc-by-2.0": "cc-by-2.0",
    "cc0-1.0": "cc0-1.0", "cc0": "cc0-1.0", "pd": "pd", "public-domain": "pd",
    "mit": "mit", "apache-2.0": "apache-2.0",
}


def _shardnamen(repo: str) -> list[str]:
    r = requests.get(HF.format(repo=repo), timeout=120)
    r.raise_for_status()
    namen = [s["rfilename"] for s in r.json().get("siblings", [])]
    return sorted(n for n in namen
                  if n.endswith((".json.gz", ".jsonl.gz", ".parquet")))


def _licentie_uit(meta: dict) -> str | None:
    """De licentie van dit ene document, genormaliseerd, of None.

    De Common Pile schrijft hem soms als code ("cc-by-sa-4.0") en soms als URL
    ("https://creativecommons.org/licenses/by-sa/4.0/"). Allebei worden hier
    herkend; alles wat overblijft is onbekend en dus weg.
    """
    ruw = str(meta.get("license") or "").strip().lower()
    if not ruw:
        return None
    # "Public Domain" en "public-domain" zijn dezelfde licentie, en op
    # 20-08-2026 kostte dat verschil 236.591 documenten: heel ubuntu_irc en heel
    # gutenberg schreven het met een spatie, stonden daarmee niet in de kaart,
    # en werden stilletjes als "onbekende licentie" weggegooid. Spaties en
    # liggende streepjes worden daarom eerst gelijkgetrokken.
    sleutel = re.sub(r"[\s_]+", "-", ruw)
    if sleutel in LICENTIEKAART:
        return LICENTIEKAART[sleutel]
    if ruw in LICENTIEKAART:
        return LICENTIEKAART[ruw]
    for sleutel, waarde in LICENTIEKAART.items():
        if sleutel in ruw:
            return waarde
    if "creativecommons.org/publicdomain" in ruw:
        return "cc0-1.0"
    if "creativecommons.org/licenses/by-sa" in ruw:
        return "cc-by-sa-4.0"
    if "creativecommons.org/licenses/by/" in ruw:
        return "cc-by-4.0"
    return None


def tel() -> None:
    print(f"  {'deel':<16}{'repo':<32}{'shards':>8}{'aandeel':>9}")
    for naam, (repo, aandeel) in DELEN.items():
        try:
            n = len(_shardnamen(repo))
        except requests.RequestException as e:
            n = -1
            print(f"  {naam:<16}{repo:<32}{'FOUT':>8}  {type(e).__name__}")
            continue
        print(f"  {naam:<16}{repo:<32}{n:>8}{aandeel:>8.0%}")


def haal_deel(naam: str, repo: str, budget_tekens: int, min_tekens: int) -> int:
    """Haalt shards op tot het budget vol is. Geeft het aantal tekens terug."""
    tmp = RAW_DIR / "commonpile"
    tmp.mkdir(parents=True, exist_ok=True)
    uit_pad = CORPUS_DIR / f"{naam}.jsonl.gz"
    prog = Progress(naam, total=None)

    stand = _stand()
    eerder = stand.get(naam, {"shards": [], "tekens": 0})
    binnen = set(eerder["shards"])
    tekens = eerder["tekens"]
    if binnen:
        print(f"  {len(binnen)} shards al binnen, {tekens/1e9:.2f}G tekens")

    docs = zonder_licentie = te_kort = 0
    for shard in _shardnamen(repo):
        if tekens >= budget_tekens:
            break
        if shard in binnen:
            continue
        lokaal = tmp / Path(shard).name
        print(f"\n  {shard} ophalen...", flush=True)
        try:
            urllib.request.urlretrieve(BESTAND.format(repo=repo, naam=shard), lokaal)
        except OSError as e:
            print(f"    mislukt: {type(e).__name__}")
            continue

        buffer: list[Document] = []
        try:
            with gzip.open(lokaal, "rt", encoding="utf-8") as f:
                for regel in f:
                    if tekens >= budget_tekens:
                        break
                    try:
                        d = json.loads(regel)
                    except json.JSONDecodeError:
                        continue
                    tekst = (d.get("text") or "").strip()
                    if len(tekst) < min_tekens:
                        te_kort += 1
                        continue
                    licentie = _licentie_uit(d.get("metadata") or {})
                    if licentie is None:
                        zonder_licentie += 1
                        continue
                    buffer.append(Document(
                        id=f"{naam}:{d.get('id') or docs}", source=naam,
                        license=licentie, url=str((d.get("metadata") or {}).get("url", "")),
                        text=tekst, date=str(d.get("created") or "")[:10],
                        collection="engels"))
                    docs += 1
                    tekens += len(tekst)
                    prog.update(1, len(tekst))
                    if len(buffer) >= 500:
                        write_jsonl(uit_pad, buffer, append=uit_pad.exists())
                        buffer.clear()
            if buffer:
                write_jsonl(uit_pad, buffer, append=uit_pad.exists())
        finally:
            # Meteen weg: bij 44 shards van 2 GB is "later opruimen" geen optie.
            lokaal.unlink(missing_ok=True)

        # Ook als het budget middenin deze shard vol raakte: wat er niet in
        # zat komt niet meer, en dat is beter dan de eerste helft nog een keer.
        binnen.add(shard)
        stand = _stand()
        stand[naam] = {"shards": sorted(binnen), "tekens": tekens}
        _bewaar(stand)

    prog.done()
    print(f"  {naam}: {docs:,} documenten, {tekens/1e9:.2f}G tekens "
          f"({zonder_licentie:,} zonder herkenbare licentie, {te_kort:,} te kort)")
    return tekens


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--budget", type=float, default=40.0,
                   help="miljarden tekens in totaal (40G tekens is ruwweg 10B tokens)")
    p.add_argument("--delen", default=",".join(STANDAARD),
                   help=f"kommagescheiden: {' '.join(DELEN)}")
    p.add_argument("--min-tekens", type=int, default=500)
    p.add_argument("--tel", action="store_true", help="alleen de shards tellen")
    a = p.parse_args()

    print("[commonpile] Engelse tekst met een gecontroleerde licentie")
    if a.tel:
        tel()
        raise SystemExit(0)

    gekozen = [n.strip() for n in a.delen.split(",") if n.strip() in DELEN]
    som_aandeel = sum(DELEN[n][1] for n in gekozen) or 1.0
    totaal = 0
    for naam in gekozen:
        repo, aandeel = DELEN[naam]
        budget = int(a.budget * 1e9 * aandeel / som_aandeel)
        print(f"\n=== {naam} ({budget/1e9:.1f}G tekens) ===")
        totaal += haal_deel(naam, repo, budget, a.min_tekens)
    print(f"\n  samen {totaal/1e9:.2f}G tekens, ruwweg {totaal/4.2/1e9:.2f}B tokens")
