"""Maakt een vragenset om de zoeker mee te meten: vraag, antwoord, brondocument.

Waarom dit apart staat van de instructiedata. De zoeker heeft geen model nodig
en de instructiedata heeft geen zoeker nodig, maar ze delen één ding: een vraag
waarvan bekend is in welk document het antwoord staat. Die combinatie is precies
wat er ontbreekt om `recall@k` uit te rekenen, en zonder dat getal staan twee
keuzes in `src/rag/zoek.py` op een vermoeden: de dekkingsfactor (`DEKKING`, nu
0,25 en gekozen zonder meting) en de vraag of stemmen helpt.

De vragen komen uit dezelfde generator als de extractieve trainingsdata
(`bouw_instructie._feiten`), en dat is met opzet: die maakt een vraag waarvan
het antwoord *letterlijk* in de alinea staat, dus het gouden document staat
vast. Wat hier anders is dan bij de training is dat de context er níet bij gaat.
De zoeker moet hem zelf vinden; dat is de hele meting.

De set is gestratificeerd over de bronnen. Zonder dat komt hij voor twee derde
uit rechtspraak, want dat is het grootste blok in tekens, en dan meet je de
zoeker op juridisch proza.

    python scripts/bouw_ragvragen.py --doel 200
    python scripts/bouw_ragvragen.py --meten          # recall@k op de set
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import read_jsonl  # noqa: E402
from src.data.bouw_instructie import _alineas, _feiten  # noqa: E402

SCHOON = ROOT / "data" / "schoon"
UIT = ROOT / "data" / "rag" / "vragenset.jsonl"


def bouw(doel: int = 200, seed: int = 20260819, uit_pad: Path | None = None,
         min_alinea: int = 200) -> Path:
    """Vragen die op zichzelf te begrijpen zijn, met hun brondocument.

    De eerste versie putte uit `bouw_instructie._feiten`, en die is hier
    onbruikbaar gebleken. Die vragen zijn contextgebonden: "Volgens de tekst:
    welke datum wordt vermeld?" bevat geen enkel inhoudswoord, dus een
    zoekmachine heeft niets om op te matchen. Gemeten op 206 van die vragen:
    recall@20 was 0,0% over alle acht de bronnen, terwijl dezelfde index op een
    letterlijke zin uit het document het goede document wél als eerste geeft.
    De index werkte dus prima en de vragenset deugde niet.

    Wat hier overblijft zijn de twee soorten die wél een onderwerp noemen:

      wikipedia    "Wie was X?" uit `bouw_wikifeiten`, met de titel als onderwerp.
      kamervragen  echte vragen van Kamerleden, plus rijksoverheid en examens,
      en meer      via `bouw_vragen.paren_uit`.

    Rechtspraak en Handelingen leveren nog niets op: daar is geen natuurlijke
    vraagvorm die een lezer zonder de tekst erbij zou stellen. Dat is geen
    tekortkoming van de zoeker maar van wat we van die bronnen kunnen máken.
    """
    from src.data.bouw_wikifeiten import _is_persoon, _vraag, lead
    from src.data.bouw_vragen import _PAREN_UIT, bruikbaar

    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}.")
    rng = random.Random(seed)

    # Wikipedia is de helft, de vraagbronnen samen de andere helft. Dat is geen
    # afspiegeling van het corpus maar van waar de zoeker voor gebruikt wordt:
    # iemand stelt een vraag over een onderwerp, niet over een vonnis dat hij
    # nog niet kent.
    doel_wiki = doel // 2
    doel_vraag = doel - doel_wiki

    uit: list[dict] = []
    gehaald: Counter = Counter()
    gezien = 0
    for shard in shards:
        for doc in read_jsonl(shard):
            gezien += 1
            bron = doc.get("source", "?")
            tekst = doc.get("text") or ""

            if bron == "wikipedia" and gehaald["wikipedia"] < doel_wiki:
                titel = tekst.split("\n", 1)[0].strip()
                alinea = lead(tekst, 600)
                if not (2 <= len(titel) <= 60) or "(" in titel or not alinea:
                    continue
                if len(alinea) < 90:
                    continue
                vraag = _vraag(titel, _is_persoon(alinea), rng)
                antwoord = alinea
            elif bron in _PAREN_UIT and gehaald[bron] < doel_vraag // 3 + 3:
                paren = [(v, a) for v, a in _PAREN_UIT[bron](doc)
                         if bruikbaar(v, a)]
                if not paren:
                    continue
                vraag, antwoord = rng.choice(paren)
            else:
                continue

            uit.append({
                "vraag": vraag,
                "antwoord": antwoord[:600],
                "bron": bron,
                "doc_id": doc.get("id", ""),
                "url": doc.get("url", ""),
            })
            gehaald[bron] += 1
        if len(uit) >= doel:
            break

    rng.shuffle(uit)
    uit_pad = uit_pad or UIT
    uit_pad.parent.mkdir(parents=True, exist_ok=True)
    with uit_pad.open("w", encoding="utf-8") as f:
        for v in uit:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")

    print(f"\n[ragvragen] {len(uit):,} vragen uit {gezien:,} gelezen documenten")
    for bron, n in gehaald.most_common():
        print(f"  {bron:<16}{n:>6,}")
    print(f"  -> {uit_pad}")
    return uit_pad


def meet(pad: Path | None = None, ks: tuple[int, ...] = (1, 3, 5, 10, 20),
         dekking: float | None = None) -> dict:
    """recall@k: staat het gouden document tussen de k best scorende passages?

    Twee getallen, en het verschil ertussen is het interessante. `recall@k` op
    het *document* zegt of de zoeker de goede bron aandraagt. `antwoord@k` zegt
    of het antwoord letterlijk in de opgehaalde tekst staat, en dat is wat het
    model nodig heeft: een goed document waarvan de verkeerde alinea is
    opgehaald is voor de generatie net zo waardeloos als een verkeerd document.
    """
    from src.rag.zoek import Zoeker

    pad = pad or UIT
    if not pad.exists():
        raise SystemExit(f"Geen {pad}. Draai eerst scripts/bouw_ragvragen.py")
    vragen = [json.loads(r) for r in pad.read_text(encoding="utf-8").splitlines() if r]

    from src.rag.zoek import DEKKING
    zoeker = Zoeker(dekking=DEKKING if dekking is None else dekking)
    maxk = max(ks)
    raak_doc = Counter()
    raak_antwoord = Counter()
    per_bron_n: Counter = Counter()
    per_bron_raak: Counter = Counter()
    gemist: list[dict] = []

    for v in vragen:
        treffers = zoeker.zoek(v["vraag"], k=maxk)
        ids = [t.doc_id for t in treffers]
        teksten = [t.tekst for t in treffers]
        per_bron_n[v["bron"]] += 1
        for k in ks:
            if v["doc_id"] in ids[:k]:
                raak_doc[k] += 1
                if k == max(ks):
                    per_bron_raak[v["bron"]] += 1
            if any(v["antwoord"] in t for t in teksten[:k]):
                raak_antwoord[k] += 1
        if v["doc_id"] not in ids:
            gemist.append(v)

    n = len(vragen)
    print(f"\n{'='*70}\nZOEKER op {n} vragen"
          f"   dekking {zoeker.dekking if hasattr(zoeker, 'dekking') else '?'}"
          f"\n{'='*70}")
    print(f"  {'k':>4}{'recall@k (document)':>22}{'antwoord@k (tekst)':>22}")
    for k in ks:
        print(f"  {k:>4}{100*raak_doc[k]/n:>21.1f}%{100*raak_antwoord[k]/n:>21.1f}%")
    print(f"\n  per bron (recall@{max(ks)}):")
    for bron, m in per_bron_n.most_common():
        print(f"    {bron:<16}{100*per_bron_raak[bron]/m:>6.1f}%   n = {m}")
    if gemist:
        print(f"\n  {len(gemist)} vragen waarbij het document niet in de top "
              f"{maxk} stond. Drie ervan:")
        for v in gemist[:3]:
            print(f"    [{v['bron']}] {v['vraag'][:70]}  -> {v['antwoord'][:40]}")
    return {"n": n,
            "recall": {k: round(raak_doc[k] / n, 4) for k in ks},
            "antwoord": {k: round(raak_antwoord[k] / n, 4) for k in ks}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--doel", type=int, default=200)
    p.add_argument("--seed", type=int, default=20260819)
    p.add_argument("--meten", action="store_true",
                   help="niet bouwen maar meten op de bestaande set")
    p.add_argument("--dekking", type=float, default=None,
                   help="andere dekkingsfactor dan zoek.DEKKING; 0.0 is zuivere BM25")
    a = p.parse_args()
    if a.meten:
        meet(dekking=a.dekking)
    else:
        bouw(a.doel, a.seed)
