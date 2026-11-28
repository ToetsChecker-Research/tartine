"""Steekproef over alle categorieën: elke pretrainingbron en elke finetuningtaak.

Waarom naast `src/data/keuring.py`: de keuring laat mensen één item per scherm
beoordelen en loopt door zolang er gekeurd wordt. Dit maakt in één keer een
leesbaar overzicht van *elke* categorie, met per pretrainingbron ook wat de
schoonmaak afkeurt en waarom. Zo zie je in een uur waar het misgaat, en daarna
weet de keuring waar hij op moet letten.

Willekeurig en toch snel: de bronbestanden zijn in delen van 200 tot 2.000
documenten weggeschreven, en elk deel is een eigen gzip-lid. Een willekeurige
byte-positie opzoeken, naar het volgende gzip-kopje zoeken en vanaf daar lezen
geeft dus willekeurige documenten zonder het hele bestand uit te pakken. Een
bestand met één lid valt terug op het begin.

    python scripts/steekproef.py                        # alles, naar logs/
    python scripts/steekproef.py --per-bron 60 --tonen 3
    python scripts/steekproef.py --alleen pretraining
"""
from __future__ import annotations

import argparse
import collections
import gzip
import io
import json
import random
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import CORPUS_DIR  # noqa: E402
from src.data.keuring import INSTRUCTIE, corpus_bronnen, taal_van_voorbeeld  # noqa: E402
from src.data.mix import met_engels  # noqa: E402
from src.data.pii import behoud_uit, scrubber_voor  # noqa: E402
from src.data.werker_shard import herlabel, schoon_tekst  # noqa: E402

GZIP_KOP = b"\x1f\x8b\x08"


def willekeurige_documenten(pad: Path, n: int, rng: random.Random) -> list[dict]:
    """n documenten van willekeurige plekken in een gzip met losse leden."""
    grootte = pad.stat().st_size
    uit: list[dict] = []
    pogingen = 0
    with open(pad, "rb") as f:
        while len(uit) < n and pogingen < n * 6:
            pogingen += 1
            f.seek(rng.randrange(max(grootte - 4096, 1)))
            blok = f.read(1 << 20)
            i = blok.find(GZIP_KOP, 1)
            if i < 0:
                continue
            f.seek(f.tell() - len(blok) + i)
            try:
                d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                ruw = d.decompress(f.read(8 << 20))
            except zlib.error:
                continue            # geen echt kopje, maar toevallige bytes
            regels = ruw.split(b"\n")[:-1]   # laatste regel kan half zijn
            if not regels:
                continue
            try:
                uit.append(json.loads(rng.choice(regels)))
            except ValueError:
                continue
    if not uit:  # één gzip-lid: dan maar het begin
        with gzip.open(pad, "rt", encoding="utf-8") as g:
            for regel, _ in zip(g, range(n)):
                uit.append(json.loads(regel))
    return uit


def kort(t: str, kop: int = 700, staart: int = 350) -> str:
    if len(t) <= kop + staart + 40:
        return t
    return f"{t[:kop]}\n      [... {len(t) - kop - staart:,} tekens ...]\n{t[-staart:]}"


def pretraining(per_bron: int, tonen: int, rng: random.Random, uit) -> None:
    gewicht = met_engels()
    samenvatting = []
    for pad, taal in corpus_bronnen():
        t0 = time.time()
        docs = willekeurige_documenten(pad, per_bron, rng)
        filters, scrubbers = {}, {}
        redenen = collections.Counter()
        bronnen = collections.Counter()
        gehouden = []
        for doc in docs:
            doc = herlabel(doc)
            bron = (doc.get("source") or "?").split(":")[0]
            bronnen[bron] += 1
            if gewicht.get(bron, 0) <= 0:
                redenen[f"geen gewicht ({bron})"] += 1
                continue
            tekst, reden = schoon_tekst(bron, doc.get("text") or "", filters)
            if reden:
                redenen[reden] += 1
                continue
            if bron not in scrubbers:
                scrubbers[bron] = scrubber_voor(bron)
            tekst = scrubbers[bron].scrub(tekst, behoud_uit(doc))
            gehouden.append((doc, tekst))
        naam = pad.name.replace(".jsonl.gz", "")
        samenvatting.append((naam, taal, len(docs), len(gehouden), redenen))
        print(f"\n{'#' * 100}\n# pretraining/{taal}/{naam}: {len(docs)} getrokken, "
              f"{len(gehouden)} gehouden ({time.time() - t0:.0f}s)", file=uit)
        if redenen:
            print("# afgekeurd: " + ", ".join(f"{r} {c}" for r, c in redenen.most_common()),
                  file=uit)
        if len(bronnen) > 1:
            print("# bronnen in dit bestand: " + ", ".join(
                f"{b} {c}" for b, c in bronnen.most_common()), file=uit)
        for doc, tekst in gehouden[:tonen]:
            print(f"\n--- {doc.get('id')}  ({len(tekst):,} tekens)  {doc.get('url', '')}",
                  file=uit)
            print(kort(tekst), file=uit)
        print(f"  {naam:<22} {len(gehouden):>3}/{len(docs):<3} gehouden", flush=True)
    print(f"\n{'=' * 100}\nPRETRAINING: afkeur per bron in de steekproef", file=uit)
    for naam, taal, n, h, r in samenvatting:
        print(f"  {taal} {naam:<22} {n - h:>3} van {n:<3} "
              f"{100 * (n - h) / max(n, 1):>5.1f}%  " +
              ", ".join(f"{x} {c}" for x, c in r.most_common(3)), file=uit)


def finetuning(per_taak: int, rng: random.Random, uit) -> None:
    """Reservoir per (taal, taak, bron) in één keer door alles.jsonl.gz."""
    bak: dict[tuple, list] = collections.defaultdict(list)
    gezien: collections.Counter = collections.Counter()
    with gzip.open(INSTRUCTIE, "rt", encoding="utf-8") as f:
        for regel in f:
            v = json.loads(regel)
            sleutel = (taal_van_voorbeeld(v), v.get("taak") or "?",
                       (v.get("bron") or "?").split(":")[0])
            gezien[sleutel] += 1
            if len(bak[sleutel]) < per_taak:
                bak[sleutel].append(v)
            else:
                j = rng.randrange(gezien[sleutel])
                if j < per_taak:
                    bak[sleutel][j] = v
    for sleutel in sorted(bak):
        taal, taak, bron = sleutel
        print(f"\n{'#' * 100}\n# finetuning/{taal}/{taak}  bron {bron}  "
              f"({gezien[sleutel]:,} in de set)", file=uit)
        for v in bak[sleutel]:
            print(f"\n--- PROMPT\n{kort(v.get('prompt', ''), 900, 300)}", file=uit)
            print(f"--- ANTWOORD\n{kort(v.get('antwoord', ''), 600, 200)}", file=uit)
    print(f"  finetuning: {len(bak)} categorieën", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--per-bron", type=int, default=40,
                   help="documenten per pretrainingbron door de schoonmaak")
    p.add_argument("--tonen", type=int, default=3, help="gehouden documenten per bron tonen")
    p.add_argument("--per-taak", type=int, default=3,
                   help="voorbeelden per (taal, taak, bron) in de finetuning")
    p.add_argument("--alleen", choices=["pretraining", "finetuning"], default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--uit", default=None)
    a = p.parse_args()
    rng = random.Random(a.seed)
    pad = Path(a.uit or ROOT / "logs" / f"steekproef-{time.strftime('%Y%m%d-%H%M')}.txt")
    pad.parent.mkdir(parents=True, exist_ok=True)
    with open(pad, "w", encoding="utf-8") as uit:
        if a.alleen != "finetuning":
            pretraining(a.per_bron, a.tonen, rng, uit)
        if a.alleen != "pretraining":
            finetuning(a.per_taak, rng, uit)
    print(f"\n-> {pad}")


if __name__ == "__main__":
    main()
