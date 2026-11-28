"""Zet `collection` en `license` in de schone shards gelijk aan de centrale tabellen.

Waarom dit los van de bouw bestaat: de bouw schrijft de labels op het moment
van schrijven, en een correctie in `BRON_COLLECTIE` of `BRON_LICENTIE` geldt
daarna alleen voor wat opnieuw gebouwd wordt. Het corpus opnieuw bouwen kost
een dag; de labels rechtzetten kost een kwartier.

Wat er verandert, en niets anders:

- `collection` wordt `collectie_van(bron)` als de bron in de tabel staat;
- `license` wordt `BRON_LICENTIE[bron]` als de bron daar staat. Bronnen die er
  niet in staan (de Common Pile, wikiwijs) dragen hun licentie per document en
  worden alleen genormaliseerd via `LICENTIE_SPELLING`.

Regels die niet veranderen worden byte voor byte overgenomen. Een shard zonder
wijziging wordt niet aangeraakt.

    python scripts/herlabel_shards.py --droog     # alleen tellen
    python scripts/herlabel_shards.py             # herschrijven
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import (BRON_COLLECTIE, BRON_LICENTIE,  # noqa: E402
                             _regels, licentiecode)

SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))


def juiste_labels(doc: dict) -> tuple[str | None, str | None]:
    bron = (doc.get("source") or "").split(":", 1)[0]
    collectie = BRON_COLLECTIE.get(bron)
    licentie = BRON_LICENTIE.get(bron)
    if licentie is None:
        licentie = licentiecode(doc.get("license") or "") or None
    return collectie, licentie


def verwerk(pad: Path, droog: bool) -> tuple[str, Counter, int]:
    """(naam, telling van (bron, veld, oud, nieuw), aantal gewijzigde regels)."""
    if not droog:
        # Eerst tellen: lezen kost een seconde, opnieuw inpakken een minuut, en
        # na een afgebroken run is het grootste deel al goed.
        _, _, nodig = verwerk(pad, droog=True)
        if not nodig:
            return pad.name, Counter(), 0
    tel: Counter = Counter()
    gewijzigd = 0
    tijdelijk = pad.with_name(pad.name + ".deel")
    uit = None if droog else gzip.open(tijdelijk, "wt", encoding="utf-8",
                                       newline="\n", compresslevel=6)
    try:
        for regel in _regels(pad):
            regel = regel.rstrip("\n")
            if not regel.strip():
                continue
            try:
                doc = json.loads(regel)
            except json.JSONDecodeError:
                if uit:
                    uit.write(regel + "\n")
                continue
            collectie, licentie = juiste_labels(doc)
            bron = (doc.get("source") or "").split(":", 1)[0]
            anders = False
            if collectie and doc.get("collection") != collectie:
                tel[(bron, "collection", doc.get("collection"), collectie)] += 1
                doc["collection"] = collectie
                anders = True
            if licentie and doc.get("license") != licentie:
                tel[(bron, "license", doc.get("license"), licentie)] += 1
                doc["license"] = licentie
                anders = True
            gewijzigd += anders
            if uit:
                uit.write((json.dumps(doc, ensure_ascii=False) if anders else regel) + "\n")
    finally:
        if uit:
            uit.close()
    if not droog:
        if gewijzigd:
            os.replace(tijdelijk, pad)
        else:
            tijdelijk.unlink()
    return pad.name, tel, gewijzigd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--droog", action="store_true", help="alleen tellen, niets schrijven")
    p.add_argument("--processen", type=int, default=6)
    a = p.parse_args()

    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}")
    for rest in SCHOON.glob("*.deel"):
        rest.unlink()

    totaal: Counter = Counter()
    regels = 0
    begin = time.time()
    with ProcessPoolExecutor(a.processen) as pool:
        taken = [pool.submit(verwerk, s, a.droog) for s in shards]
        for i, t in enumerate(as_completed(taken), 1):
            naam, tel, n = t.result()
            totaal.update(tel)
            regels += n
            print(f"  {i:>3}/{len(shards)} {naam}: {n:,} regels anders "
                  f"({time.time() - begin:.0f}s)", flush=True)

    print(f"\n{'droog: ' if a.droog else ''}{regels:,} documenten "
          f"{'zouden veranderen' if a.droog else 'veranderd'}\n")
    print(f"  {'bron':<20}{'veld':<12}{'oud':<34}{'nieuw':<22}{'aantal':>10}")
    for (bron, veld, oud, nieuw), n in sorted(totaal.items()):
        print(f"  {bron:<20}{veld:<12}{str(oud):<34}{nieuw:<22}{n:>10,}")


if __name__ == "__main__":
    main()
