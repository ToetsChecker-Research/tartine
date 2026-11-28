"""Eén doorloop over de Wikipedia-artikelen in het corpus, voor ronde 2.

Drie generatoren hebben hetzelfde nodig en de shards zijn te groot om drie keer
te lezen:

  - `bouw_wikifeiten --kies lang` wil weten welke artikelen het langst zijn,
    als maat voor hoe bekend een onderwerp is (zie daar waarom);
  - `bouw_ronde2.samenvatten` wil een inleiding met de rest van het artikel
    ernaast;
  - `bouw_ronde2.onbestaand` wil alle titels, om na te gaan dat een verzonnen
    naam echt niet bestaat.

Per artikel gaat de titel, de lengte, de inleiding en de soort mee. De romp
gaat alleen mee voor een steekproef, want alle rompen samen zijn tientallen
gigabytes en de samenvattaak heeft er een paar tienduizend nodig.

    python -m src.data.wiki_scan
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.bouw_wikifeiten import (SCHOON, _categorie, _is_persoon,  # noqa: E402
                                      _noemt_onderwerp, lead)
from src.data.common import read_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
UIT = ROOT / "data" / "state" / "wiki_scan.jsonl.gz"
TITELS = ROOT / "data" / "state" / "wiki_titels.txt.gz"


def scan(romp_kans: float = 0.08, seed: int = 20261008) -> None:
    rng = random.Random(seed)
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    titels: set[str] = set()
    n = gehouden = met_romp = 0
    t0 = time.time()
    UIT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(UIT, "wt", encoding="utf-8") as uit:
        for i, shard in enumerate(shards):
            for doc in read_jsonl(shard):
                if doc.get("source") != "wikipedia":
                    continue
                n += 1
                tekst = doc.get("text") or ""
                titel = tekst.split("\n", 1)[0].strip()
                if 2 <= len(titel) <= 80:
                    titels.add(titel)
                if not (2 <= len(titel) <= 60) or "(" in titel:
                    continue
                inl = lead(tekst, 600)
                if not inl or len(inl) < 90 or not _noemt_onderwerp(titel, inl):
                    continue
                rec = {"titel": titel, "n": len(tekst), "lead": inl,
                       "persoon": _is_persoon(inl), "cat": _categorie(titel, inl),
                       "id": doc.get("id", "")}
                if len(tekst) > 2500 and rng.random() < romp_kans:
                    # Alles na de inleiding. De titel is alinea 0, de inleiding 1.
                    alineas = [a.strip() for a in tekst.split("\n\n") if a.strip()]
                    rec["romp"] = "\n\n".join(alineas[2:])[:12000]
                    met_romp += 1
                uit.write(json.dumps(rec, ensure_ascii=False) + "\n")
                gehouden += 1
            print(f"  shard {i + 1}/{len(shards)}: {n:,} artikelen, {gehouden:,} gehouden, "
                  f"{met_romp:,} met romp, {time.time() - t0:.0f} s", flush=True)
    with gzip.open(TITELS, "wt", encoding="utf-8") as f:
        for t in sorted(titels):
            f.write(t + "\n")
    print(f"\n[wiki_scan] {n:,} artikelen, {gehouden:,} met bruikbare inleiding, "
          f"{met_romp:,} met romp, {len(titels):,} titels")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--romp-kans", type=float, default=0.08)
    a = p.parse_args()
    scan(a.romp_kans)
