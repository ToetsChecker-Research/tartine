"""Controleert de deelbestanden van een afgebroken corpusrun en maakt ze hervatbaar.

Een werker schrijft zijn documenten per 2.000 weg en pas dáárna zijn teller. Valt
hij tussen die twee om, dan staat er meer op schijf dan de teller zegt, of ligt er
een half gzip-lid. Beide zijn onzichtbaar bij het lezen (`read_jsonl` stopt netjes
bij een afgekapt lid) en beide maken hervatten fout: de werker zou verder lezen
vanaf een punt dat niet overeenkomt met wat er staat.

Deze pas telt wat er werkelijk in het deelbestand staat, kapt de rest eraf, en
zet in het statusbestand hoeveel documenten per bronbestand al gelezen zijn. Dat
laatste is wat de werker nodig heeft om verder te kunnen: `uit` telt wat eruit
kwam, en dat zegt niets over hoe ver de invoer is.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import CORPUS_DIR, read_jsonl, write_jsonl  # noqa: E402
from src.data.werker_shard import DEEL_DIR  # noqa: E402


def _gelezen_uit_stats(stats: dict, bestanden: list[str]) -> dict[str, int]:
    """Leidt af hoeveel documenten per bronbestand al gelezen zijn.

    Voor runs van vóór deze controlepas staat dat nergens apart. Het valt af te
    leiden uit `ingelezen` per bron, want elk bronbestand bevat precies één
    bronnaam en die is gelijk aan de bestandsnaam. Gecontroleerd 25-08-2026 over
    de eerste 3.000 documenten van alle 35 bestanden. Werkers die ná deze pas
    schrijven zetten het getal zelf neer en hoeven de aanname niet meer.
    """
    return {b: stats[b]["ingelezen"] for b in bestanden
            if b in stats and stats[b].get("ingelezen")}


def controleer(deel: int, kap: bool = True) -> dict:
    stat_pad = DEEL_DIR / f"deel-{deel:03d}.json"
    uit_pad = DEEL_DIR / f"deel-{deel:03d}.jsonl.gz"
    stand = json.loads(stat_pad.read_text(encoding="utf-8"))
    beweerd = stand["uit"]

    echt = sum(1 for _ in read_jsonl(uit_pad))
    verschil = echt - beweerd

    if verschil > 0 and kap:
        # Meer op schijf dan geteld: het blok is nog weggeschreven maar de teller
        # niet meer bijgewerkt. Die staart hoort bij invoer die volgens `gelezen`
        # nog moet komen, dus hij zou anders dubbel in het corpus belanden.
        tijdelijk = uit_pad.with_suffix(".gz.nieuw")
        buffer = []
        n = 0
        if tijdelijk.exists():
            tijdelijk.unlink()
        for rec in read_jsonl(uit_pad):
            if n >= beweerd:
                break
            buffer.append(rec)
            n += 1
            if len(buffer) >= 2000:
                write_jsonl(tijdelijk, buffer, append=True)
                buffer.clear()
        if buffer:
            write_jsonl(tijdelijk, buffer, append=True)
        shutil.move(str(tijdelijk), str(uit_pad))
        echt = beweerd

    bestanden = [p.name.replace(".jsonl.gz", "")
                 for p in sorted(CORPUS_DIR.glob("*.jsonl.gz"))]
    stand["gelezen"] = stand.get("gelezen") or _gelezen_uit_stats(stand["stats"], bestanden)
    stand["gecontroleerd"] = True
    stat_pad.write_text(json.dumps(stand, ensure_ascii=False), encoding="utf-8")
    return {"deel": deel, "beweerd": beweerd, "gevonden": echt, "verschil": verschil,
            "gelezen": sum(stand["gelezen"].values())}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deel", type=int, required=True)
    p.add_argument("--niet-kappen", action="store_true")
    a = p.parse_args()
    print(json.dumps(controleer(a.deel, kap=not a.niet_kappen), ensure_ascii=False))
