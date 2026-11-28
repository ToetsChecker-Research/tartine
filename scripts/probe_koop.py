"""Waarom is kamerstukken zoveel trager dan handelingen?

Twee mogelijke oorzaken en ze vragen om een andere oplossing:
  - de server knijpt deze collectie harder af  -> niets aan te doen
  - de documenten zijn groter of trager        -> tokens per seconde kan alsnog
                                                  prima zijn, ondanks docs/s

Meet allebei apart: de SRU-lijstpagina en het ophalen van losse documenten.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.fetch_koop import COLLECTIES, SRU, _records, _sessie  # noqa: E402


def meet(collectie: str, n_docs: int = 6) -> None:
    spec = COLLECTIES[collectie]
    sess = _sessie()

    t = time.time()
    url = (f"{SRU}?operation=searchRetrieve&version=2.0&startRecord=1"
           f"&maximumRecords=50&query={quote(spec['query'])}{spec.get('extra','')}")
    r = sess.get(url, timeout=120)
    lijst_duur = time.time() - t
    print(f"\n[{collectie}]")
    print(f"  lijstpagina : HTTP {r.status_code} in {lijst_duur:.2f}s "
          f"({len(r.content)/1024:,.0f} KB)")
    if r.status_code != 200:
        print(f"    {r.text[:200]}")
        return

    pagina, ruw = _records(sess, spec["query"], spec.get("extra", ""), 1, 50)
    print(f"  records     : {ruw} ruw, {len(pagina)} na het subrubriek-filter")
    if not pagina:
        return

    tot_bytes = 0
    tot_tijd = 0.0
    codes = []
    for item in pagina[:n_docs]:
        t = time.time()
        d = sess.get(item[3], timeout=120)
        tot_tijd += time.time() - t
        tot_bytes += len(d.content)
        codes.append(d.status_code)
    k = len(codes)
    print(f"  {k} documenten: {tot_bytes/1024:,.0f} KB in {tot_tijd:.2f}s")
    print(f"    = {k/tot_tijd:.2f} docs/s | {tot_bytes/tot_tijd/1024:,.0f} KB/s "
          f"| gemiddeld {tot_bytes/k/1024:,.0f} KB per document")
    print(f"    statuscodes: {sorted(set(codes))}")


if __name__ == "__main__":
    for c in sys.argv[1:] or ["kamerstukken", "handelingen"]:
        meet(c)
