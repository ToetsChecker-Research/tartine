"""Controleert het al gebouwde corpus opnieuw tegen de contaminatie-index.

Waarom dit bestaat: de decontaminatie draait normaal tijdens `bouw_corpus`, dus
zodra de index verandert klopt wat er op schijf staat niet meer. Het corpus
opnieuw bouwen kost uren en alle andere filterstappen zijn ongewijzigd. Deze
stap doet alleen het benchmarkfilter, over `data/schoon/*.jsonl.gz`, met de
index van nu.

Twee standen:

  meten    (standaard)  telt hoeveel documenten besmet zijn, per bron. Raakt
                        niets aan.
  schrappen (--schrap)  schrijft elke shard opnieuw zonder de besmette
                        documenten.

Let op wat er ná het schrappen nog moet: `data/bin/` is uit deze shards
getokeniseerd, dus die is pas schoon na een nieuwe `tokenize_corpus.py`. Een
training die op de oude bin draait blijft besmet, hoe schoon de shards ook zijn.

De verdeling is één subproces per shard, net als in werker_shard.py, en om
dezelfde reden: multiprocessing.Pool valt op Windows om zodra het hoofdproces
losgekoppeld draait.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.common import Progress, STATE_DIR, read_jsonl, write_jsonl  # noqa: E402
from src.data.decontaminate import (INDEX_PATH, MANIFEST_PATH,  # noqa: E402
                                    ngram_hashes, normaliseer)

ROOT = Path(__file__).resolve().parents[2]
SCHOON_DIR = ROOT / "data" / "schoon"
INSTRUCTIE = ROOT / "data" / "instructie" / "instructie.jsonl.gz"
UIT_DIR = STATE_DIR / "hercontrole"
RAPPORT = STATE_DIR / "hercontrole.json"
RAPPORT_INSTRUCTIE = STATE_DIR / "hercontrole_instructie.json"


def _besmet(index: np.ndarray, tekst: str) -> int:
    """Aantal 13-grammen dat deze tekst deelt met de index."""
    h = ngram_hashes(normaliseer(tekst))
    if h.size == 0:
        return 0
    pos = np.searchsorted(index, h)
    pos[pos >= index.size] = 0
    return int((np.asarray(index[pos]) == h).sum())


def scan_shard(pad: Path, schrap: bool) -> dict:
    # mmap: 21 werkers delen dezelfde pagina's van de index in plaats van er elk
    # 130 MB van te kopiëren.
    index = np.load(INDEX_PATH, mmap_mode="r")
    gecontroleerd = Counter()
    besmet = Counter()
    treffers = Counter()
    tekens = Counter()          # alleen van wat blijft staan, voor de datasheet
    voorbeelden: list[dict] = []

    tijdelijk = pad.with_suffix(".nieuw.gz")
    if schrap:
        # Meteen aanmaken, ook als er niets in komt: een lege gzip is leesbaar,
        # een leeg bestand met .gz-naam niet.
        write_jsonl(tijdelijk, [], append=False)

    buffer: list[dict] = []
    n_uit = 0
    for doc in read_jsonl(pad):
        bron = doc.get("source", "onbekend")
        gecontroleerd[bron] += 1
        tekst = doc.get("text", "")
        n = _besmet(index, tekst)
        if n:
            besmet[bron] += 1
            treffers[bron] += n
            # Alleen id en url, nooit de tekst: een rapport met benchmarkfragmenten
            # erin is zelf een lek, en dit bestand gaat de repo in.
            if len(voorbeelden) < 20:
                voorbeelden.append({"bron": bron, "id": doc.get("id", ""),
                                    "url": doc.get("url", ""), "ngrammen": n})
            continue
        tekens[bron] += len(tekst)
        if schrap:
            buffer.append(doc)
            n_uit += 1
            if len(buffer) >= 2000:
                write_jsonl(tijdelijk, buffer, append=True)
                buffer.clear()

    if schrap:
        if buffer:
            write_jsonl(tijdelijk, buffer, append=True)
        pad.unlink()
        tijdelijk.rename(pad)

    return {"shard": pad.name, "geschrapt": schrap,
            "gecontroleerd": dict(gecontroleerd), "besmet": dict(besmet),
            "treffers": dict(treffers), "tekens": dict(tekens),
            "voorbeelden": voorbeelden}


def scan_instructie(pad: Path, schrap: bool) -> dict:
    """Zelfde controle over de instructiedata, want die is uit dezelfde alinea's
    afgeleid en gaat rechtstreeks de finetuning in.

    Prompt en antwoord worden samen gecontroleerd: een vraag die op zichzelf
    onschuldig is kan met het antwoord erachter alsnog een testitem zijn.
    Eén bestand, één proces: 36.000 voorbeelden is een minuut werk.
    """
    index = np.load(INDEX_PATH, mmap_mode="r")
    tot, bad = Counter(), Counter()
    houden: list[dict] = []

    for d in read_jsonl(pad):
        taak = d.get("taak", "onbekend")
        tot[taak] += 1
        tekst = " ".join(str(v) for v in d.values() if isinstance(v, str))
        if _besmet(index, tekst):
            bad[taak] += 1
            continue
        if schrap:
            houden.append(d)

    if schrap:
        tijdelijk = pad.with_suffix(".nieuw.gz")
        write_jsonl(tijdelijk, houden, append=False)
        pad.unlink()
        tijdelijk.rename(pad)

    return {"bestand": pad.name, "geschrapt": schrap,
            "totaal": sum(tot.values()), "besmet": sum(bad.values()),
            "per_taak": {t: {"voorbeelden": tot[t], "besmet": bad[t]}
                         for t in sorted(tot, key=lambda x: -bad[x])}}


def _samenvoegen(delen: list[dict], schrap: bool) -> dict:
    gecontroleerd, besmet, treffers, tekens = Counter(), Counter(), Counter(), Counter()
    voorbeelden: list[dict] = []
    for d in delen:
        gecontroleerd.update(d["gecontroleerd"])
        besmet.update(d["besmet"])
        treffers.update(d["treffers"])
        tekens.update(d.get("tekens", {}))
        voorbeelden += d["voorbeelden"]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {
        "geschrapt": schrap,
        "index_ngrammen": manifest.get("ngrammen"),
        "index_bronnen": [b["naam"] for b in manifest.get("bronnen", [])],
        "totaal_gecontroleerd": sum(gecontroleerd.values()),
        "totaal_besmet": sum(besmet.values()),
        "per_bron": {b: {"gecontroleerd": gecontroleerd[b], "besmet": besmet[b],
                         "ngram_treffers": treffers[b],
                         "over": gecontroleerd[b] - besmet[b], "tekens": tekens[b]}
                     for b in sorted(gecontroleerd, key=lambda x: -besmet[x])},
        "voorbeelden": voorbeelden[:20],
    }


def werk_rapport_bij(rapport: dict) -> None:
    """Zet de uitkomst van de hercontrole in corpus_rapport.json en DATASHEET.md.

    Zonder deze stap blijft de datasheet 1.029.215 documenten melden terwijl er
    minder op schijf staan, en de datasheet is nou juist het bewijsstuk. De
    tekens komen uit de hercontrole zelf en niet uit een schatting: bij het
    tellen is elk document dat blijft staan opgemeten.

    Alleen de getallen die door het schrappen veranderen worden aangeraakt. De
    kwaliteits- en PII-tellingen blijven staan, want die filters draaiden niet
    opnieuw.
    """
    from src.data.build_corpus import _schrijf_datasheet

    pad = STATE_DIR / "corpus_rapport.json"
    s = json.loads(pad.read_text(encoding="utf-8"))
    s["bronnen"] = dict(s["bronnen"])

    for bron, d in rapport["per_bron"].items():
        c = s["bronnen"].setdefault(bron, {})
        c["definitief"] = d["over"]
        c["tekens"] = d["tekens"]
        c["weg_benchmark"] = c.get("weg_benchmark", 0) + d["besmet"]

    s["documenten"] = sum(c.get("definitief", 0) for c in s["bronnen"].values())
    s["tekens"] = sum(c.get("tekens", 0) for c in s["bronnen"].values())
    # 3,6 tekens per token, de verhouding die build_corpus ook gebruikt.
    s["geschatte_tokens"] = int(s["tekens"] / 3.6)
    decon = dict(s.get("decontaminatie", {}))
    # De index van de bouw bewaren voordat we hem overschrijven. Anders staat er
    # straks "11.926 verwijderd met een index van 19,4 miljoen 13-grammen",
    # terwijl die ronde met een index van 16,3 miljoen draaide.
    decon.setdefault("eerste_ronde_index_ngrammen", decon.get("index_ngrammen"))
    decon.setdefault("eerste_ronde_benchmarks", decon.get("benchmarks", []))
    decon["index_ngrammen"] = rapport["index_ngrammen"]
    decon["benchmarks"] = rapport["index_bronnen"]
    if rapport["totaal_besmet"]:
        decon["tweede_ronde"] = {
            "reden": "index herbouwd met de echte EuroEval-sets",
            "gecontroleerd": rapport["totaal_gecontroleerd"],
            "verwijderd": rapport["totaal_besmet"],
        }
    else:
        # Een pas zonder vondsten is een verificatie en geen ronde. Zonder dit
        # onderscheid wist de controle achteraf precies het getal uit dat laat
        # zien dat er iets te schrappen viel.
        decon["geverifieerd"] = {"gecontroleerd": rapport["totaal_gecontroleerd"],
                                 "uitkomst": "geen overlap meer gevonden"}
    s["decontaminatie"] = decon

    pad.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    _schrijf_datasheet(s)
    print(f"\ncorpus_rapport.json en DATASHEET.md bijgewerkt: "
          f"{s['documenten']:,} documenten, {s['tekens']:,} tekens")


def _toon(rapport: dict) -> None:
    tot, bes = rapport["totaal_gecontroleerd"], rapport["totaal_besmet"]
    pct = 100 * bes / tot if tot else 0.0
    kop = "GESCHRAPT" if rapport["geschrapt"] else "gevonden"
    print(f"\n{bes:,} van {tot:,} documenten besmet ({pct:.4f}%), {kop}")
    print(f"index: {rapport['index_ngrammen']:,} 13-grammen uit "
          f"{len(rapport['index_bronnen'])} bronnen\n")
    print(f"{'bron':24s} {'documenten':>12s} {'besmet':>9s} {'%':>8s}")
    for bron, d in rapport["per_bron"].items():
        if not d["besmet"]:
            continue
        p = 100 * d["besmet"] / d["gecontroleerd"] if d["gecontroleerd"] else 0
        print(f"{bron:24s} {d['gecontroleerd']:>12,} {d['besmet']:>9,} {p:>7.3f}%")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--shard", help="werkerstand: controleer één shard")
    p.add_argument("--schrap", action="store_true",
                   help="schrijf de shards opnieuw zonder de besmette documenten")
    p.add_argument("--processen", type=int, default=max(1, (os.cpu_count() or 4) // 3),
                   help="hoeveel shards tegelijk (laag houden als er een training draait)")
    p.add_argument("--instructie", action="store_true",
                   help="controleer data/instructie/instructie.jsonl.gz in plaats van het corpus")
    p.add_argument("--rapport-bijwerken", action="store_true",
                   help="zet de uitkomst in corpus_rapport.json en DATASHEET.md")
    a = p.parse_args()

    if not INDEX_PATH.exists():
        raise SystemExit(f"Geen index op {INDEX_PATH}. "
                         f"Draai eerst: python -m src.data.decontaminate --bouw")

    # ---- instructiedata ----------------------------------------------------
    if a.instructie:
        if not INSTRUCTIE.exists():
            raise SystemExit(f"Geen instructiedata op {INSTRUCTIE}")
        uit = scan_instructie(INSTRUCTIE, a.schrap)
        RAPPORT_INSTRUCTIE.write_text(json.dumps(uit, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
        kop = "GESCHRAPT" if a.schrap else "gevonden"
        print(f"{uit['besmet']:,} van {uit['totaal']:,} voorbeelden besmet, {kop}")
        for taak, d in uit["per_taak"].items():
            print(f"  {taak:24s} {d['voorbeelden']:>7,} {d['besmet']:>7,}")
        if a.schrap:
            print("\nLet op: getokend-*.npz is hiermee verouderd. Opnieuw tokeniseren\n"
                  "voordat je finetunet, anders traint de sft alsnog op de oude set.")
        return

    # ---- werkerstand -------------------------------------------------------
    if a.shard:
        pad = Path(a.shard)
        UIT_DIR.mkdir(parents=True, exist_ok=True)
        uit = scan_shard(pad, a.schrap)
        (UIT_DIR / f"{pad.name}.json").write_text(
            json.dumps(uit, ensure_ascii=False), encoding="utf-8")
        return

    # ---- orkestratie -------------------------------------------------------
    shards = sorted(SCHOON_DIR.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON_DIR}")
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    for oud in UIT_DIR.glob("*.json"):
        oud.unlink()

    print(f"{len(shards)} shards {'schrappen' if a.schrap else 'controleren'} "
          f"tegen {INDEX_PATH.name}, {a.processen} tegelijk")

    # Niet alle shards tegelijk: er kan een training draaien, en die heeft zijn
    # kernen nodig voor de dataloader. Standaard een derde van de machine.
    wachtrij, procs, actief = list(shards), [], []
    prog = Progress("hercontrole", total=len(shards))
    klaar = 0
    while wachtrij or actief:
        while wachtrij and len(actief) < a.processen:
            s = wachtrij.pop(0)
            cmd = [sys.executable, "-m", "src.data.hercontroleer", "--shard", str(s)]
            if a.schrap:
                cmd.append("--schrap")
            pr = subprocess.Popen(cmd, cwd=str(SCHOON_DIR.parents[1]),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            actief.append((s, pr))
            procs.append((s, pr))
        time.sleep(5)
        actief = [(s, pr) for s, pr in actief if pr.poll() is None]
        n = len(list(UIT_DIR.glob("*.json")))
        prog.update(max(0, n - klaar))
        klaar = n
    prog.done()

    for s, pr in procs:
        if pr.returncode not in (0, None):
            fout = (pr.stderr.read() or b"").decode("utf-8", "replace")[-400:]
            raise SystemExit(f"shard {s.name} eindigde met code {pr.returncode}\n{fout}")

    delen = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(UIT_DIR.glob("*.json"))]
    if len(delen) != len(shards):
        raise SystemExit(f"{len(delen)} van {len(shards)} shards leverden een uitkomst")

    rapport = _samenvoegen(delen, a.schrap)
    RAPPORT.write_text(json.dumps(rapport, indent=2, ensure_ascii=False), encoding="utf-8")
    _toon(rapport)
    print(f"\nrapport: {RAPPORT}")
    if a.rapport_bijwerken:
        werk_rapport_bij(rapport)
    if not a.schrap and rapport["totaal_besmet"]:
        print("Niets aangepast. Verwijderen doe je met --schrap, en daarna moet\n"
              "tokenize_corpus.py opnieuw, anders traint er nog steeds op de oude bin.")


if __name__ == "__main__":
    main()
