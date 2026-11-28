"""Het schone corpus in een omgekeerde index, op een laptop.

De opzet in één alinea: elk document wordt in passages geknipt, elke passage
krijgt een nummer, en per woord onthouden we in welke passages het voorkomt en
hoe vaak. Zoeken is dan geen kwestie van door acht gigabyte tekst lezen maar
van een paar lijstjes ophalen en optellen. Dat is BM25, de standaard sinds de
jaren negentig, en voor een corpus van deze omvang op deze hardware is het
niet de op één na beste optie maar de beste.

**Waarom geen embeddings.** Een dichte vectorindex over zeven miljoen passages
vraagt een embedding-model, en elk goed Nederlands embedding-model is getraind
op geschraapte data. Dat is precies het argument waar dit project op staat, dus
dan zou de zoekkant besmet zijn terwijl de modelkant schoon is. Daar komt bij dat BM25 op exacte termen juist sterk is in wat wij vragen:
een naam, een bedrag, een artikelnummer, een ECLI. Zodra er een eigen
Nederlands embedding-model uit dit corpus komt kan er een tweede laag bij; de
zoeker is daarop voorbereid doordat elke passage een eigen nummer heeft en op
dat nummer opvraagbaar is.

**Waarom segmenten.** De index wordt per stuk gebouwd en weggeschreven, met
een grens op het aantal passages per stuk. Zonder die grens loopt het sorteren
van de postinglijsten tegen het RAM aan, en dan valt de bouw om na een half
uur werk. Met de grens is het geheugen begrensd, is elk stuk apart klaar, en
kan de bouw hervat worden waar hij gebleven was. Zoeken kost er iets door: elk
zoekwoord wordt in elk segment opgezocht. Dat is een binaire zoektocht over een
memmap, en dat weegt niet op tegen een bouw die niet afmaakt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import Progress, read_jsonl                 # noqa: E402
from src.rag.blokstore import BlokSchrijver                      # noqa: E402
from src.rag.tekst import passages as knip_passages, woorden     # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
INDEX = ROOT / "data" / "rag"

# Zoveel passages in een segment. 150.000 passages geven ongeveer twintig
# miljoen postings; het sorteren daarvan piekt op een halve gigabyte, en dat
# past zes keer naast elkaar op zestien gigabyte terwijl er ook nog getraind
# wordt.
PASSAGES_PER_SEGMENT = 150_000


def term_hash(term: str) -> int:
    """Een 64-bits sleutel voor een woord.

    De termen worden op deze sleutel gesorteerd zodat opzoeken een binaire
    zoektocht is over een array van acht bytes per term, in plaats van een
    Python-dict van een miljoen strings per segment. Het woord zelf staat er
    nog naast en wordt bij het opzoeken gecontroleerd: een botsing tussen twee
    verschillende woorden is astronomisch onwaarschijnlijk, maar "onwaarschijnlijk
    en stil fout" is in dit project geen aanvaardbare combinatie.
    """
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"),
                                          digest_size=8).digest(), "big")


class SegmentSchrijver:
    """Bouwt één segment op in het geheugen en schrijft het in één keer weg."""

    def __init__(self, map: Path, blokgrootte: int = 64):
        self.map = map
        if map.exists():
            shutil.rmtree(map)
        map.mkdir(parents=True)
        self.passages = BlokSchrijver(map / "passages", blokgrootte)
        self.docs = BlokSchrijver(map / "docs", blokgrootte)
        self._vocab: dict[str, int] = {}
        self._tid = array("i")          # welk woord
        self._pid = array("i")          # in welke passage
        self._tf = array("H")           # hoe vaak
        self._lengte = array("I")       # tokens per passage
        self.bronnen: Counter = Counter()
        self.tokens = 0

    def __len__(self) -> int:
        return self.passages.n

    def voeg_toe(self, doc: dict) -> int:
        """Knipt een document in passages en indexeert ze. Geeft het aantal."""
        tekst = doc.get("text") or ""
        if not tekst.strip():
            return 0
        # De eerste regel is bij elke bron in dit corpus de titel: het lemma bij
        # Wiktionary, het artikel bij Wikipedia, de inhoudsindicatie bij
        # rechtspraak, het onderwerp bij een Kamerstuk. Die woorden tellen bij
        # elke passage van het document mee, want wie "Arabische Liga" zoekt
        # bedoelt ook de derde alinea van dat artikel.
        titel = tekst.split("\n", 1)[0].strip()[:200]
        titelwoorden = woorden(titel)

        docnr = self.docs.schrijf({
            "i": doc.get("id", ""),
            "b": doc.get("source", ""),
            "l": doc.get("license", ""),
            "u": doc.get("url", ""),
            "k": titel,
        })
        self.bronnen[doc.get("source", "")] += 1

        n = 0
        for passage in knip_passages(tekst):
            pid = self.passages.schrijf({"t": passage, "d": docnr})
            telling = Counter(titelwoorden)
            telling.update(woorden(passage))
            lengte = sum(telling.values())
            self._lengte.append(min(lengte, 2 ** 32 - 1))
            self.tokens += lengte
            for term, tf in telling.items():
                self._tid.append(self._term_id(term))
                self._pid.append(pid)
                self._tf.append(min(tf, 65535))
            n += 1
        return n

    def _term_id(self, term: str) -> int:
        tid = self._vocab.get(term)
        if tid is None:
            tid = len(self._vocab)
            self._vocab[term] = tid
        return tid

    def sluit(self) -> dict:
        """Sorteert de postings per woord en schrijft alles naar schijf."""
        self.passages.sluit()
        self.docs.sluit()

        tid = np.frombuffer(self._tid, dtype=np.int32)
        pid = np.frombuffer(self._pid, dtype=np.int32)
        tf = np.frombuffer(self._tf, dtype=np.uint16)

        # Stabiel sorteren op woord. Stabiel is hier geen detail: de passages
        # zijn oplopend toegevoegd, dus binnen een woord blijven de nummers
        # oplopend staan. Dat maakt twee postinglijsten samen te voegen zonder
        # ze eerst te sorteren, en dat is waar een zoeker zijn tijd verliest.
        volgorde = np.argsort(tid, kind="stable")
        post = pid[volgorde]
        posttf = tf[volgorde]
        df = np.bincount(tid, minlength=len(self._vocab)).astype(np.int64)
        begin = np.concatenate(([0], np.cumsum(df)))[:-1]

        # De termen op hun sleutel sorteren, en de rijen meenemen.
        termen = list(self._vocab)                      # op term_id-volgorde
        sleutels = np.fromiter((term_hash(t) for t in termen),
                               dtype=np.uint64, count=len(termen))
        hvolgorde = np.argsort(sleutels, kind="stable")

        koppen = array("q")
        with open(self.map / "termen.txt", "wb") as f:
            offset = 0
            for i in hvolgorde:
                koppen.append(offset)
                offset += f.write(termen[i].encode("utf-8") + b"\n")
            koppen.append(offset)

        np.save(self.map / "hash.npy", sleutels[hvolgorde])
        np.save(self.map / "termoff.npy", np.frombuffer(koppen, dtype=np.int64))
        np.save(self.map / "postbegin.npy", begin[hvolgorde])
        np.save(self.map / "df.npy", df[hvolgorde].astype(np.int32))
        np.save(self.map / "post.npy", post)
        np.save(self.map / "posttf.npy", posttf)
        np.save(self.map / "lengte.npy",
                np.frombuffer(self._lengte, dtype=np.uint32))

        stand = {
            "passages": self.passages.n,
            "documenten": self.docs.n,
            "termen": len(termen),
            "postings": int(len(post)),
            "tokens": self.tokens,
            "bronnen": dict(self.bronnen),
        }
        # Dit bestand komt als laatste. Zolang het er niet is, is het segment
        # half en wordt het door de zoeker overgeslagen en door een volgende
        # bouw overschreven. Zo overleeft de index een ctrl-c.
        (self.map / "klaar.json").write_text(
            json.dumps(stand, ensure_ascii=False), encoding="utf-8")
        return stand


def _bouw_shard(shard: Path, uit: Path, per_segment: int, limiet: int | None,
                bronnen: set[str] | None) -> dict:
    """Indexeert één corpusbestand. Draait in een eigen proces."""
    gedaan = uit / "shards" / f"{shard.name.split('.')[0]}.json"
    gedaan.parent.mkdir(parents=True, exist_ok=True)
    if gedaan.exists():
        return json.loads(gedaan.read_text(encoding="utf-8"))

    naam = shard.name.split(".")[0]
    segmenten: list[str] = []
    stand = {"passages": 0, "documenten": 0, "postings": 0, "tokens": 0,
             "bronnen": Counter()}
    schrijver: SegmentSchrijver | None = None
    n_doc = 0

    for doc in read_jsonl(shard):
        if bronnen and doc.get("source") not in bronnen:
            continue
        if limiet and n_doc >= limiet:
            break
        if schrijver is None:
            segnaam = f"{naam}-{len(segmenten):02d}"
            schrijver = SegmentSchrijver(uit / "seg" / segnaam)
            segmenten.append(segnaam)
        schrijver.voeg_toe(doc)
        n_doc += 1
        if len(schrijver) >= per_segment:
            _tel_op(stand, schrijver.sluit())
            schrijver = None

    if schrijver is not None:
        if len(schrijver):
            _tel_op(stand, schrijver.sluit())
        else:
            shutil.rmtree(schrijver.map, ignore_errors=True)
            segmenten.pop()

    stand["bronnen"] = dict(stand["bronnen"])
    stand["segmenten"] = segmenten
    gedaan.write_text(json.dumps(stand, ensure_ascii=False), encoding="utf-8")
    return stand


def _tel_op(stand: dict, seg: dict) -> None:
    for sleutel in ("passages", "documenten", "postings", "tokens"):
        stand[sleutel] += seg[sleutel]
    stand["bronnen"].update(seg["bronnen"])


def bouw(shards: list[Path], uit: Path = INDEX, processen: int = 6,
         per_segment: int = PASSAGES_PER_SEGMENT, limiet: int | None = None,
         bronnen: set[str] | None = None) -> dict:
    """Bouwt de index over de opgegeven corpusbestanden."""
    uit.mkdir(parents=True, exist_ok=True)
    totaal = {"passages": 0, "documenten": 0, "postings": 0, "tokens": 0,
              "bronnen": Counter(), "shards": []}
    t0 = time.time()
    prog = Progress("index", total=len(shards))
    prog.render()

    with ProcessPoolExecutor(max_workers=processen) as pool:
        taken = {pool.submit(_bouw_shard, s, uit, per_segment, limiet, bronnen): s
                 for s in shards}
        for klaar in as_completed(taken):
            stand = klaar.result()
            _tel_op(totaal, stand)
            totaal["shards"].append(taken[klaar].name)
            prog.update(1)
    prog.done()

    totaal["bronnen"] = dict(totaal["bronnen"])
    totaal["seconden"] = round(time.time() - t0, 1)
    (uit / "index.json").write_text(
        json.dumps(totaal, ensure_ascii=False, indent=1), encoding="utf-8")
    return totaal


def _mb(pad: Path) -> float:
    return sum(p.stat().st_size for p in pad.rglob("*") if p.is_file()) / 1e6


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="De zoekindex bouwen")
    p.add_argument("--corpus", default=str(SCHOON),
                   help="map met het schoongemaakte corpus")
    p.add_argument("--uit", default=str(INDEX))
    p.add_argument("--processen", type=int,
                   default=max(1, min(6, (os.cpu_count() or 4) - 2)),
                   help="standaard laag: er wordt meestal tegelijk getraind")
    p.add_argument("--per-segment", type=int, default=PASSAGES_PER_SEGMENT)
    p.add_argument("--limiet", type=int, default=None,
                   help="hooguit zoveel documenten per bestand (voor een proef)")
    p.add_argument("--bronnen", default=None,
                   help="alleen deze bronnen, kommagescheiden")
    p.add_argument("--opnieuw", action="store_true",
                   help="gooit een bestaande index weg en begint overnieuw")
    a = p.parse_args()

    uit = Path(a.uit)
    if a.opnieuw and uit.exists():
        shutil.rmtree(uit)
    shards = sorted(Path(a.corpus).glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"geen corpusbestanden in {a.corpus}")

    bronnen = set(a.bronnen.split(",")) if a.bronnen else None
    print(f"{len(shards)} bestanden, {a.processen} processen"
          f"{f', alleen {sorted(bronnen)}' if bronnen else ''}"
          f"{f', {a.limiet:,} docs per bestand' if a.limiet else ''}")

    stand = bouw(shards, uit, a.processen, a.per_segment, a.limiet, bronnen)

    print(f"\n  documenten : {stand['documenten']:,}")
    print(f"  passages   : {stand['passages']:,}")
    print(f"  postings   : {stand['postings']:,}")
    print(f"  tokens     : {stand['tokens']:,}")
    print(f"  op schijf  : {_mb(uit):,.0f} MB")
    print(f"  duur       : {stand['seconden']:,.0f}s")
    for bron, n in sorted(stand["bronnen"].items(), key=lambda x: -x[1]):
        print(f"    {bron:<16} {n:>9,}")
