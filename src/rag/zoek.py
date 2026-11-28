"""De index bevragen: BM25 over alle segmenten.

BM25 in één zin: een passage scoort hoog als hij de zeldzame woorden uit de
vraag vaak bevat en zelf niet lang is. De drie knoppen daaronder (`K1`, `B` en
de dekkingsfactor) staan hieronder met de reden erbij.

Wat deze module bewust niet doet is de vraag herformuleren of uitbreiden met
synoniemen. Dat kán helpen maar het kan ook stilletjes het onderwerp
verschuiven, en er is nog geen vragenset om het op te meten.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.rag.blokstore import BlokLezer
from src.rag.bouw_index import INDEX, term_hash
from src.rag.tekst import woorden, zonder_stopwoorden

# De gebruikelijke waarden uit de literatuur. K1 bepaalt hoe hard een tweede
# voorkomen van hetzelfde woord nog meetelt (hij verzadigt), B hoeveel een
# lange passage gestraft wordt.
K1 = 1.2
B = 0.75

# Hoeveel het meetelt dat een passage *alle* vraagwoorden bevat in plaats van
# alleen het zeldzaamste. Zuivere BM25 telt de bijdragen op en laat een passage
# die één zeldzaam woord vijf keer noemt winnen van een passage die alle vier
# de woorden één keer noemt. Voor zoeken is dat verdedigbaar, voor een RAG niet:
# het antwoord staat in de passage die over het hele onderwerp gaat.
#
# Dat is de redenering, en op 19-08-2026 is hij gemeten en weerlegd. Op 201
# vragen met bekend brondocument (`scripts/bouw_ragvragen.py`):
#
#     dekking   recall@1   recall@5   recall@20   antwoord@20
#     0,0          71,1%      84,1%       87,6%         72,6%
#     0,25         69,2%      81,1%       86,1%         69,7%
#     0,5          66,7%      77,6%       81,1%         65,2%
#
# Op elk niveau van k en op allebei de maten is minder dekking beter, en het
# loopt netjes door over drie punten. De redenering hierboven klopt dus wel als
# beschrijving van wat de factor doet, maar niet als voorspelling van wat er
# beter van wordt: een passage die over het hele onderwerp gaat noemt de
# zeldzame woorden vanzelf ook, dus BM25 vindt hem al.
#
# Op 0,0 en daarmee zuivere BM25. Hij blijft als knop bestaan, want de meting
# staat op 201 vragen uit vier bronnen en een grotere set kan hem terugdraaien.
DEKKING = 0.0


@dataclass
class Treffer:
    score: float
    tekst: str
    titel: str
    bron: str
    licentie: str
    url: str
    doc_id: str
    segment: str
    passage: int

    def bronregel(self) -> str:
        """Eén regel waarmee iemand dit kan terugvinden."""
        stuk = self.titel or self.doc_id
        return f"{stuk} ({self.bron}, {self.url or self.doc_id})"


class Segment:
    """Eén stuk van de index. Alles wordt gememmapt en pas gelezen als het moet."""

    def __init__(self, map: Path):
        self.map = map
        self.naam = map.name
        self.stand = json.loads((map / "klaar.json").read_text(encoding="utf-8"))
        self.n = self.stand["passages"]
        self.tokens = self.stand["tokens"]
        self._hash = np.load(map / "hash.npy", mmap_mode="r")
        self._termoff = np.load(map / "termoff.npy", mmap_mode="r")
        self._begin = np.load(map / "postbegin.npy", mmap_mode="r")
        self._df = np.load(map / "df.npy", mmap_mode="r")
        self._post = np.load(map / "post.npy", mmap_mode="r")
        self._tf = np.load(map / "posttf.npy", mmap_mode="r")
        self._lengte = np.load(map / "lengte.npy", mmap_mode="r")
        self._termen = None
        self._passages = None
        self._docs = None

    # -- termen ------------------------------------------------------------

    def term_index(self, term: str) -> int | None:
        """De rij van dit woord, of None als het er niet in staat.

        Het gevonden woord wordt teruggelezen en vergeleken. Dat kost één seek
        per zoekwoord per segment en het sluit uit dat een hashbotsing
        ongemerkt de postinglijst van een ander woord teruggeeft.
        """
        sleutel = np.uint64(term_hash(term))
        i = int(np.searchsorted(self._hash, sleutel))
        if i >= len(self._hash) or self._hash[i] != sleutel:
            return None
        if self._termen is None:
            self._termen = open(self.map / "termen.txt", "rb")
        begin, eind = int(self._termoff[i]), int(self._termoff[i + 1])
        self._termen.seek(begin)
        gevonden = self._termen.read(eind - begin).decode("utf-8").rstrip("\n")
        return i if gevonden == term else None

    def df(self, i: int) -> int:
        return int(self._df[i])

    def postings(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        begin = int(self._begin[i])
        eind = begin + int(self._df[i])
        return self._post[begin:eind], self._tf[begin:eind]

    # -- passages ----------------------------------------------------------

    def passage(self, pid: int) -> tuple[str, dict]:
        if self._passages is None:
            self._passages = BlokLezer(self.map / "passages")
            self._docs = BlokLezer(self.map / "docs")
        rec = self._passages.haal(pid)
        return rec["t"], self._docs.haal(rec["d"])

    @property
    def lengtes(self) -> np.ndarray:
        return self._lengte


class Zoeker:
    """De hele index, over alle segmenten heen."""

    def __init__(self, map: Path | str = INDEX, dekking: float = DEKKING):
        self.map = Path(map)
        seg = sorted((self.map / "seg").glob("*/klaar.json")) if self.map.exists() else []
        if not seg:
            raise SystemExit(
                f"geen index in {self.map}. Bouwen met:\n"
                f"  python -m src.rag.bouw_index")
        self.segmenten = [Segment(p.parent) for p in seg]
        self.n = sum(s.n for s in self.segmenten)
        tokens = sum(s.tokens for s in self.segmenten)
        self.gem_lengte = tokens / max(self.n, 1)
        self.dekking = dekking

    def __repr__(self) -> str:
        return (f"<Zoeker {len(self.segmenten)} segmenten, {self.n:,} passages, "
                f"gemiddeld {self.gem_lengte:.0f} tokens>")

    def globale_df(self, term: str) -> int:
        """In hoeveel passages van de hele index staat dit woord?"""
        totaal = 0
        for seg in self.segmenten:
            i = seg.term_index(term)
            if i is not None:
                totaal += seg.df(i)
        return totaal

    def idf(self, term: str) -> float:
        """Hoe zeldzaam een woord is, op dezelfde schaal als BM25 gebruikt.

        Buiten het zoeken heeft dit één afnemer: de verankeringscontrole in
        motor.py. Die moet weten of een woord dat het model gebruikt maar niet
        in de context staat een feit is ("Zwolle") of stopverf ("bedragen"),
        en zeldzaamheid over dit corpus is daar het eerlijkste antwoord op dat
        we hebben. Het alternatief was een handgeschreven lijst met
        werkwoorden, en die zou precies de gevallen missen waar het om gaat.
        """
        df = self.globale_df(term)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def zoek(self, vraag: str, k: int = 8,
             bronnen: set[str] | None = None) -> list[Treffer]:
        """De k best passende passages, hoogste score eerst."""
        termen = zonder_stopwoorden(woorden(vraag))
        if not termen:
            return []
        # Een woord dat twee keer in de vraag staat weegt twee keer mee; dat is
        # wat de gebruiker bedoelt als hij het herhaalt.
        gewicht: dict[str, int] = {}
        for t in termen:
            gewicht[t] = gewicht.get(t, 0) + 1

        # Ronde 1: waar staat elk woord, en hoe zeldzaam is het over de hele
        # index? De idf moet globaal zijn, anders krijgt hetzelfde woord in
        # elk segment een andere zeldzaamheid en zijn de scores onvergelijkbaar.
        plek: list[dict[str, int]] = []
        globale_df: dict[str, int] = {t: 0 for t in gewicht}
        for seg in self.segmenten:
            rijen = {}
            for term in gewicht:
                i = seg.term_index(term)
                if i is not None:
                    rijen[term] = i
                    globale_df[term] += seg.df(i)
            plek.append(rijen)

        idf = {t: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
               for t, df in globale_df.items() if df}
        if not idf:
            return []
        gewicht_totaal = sum(gewicht[t] for t in idf)

        # Ronde 2: scoren.
        kandidaten: list[tuple[float, Segment, int]] = []
        for seg, rijen in zip(self.segmenten, plek):
            if not rijen:
                continue
            scores = np.zeros(seg.n, dtype=np.float32)
            dekking = np.zeros(seg.n, dtype=np.float32)
            for term, i in rijen.items():
                if term not in idf:
                    continue
                pids, tfs = seg.postings(i)
                if len(pids) == 0:
                    continue
                tfs = tfs.astype(np.float32)
                norm = K1 * (1 - B + B * seg.lengtes[pids] / self.gem_lengte)
                bijdrage = idf[term] * (tfs * (K1 + 1)) / (tfs + norm)
                # Geen `np.add.at`: binnen één woord komt elk passagenummer
                # precies één keer voor, dus gewone indexering telt goed op en
                # is twee ordes sneller.
                scores[pids] += gewicht[term] * bijdrage
                dekking[pids] += gewicht[term]

            if self.dekking:
                scores *= (1 - self.dekking) + self.dekking * (dekking / gewicht_totaal)

            raak = np.flatnonzero(scores)
            if len(raak) == 0:
                continue
            if len(raak) > k:
                besten = raak[np.argpartition(-scores[raak], k)[:k]]
            else:
                besten = raak
            kandidaten.extend((float(scores[p]), seg, int(p)) for p in besten)

        kandidaten.sort(key=lambda x: -x[0])

        uit: list[Treffer] = []
        for score, seg, pid in kandidaten:
            if len(uit) >= k:
                break
            tekst, doc = seg.passage(pid)
            if bronnen and doc["b"] not in bronnen:
                continue
            uit.append(Treffer(score=score, tekst=tekst, titel=doc["k"],
                               bron=doc["b"], licentie=doc["l"], url=doc["u"],
                               doc_id=doc["i"], segment=seg.naam, passage=pid))
        return uit


def context(treffers: list[Treffer], budget: int = 4200,
            met_titel: bool = True) -> tuple[str, list[Treffer]]:
    """Plakt de treffers aan elkaar tot het contextvenster vol is.

    Geeft ook terug welke treffers er echt in staan, want alleen díe mogen
    straks als bron genoemd worden. Een bronvermelding bij een passage die het
    model nooit gezien heeft is precies zo misleidend als een verzonnen feit.
    """
    stukken: list[str] = []
    gebruikt: list[Treffer] = []
    lengte = 0
    gezien: set[str] = set()
    for t in treffers:
        kern = " ".join(t.tekst.split())
        # Passages overlappen elkaar met een zin, en twee documenten kunnen
        # elkaar citeren. Dezelfde tekst twee keer in de context kost een plek
        # en levert niets.
        vinger = kern[:200].casefold()
        if vinger in gezien:
            continue
        stuk = f"{t.titel}\n{t.tekst}" if met_titel and t.titel else t.tekst
        if lengte + len(stuk) > budget and stukken:
            break
        gezien.add(vinger)
        stukken.append(stuk)
        gebruikt.append(t)
        lengte += len(stuk) + 2
    return "\n\n".join(stukken), gebruikt


if __name__ == "__main__":
    import argparse
    import sys

    p = argparse.ArgumentParser(description="De index bevragen")
    p.add_argument("vraag", nargs="+")
    p.add_argument("--index", default=str(INDEX))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--bronnen", default=None)
    p.add_argument("--dekking", type=float, default=DEKKING)
    a = p.parse_args()

    z = Zoeker(a.index, dekking=a.dekking)
    print(z, file=sys.stderr)
    bronnen = set(a.bronnen.split(",")) if a.bronnen else None
    for i, t in enumerate(z.zoek(" ".join(a.vraag), a.k, bronnen), 1):
        print(f"\n[{i}] {t.score:.2f}  {t.bronregel()}")
        print("   " + " ".join(t.tekst.split())[:400])
