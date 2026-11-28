"""Doet het zware werk van pass 1 in een apart proces.

Waarom een eigen module: op Windows start multiprocessing nieuwe processen met
`spawn`, niet met `fork`. Alles wat een werker nodig heeft moet dus importeerbaar
zijn op modulniveau, en de zware toestand moet per werker eenmalig geladen worden
in plaats van bij elke taak opnieuw.

Wat er precies parallel gaat: normaliseren, boilerplate strippen, het
kwaliteitsfilter, PII wissen, de benchmarkcontrole en het berekenen van de
MinHash-signatuur. Dat is samen ongeveer 24 milliseconde per document en het is
volledig onafhankelijk per document.

Wat er niet parallel gaat: het bijhouden welke signaturen we al gezien hebben.
Dat is gedeelde toestand en die blijft in het hoofdproces, dat alleen nog
kant-en-klare signaturen hoeft op te bergen.

De decontaminatie-index is 16 miljoen 64-bits getallen, ruim 130 MB. Die wordt
met mmap geopend, zodat alle werkers dezelfde pagina's in de paginacache van het
besturingssysteem delen in plaats van er elk een eigen kopie van te maken.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import QualityFilter, config_voor, normalize, strip_boilerplate
from src.data.decontaminate import INDEX_PATH, ngram_hashes, normaliseer
from src.data.dedup import MinHasher, _woorden, exacte_hash
from src.data.pii import behoud_uit, scrubber_voor

_STAAT: dict = {}


def init(decontamineren: bool = True) -> None:
    """Eenmalig per werkerproces."""
    _STAAT["minhash"] = MinHasher()
    _STAAT["filters"] = {}
    _STAAT["scrubbers"] = {}
    _STAAT["index"] = (np.load(INDEX_PATH, mmap_mode="r") if decontamineren else None)


def _overlap(tekst: str) -> int:
    index = _STAAT["index"]
    if index is None:
        return 0
    h = ngram_hashes(normaliseer(tekst))
    if h.size == 0:
        return 0
    pos = np.searchsorted(index, h)
    pos[pos >= index.size] = 0
    return int((np.asarray(index[pos]) == h).sum())


def verwerk(taak: tuple[str, str, str, str, str, dict]):
    """Verwerkt een document en geeft terug wat het hoofdproces nodig heeft.

    Retourneert (status, bron, payload). De bron gaat altijd mee, ook bij een
    afkeuring: het rapport telt per bron hoeveel er in elke stap sneuvelt, en
    zonder die informatie is niet te zien welke bron rommelig is.
      ("kwaliteit", bron, reden)   afgekeurd door het kwaliteitsfilter
      ("benchmark", bron, None)    deelt tekst met een benchmark
      ("ok", bron, dict)           schone tekst, hashes en de PII-telling
    """
    tekst_ruw, bron, licentie, ident, url, meta = taak

    tekst = strip_boilerplate(normalize(tekst_ruw))

    filters = _STAAT["filters"]
    if bron not in filters:
        filters[bron] = QualityFilter(config_voor(bron))
    reden = filters[bron].check(tekst)
    if reden:
        return ("kwaliteit", bron, reden)

    scrubbers = _STAAT["scrubbers"]
    if bron not in scrubbers:
        scrubbers[bron] = scrubber_voor(bron)
    scrubber = scrubbers[bron]
    voor = dict(scrubber.counts)
    tekst = scrubber.scrub(tekst, behoud_uit({"meta": meta}))
    pii = {k: scrubber.counts[k] - voor.get(k, 0)
           for k in scrubber.counts if scrubber.counts[k] - voor.get(k, 0)}

    if _overlap(tekst):
        return ("benchmark", bron, None)

    woorden = _woorden(tekst)
    banden = _STAAT["minhash"].bandhashes(tekst, woorden)
    return ("ok", bron, {
        "text": tekst, "source": bron, "license": licentie, "id": ident, "url": url,
        "exact": exacte_hash(tekst, woorden),
        "banden": None if banden is None else banden.tobytes(),
        "pii": pii,
    })
