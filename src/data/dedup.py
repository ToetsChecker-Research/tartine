"""Deduplicatie van het corpus: exact en bij benadering.

De oude pijplijn deed een MD5 over de volledige tekst. Dat vangt alleen
letterlijke kopieen. In de praktijk is het probleem bijna-duplicatie: dezelfde
uitspraak met een ander zaaknummer, hetzelfde persbericht in drie
staatscouranten, een Wikipedia-artikel en zijn eigen doorverwijspagina. Zulke
paren verschillen in een paar procent van de woorden en glippen door elke
hash-check heen, terwijl ze het model wel laten memoriseren.

Waarom dat zwaar telt: een document dat tien keer in het corpus zit krijgt tien
keer zoveel gradient als een uniek document. Bij duplicaatpercentages van tien
tot dertig procent, wat normaal is voor overheids- en rechtspraakdata, verspil
je dus een groot deel van je toch al schaarse GPU-uren aan het instampen van
dezelfde alinea's. Bij weinig compute is dedup geen hygiene maar snelheid.

Aanpak: MinHash + LSH-banding over woord-5-grammen, geheel in numpy zodat er
geen extra afhankelijkheid nodig is en het geheugen voorspelbaar blijft
(B * 8 bytes per document, ongeacht documentlengte).
"""

from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import Progress  # noqa: E402

MERSENNE = np.uint64((1 << 61) - 1)
SHINGLE = 5          # woord-n-grammen als "vingerafdruk"
BANDS = 14
ROWS = 9             # 14 * 9 = 126 permutaties -> drempel ~0.75 Jaccard
NUM_PERM = BANDS * ROWS

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def _woorden(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return _WS.sub(" ", _PUNCT.sub(" ", text)).strip().split()


# blake2b in plaats van een eigen FNV-lus. FNV in Python itereert per byte en
# haalde 255.000 hashes per seconde; blake2b draait in C en haalt er 1,4 miljoen.
# Dat telt zwaar: elk document levert honderden shingles op en die worden niet
# gecachet, in tegenstelling tot de woordhashes in decontaminate.py.
#
# Niet gekozen: crc32 gecombineerd met adler32 is nog drie keer sneller, maar
# adler32 geeft sterk gecorreleerde waarden voor gelijkende invoer. Precies de
# verkeerde faalmodus voor MinHash, waar botsingen tussen lijkende shingles
# rechtstreeks valse duplicaten opleveren.
def _hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(),
                          "little")


def exacte_hash(text: str, woorden: list[str] | None = None) -> int:
    """Hash over genormaliseerde tekst: vangt kopieen die alleen in witruimte,
    hoofdletters of leestekens verschillen."""
    return _hash(" ".join(woorden if woorden is not None else _woorden(text)))


class MinHasher:
    """Berekent een MinHash-signatuur en daaruit B bandhashes per document."""

    def __init__(self, seed: int = 20250815):
        rng = np.random.default_rng(seed)
        # a mag niet 0 zijn, anders is de permutatie constant.
        self.a = rng.integers(1, MERSENNE, size=NUM_PERM, dtype=np.uint64)
        self.b = rng.integers(0, MERSENNE, size=NUM_PERM, dtype=np.uint64)

    def signatuur(self, text: str, woorden: list[str] | None = None) -> np.ndarray | None:
        w = woorden if woorden is not None else _woorden(text)
        if len(w) < SHINGLE:
            return None
        shingles = {_hash(" ".join(w[i:i + SHINGLE])) for i in range(len(w) - SHINGLE + 1)}
        if not shingles:
            return None
        sh = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
        with np.errstate(over="ignore"):
            # (S, P) is te groot voor lange documenten; in blokken van 4096
            # shingles blijft het geheugen begrensd.
            best = np.full(NUM_PERM, np.iinfo(np.uint64).max, dtype=np.uint64)
            for i in range(0, sh.size, 4096):
                blok = sh[i:i + 4096, None]
                perm = (self.a[None, :] * blok + self.b[None, :]) % MERSENNE
                np.minimum(best, perm.min(axis=0), out=best)
        return best

    def bandhashes(self, text: str, woorden: list[str] | None = None) -> np.ndarray | None:
        """B hashes; twee documenten in dezelfde band-bucket zijn kandidaat-duplicaat."""
        sig = self.signatuur(text, woorden)
        if sig is None:
            return None
        banden = sig.reshape(BANDS, ROWS)
        with np.errstate(over="ignore"):
            # Polynoomhash over de rijen van elke band, plus het bandnummer zodat
            # dezelfde rijwaarden in verschillende banden niet botsen.
            gewichten = (np.uint64(1099511628211) ** np.arange(ROWS, dtype=np.uint64))
            uit = (banden * gewichten[None, :]).sum(axis=1, dtype=np.uint64)
            uit ^= np.arange(BANDS, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        return uit


class Deduplicator:
    """Twee passes. Eerst signatuur per document verzamelen, dan in een klap
    bepalen welke documenten weg moeten."""

    def __init__(self):
        self.hasher = MinHasher()
        self._exact: set[int] = set()
        self._banden: list[np.ndarray] = []
        self._indices: list[int] = []
        self.n_gezien = 0
        self.n_exact = 0
        self.n_kort = 0

    def voeg_toe(self, index: int, text: str) -> bool:
        """Registreer een document. False = nu al een exacte kopie."""
        self.n_gezien += 1
        # Een keer tokeniseren en delen. `_woorden` doet NFKD-normalisatie plus
        # twee regex-vervangingen over de hele tekst; dat twee keer per document
        # doen kostte drie milliseconde per document voor niets.
        w = _woorden(text)
        h = exacte_hash(text, w)
        if h in self._exact:
            self.n_exact += 1
            return False
        self._exact.add(h)

        bh = self.hasher.bandhashes(text, w)
        if bh is None:
            self.n_kort += 1
            return True          # te kort om te vergelijken, laat staan
        self._banden.append(bh)
        self._indices.append(index)
        return True

    def voeg_toe_signatuur(self, index: int, exact: int,
                           banden: "np.ndarray | None") -> bool:
        """Zelfde als voeg_toe, maar met een elders berekende signatuur.

        Gebruikt door de parallelle pijplijn: het hashen gebeurt in de
        werkerprocessen, het bijhouden van wat we al gezien hebben blijft hier
        omdat dat gedeelde toestand is.
        """
        self.n_gezien += 1
        if exact in self._exact:
            self.n_exact += 1
            return False
        self._exact.add(exact)
        if banden is None:
            self.n_kort += 1
            return True
        self._banden.append(banden)
        self._indices.append(index)
        return True

    def dubbele_indices(self) -> set[int]:
        """Geeft de indices die weg moeten. Het eerst geziene exemplaar blijft."""
        if not self._banden:
            return set()
        M = np.vstack(self._banden)                 # (N, BANDS)
        idx = np.asarray(self._indices)
        weg = np.zeros(M.shape[0], dtype=bool)

        for b in range(BANDS):
            kolom = M[:, b]
            volgorde = np.argsort(kolom, kind="stable")
            gesorteerd = kolom[volgorde]
            # Elke run van gelijke bucket-hashes is een groep bijna-duplicaten.
            # Alles behalve de eerste in documentvolgorde gaat eruit.
            nieuw = np.empty(gesorteerd.shape, dtype=bool)
            nieuw[0] = True
            np.not_equal(gesorteerd[1:], gesorteerd[:-1], out=nieuw[1:])
            groep_id = np.cumsum(nieuw) - 1
            # Eerste voorkomen per groep bepalen op oorspronkelijke documentindex.
            eerste = np.full(groep_id[-1] + 1, np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(eerste, groep_id, idx[volgorde])
            is_eerste = idx[volgorde] == eerste[groep_id]
            weg[volgorde[~is_eerste]] = True

        return set(idx[weg].tolist())

    def report(self, verwijderd: int) -> str:
        if not self.n_gezien:
            return "  (niets gezien)"
        totaal = self.n_exact + verwijderd
        return (f"  gezien       : {self.n_gezien:,}\n"
                f"  exact dubbel : {self.n_exact:,} ({100*self.n_exact/self.n_gezien:.2f}%)\n"
                f"  bijna dubbel : {verwijderd:,} ({100*verwijderd/self.n_gezien:.2f}%)\n"
                f"  te kort      : {self.n_kort:,}\n"
                f"  totaal weg   : {totaal:,} ({100*totaal/self.n_gezien:.2f}%)")


if __name__ == "__main__":
    origineel = ("De rechtbank overweegt dat de vordering van eiser toewijsbaar is "
                 "omdat gedaagde de overeenkomst niet is nagekomen binnen de "
                 "gestelde termijn van dertig dagen na dagtekening van de "
                 "aanmaning die per aangetekende post is verzonden aan het "
                 "laatst bekende adres van gedaagde in deze procedure.")
    varianten = {
        "identiek":            origineel,
        "andere leestekens":   origineel.replace(",", "").upper(),
        "een woord anders":    origineel.replace("dertig", "veertig"),
        "zaaknummer erbij":    "Zaaknummer 12345. " + origineel,
        "compleet ander stuk": ("Het hof bekrachtigt het vonnis van de rechtbank en "
                                "veroordeelt appellant in de kosten van het hoger "
                                "beroep, tot op heden begroot op tweeduizend euro "
                                "aan salaris voor de advocaat en het griffierecht "
                                "dat in eerste aanleg reeds is voldaan door partijen."),
    }
    d = Deduplicator()
    d.voeg_toe(0, origineel)
    for i, (naam, tekst) in enumerate(varianten.items(), start=1):
        exact_nieuw = d.voeg_toe(i, tekst)
        print(f"  {naam:22s} exact-nieuw={exact_nieuw}")
    weg = d.dubbele_indices()
    print(f"\n  bijna-duplicaat gevonden op indices: {sorted(weg)}")
    print(f"  (0=origineel, {', '.join(f'{i}={n}' for i,n in enumerate(varianten,1))})")
    print()
    print(d.report(len(weg)))
