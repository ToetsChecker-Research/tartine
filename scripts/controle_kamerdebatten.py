"""Controleert de opgehaalde kamerdebatten op metadata en PII-gedrag.

Op echte documenten, niet op een verzonnen zin: de test in
scripts/test_pii_sprekers.py bewijst dat de logica klopt, dit bewijst dat de
data waar die logica op leunt er ook echt in zit.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.common import read_jsonl  # noqa: E402
from src.data.pii import behoud_uit, scrubber_voor  # noqa: E402

PAD = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus" / "kamerdebatten.jsonl.gz"

docs = list(read_jsonl(PAD))
met = [d for d in docs if behoud_uit(d)]
print(f"documenten            : {len(docs):,}")
print(f"met sprekers in meta  : {len(met):,} ({100*len(met)/len(docs):.1f}%)")
print(f"gemiddeld per document: {sum(len(behoud_uit(d)) for d in met)/max(len(met),1):.1f} sprekers")

# Het grootste document met de meeste sprekers: daar is het effect het best zichtbaar.
d = max(met, key=lambda x: len(behoud_uit(x)))
sprekers = behoud_uit(d)
print(f"\nvoorbeeld: {len(d['text']):,} tekens, {len(sprekers)} sprekers")
print(f"  eerste vijf: {sorted(sprekers)[:5]}")

sc = scrubber_voor("kamerdebatten")
voor = dict(sc.counts)
met_lijst = sc.scrub(d["text"], sprekers)
n_met = sum(sc.counts[k] - voor.get(k, 0) for k in sc.counts)

sc2 = scrubber_voor("kamerdebatten")
zonder_lijst = sc2.scrub(d["text"])
n_zonder = sum(sc2.counts.values())

print(f"\ngeredigeerd met sprekerslijst : {n_met:,} namen")
print(f"geredigeerd zonder lijst      : {n_zonder:,} namen")
print(f"gespaard door de lijst        : {n_zonder - n_met:,} ambtsdragers in functie")

bewaard = [s for s in sprekers if s in met_lijst]
print(f"\nsprekers die in de tekst overleven: {len(bewaard)}/{len(sprekers)}")
print(f"placeholders in de uitvoer       : {met_lijst.count('[NAAM]'):,}")
