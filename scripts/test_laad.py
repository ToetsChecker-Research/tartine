"""Bewaakt `finetune.laad_data`: de blokgewijze tokenisatie.

Waarom dit bestaat. Op 18-08-2026 laadde `laad_data` de hele instructieset in
een keer: 495.914 prompts en antwoorden door `encode_batch`, met alle
`Encoding`-objecten tegelijk in het geheugen. Dat liep op tot 12,1 GB
privegeheugen op een machine met 16 GB, waarna het proces een kwartier met de
pagefile stond te wisselen op 1,4 kern, met de GPU op 0% en geen enkele regel
uitvoer. Het zag eruit als een vastloper en het was er geen.

De oplossing is per blok tokeniseren. Dat mag de uitkomst niet veranderen, en
dat is precies wat hier gecontroleerd wordt:

  1. dezelfde data door blokken van 137 geeft byte voor byte dezelfde arrays
     als door blokken van 20.000;
  2. de token-ids zijn terug te decoderen naar de prompt en het antwoord die
     erin gingen, dus er is niets verschoven of door elkaar geraakt;
  3. de administratie klopt: offsets, lengtes en taakcodes horen bij elkaar.

Draaien:

    python scripts/test_laad.py
    python scripts/test_laad.py --n 2000
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer  # noqa: E402

import finetune  # noqa: E402

BRON = ROOT / "data" / "instructie" / "alles.jsonl.gz"


def proefset(n: int, uit: Path) -> list[dict]:
    """De eerste n voorbeelden, apart weggeschreven zodat de cache niet meedoet."""
    voorbeelden = []
    with gzip.open(BRON, "rt", encoding="utf-8") as f, \
         gzip.open(uit, "wt", encoding="utf-8") as w:
        for i, regel in enumerate(f):
            if i >= n:
                break
            w.write(regel)
            voorbeelden.append(json.loads(regel))
    return voorbeelden


def gelijk(a: finetune.InstructieSet, b: finetune.InstructieSet) -> None:
    assert len(a) == len(b), f"aantal verschilt: {len(a)} tegen {len(b)}"
    for naam in ("ids", "offsets", "lengtes", "promptlen", "taken"):
        x, y = getattr(a, naam), getattr(b, naam)
        assert np.array_equal(x, y), f"{naam} verschilt"
    assert a.taaknamen == b.taaknamen, "taaknamen verschillen"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=3000, help="voorbeelden uit alles.jsonl.gz")
    a = p.parse_args()

    if not BRON.exists():
        print(f"Geen {BRON}. Draai eerst scripts/ronde.py --tot samenvoegen.")
        return 1

    tijdelijk = ROOT / "data" / "instructie" / "_test_laad.jsonl.gz"
    voorbeelden = proefset(a.n, tijdelijk)
    tok = Tokenizer.from_file(str(finetune.TOKENIZER))
    print(f"proefset: {len(voorbeelden):,} voorbeelden uit {BRON.name}\n")

    origineel = finetune.TOKENISEER_BLOK
    try:
        finetune.TOKENISEER_BLOK = 20_000
        groot = finetune.laad_data(tijdelijk, tok, 2048, cache=False)
        finetune.TOKENISEER_BLOK = 137
        klein = finetune.laad_data(tijdelijk, tok, 2048, cache=False)
    finally:
        finetune.TOKENISEER_BLOK = origineel
        tijdelijk.unlink(missing_ok=True)

    gelijk(groot, klein)
    print(f"1. blok 137 == blok 20.000        ok ({len(groot):,} voorbeelden, "
          f"{groot.ids.size:,} tokens)")

    assert int(groot.lengtes.sum()) == groot.ids.size, "lengtes tellen niet op tot ids"
    verwacht = np.concatenate([[0], np.cumsum(groot.lengtes[:-1])])
    assert np.array_equal(groot.offsets, verwacht), "offsets lopen niet door"
    assert groot.taaknamen == sorted(groot.taaknamen), "taaknamen niet alfabetisch"
    assert groot.taken.max() < len(groot.taaknamen), "taakcode buiten bereik"
    print("2. offsets, lengtes en taakcodes  ok")

    # Terug naar de bron, en dat gaat op token-ids en niet op gedecodeerde
    # tekst. `decode` zet een spatie achter een speciaal token, dus
    # "<|gebruiker|>" gevolgd door een regeleinde komt terug met een spatie
    # ertussen. Dat is een eigenschap van de decoder en niet van onze data;
    # erop testen zou een test opleveren die altijd rood staat. De ids zijn
    # bovendien precies wat het model ziet.
    #
    # Ingekorte voorbeelden slaan we over, want daar hoort het origineel juist
    # niet uit te komen.
    bos = tok.token_to_id("<s>")
    gecontroleerd = 0
    for i, v in enumerate(voorbeelden[:len(groot)]):
        rij = groot.rij(i)
        if int(groot.lengtes[i]) >= 2048:
            continue
        assert rij[0] == bos, f"voorbeeld {i} begint niet met <s>"
        pl = int(groot.promptlen[i])
        verwacht_p = tok.encode(v["prompt"], add_special_tokens=False).ids
        verwacht_a = tok.encode(v["antwoord"], add_special_tokens=False).ids
        assert list(rij[1:pl]) == verwacht_p, f"voorbeeld {i}: prompt wijkt af"
        assert list(rij[pl:]) == verwacht_a, f"voorbeeld {i}: antwoord wijkt af"
        assert groot.taaknamen[int(groot.taken[i])] == v.get("taak", "?"), \
            f"voorbeeld {i}: verkeerde taak"
        gecontroleerd += 1
    print(f"3. terug naar prompt en antwoord  ok ({gecontroleerd:,} gecontroleerd)")

    print("\nalles goed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
