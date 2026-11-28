"""Zet het schone corpus om naar binaire tokenstromen voor de training.

Twee dingen die de eerste versie van deze repo duur maakte:

  1. De tokens stonden als int64 in een .pt-bestand: acht bytes per token,
     terwijl het vocabulaire 32.000 groot is en dus in twee bytes past. Dat is
     vier keer zoveel schijf, vier keer zoveel leeswerk en vier keer zoveel
     paginacache. Hier wordt het uint16.
  2. Het hele bestand werd met torch.load in het geheugen getrokken. Bij een
     corpus van tientallen miljarden tokens kan dat niet. Hier komt er een
     memmap uit: het besturingssysteem laadt alleen de pagina's die de
     dataloader op dat moment aanraakt, dus het corpus mag groter zijn dan je
     RAM.

De validatiesplit gaat over hele documenten, niet over tokenblokken. Splitsen
op blokniveau laat de helft van een document in train en de andere helft in val
belanden, en dan meet je validatieloss op tekst die het model letterlijk net
gezien heeft.
"""

from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import Progress, read_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
BIN = ROOT / "data" / "bin"
TOKENIZER = ROOT / "tokenizer" / "boterham.json"

DTYPE = np.uint16          # geldig zolang vocab_size <= 65.536


def tokeniseer(val_fractie: float = 0.005, seed: int = 20250815,
               batch: int = 1000) -> dict:
    if not TOKENIZER.exists():
        raise SystemExit(f"Geen tokenizer op {TOKENIZER}. Draai src/build_tokenizer.py")
    tok = Tokenizer.from_file(str(TOKENIZER))
    vocab = tok.get_vocab_size()
    if vocab > np.iinfo(DTYPE).max + 1:
        raise SystemExit(f"vocab {vocab} past niet in {DTYPE.__name__}")

    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}. Draai src/data/build_corpus.py")

    BIN.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Per bron een eigen bestand. Zo kan de mengverhouding tijdens de training
    # veranderen zonder opnieuw te tokeniseren, en zie je meteen hoeveel je van
    # elke bron hebt. Zie src/data/mix.py voor het waarom van de verhoudingen.
    bestanden: dict[str, object] = {"val": open(BIN / "val.bin", "wb")}
    tellingen = {"train": 0, "val": 0}
    docs = {"train": 0, "val": 0}
    per_bron: dict[str, int] = {}

    def uitvoer(split: str, bron: str):
        sleutel = "val" if split == "val" else f"train:{bron}"
        if sleutel not in bestanden:
            bestanden[sleutel] = open(BIN / f"train-{bron}.bin", "wb")
        return bestanden[sleutel]

    print(f"Tokeniseren met vocab {vocab:,}, val-fractie {val_fractie:.1%}")
    prog = Progress("tokeniseren")

    stapel: list[str] = []
    stapel_split: list[str] = []
    stapel_bron: list[str] = []

    def leeg_stapel():
        if not stapel:
            return
        gecodeerd = tok.encode_batch(stapel)
        for enc, split, bron in zip(gecodeerd, stapel_split, stapel_bron):
            arr = np.asarray(enc.ids, dtype=DTYPE)
            arr.tofile(uitvoer(split, bron))
            tellingen[split] += arr.size
            docs[split] += 1
            if split == "train":
                per_bron[bron] = per_bron.get(bron, 0) + arr.size
        stapel.clear(); stapel_split.clear(); stapel_bron.clear()

    for shard in shards:
        for doc in read_jsonl(shard):
            # Splitsen per document, met een vaste seed zodat een herhaalde run
            # exact dezelfde validatieset oplevert.
            split = "val" if rng.random() < val_fractie else "train"
            stapel.append(doc["text"])
            stapel_split.append(split)
            stapel_bron.append(doc.get("source", "?"))
            prog.update(1, len(doc["text"]))
            if len(stapel) >= batch:
                leeg_stapel()
    leeg_stapel()
    for f in bestanden.values():
        f.close()
    prog.done()

    from src.data import mix
    meta = {
        "bestanden_per_bron": {b: f"train-{b}.bin" for b in per_bron},
        "mengverhouding": mix.genormaliseerd(per_bron),
        "vocab_size": vocab,
        "dtype": DTYPE.__name__,
        "tokenizer": str(TOKENIZER.relative_to(ROOT)),
        "train_tokens": tellingen["train"],
        "val_tokens": tellingen["val"],
        "train_docs": docs["train"],
        "val_docs": docs["val"],
        "tokens_per_bron": per_bron,
        "bos_id": tok.token_to_id("<s>"),
        "eos_id": tok.token_to_id("</s>"),
        "pad_id": tok.token_to_id("<pad>"),
    }
    (BIN / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    totaal = tellingen["train"] + tellingen["val"]
    print(f"\n  train : {tellingen['train']:>14,} tokens  "
          f"({tellingen['train']*2/1e9:.2f} GB)  {docs['train']:,} documenten")
    print(f"  val   : {tellingen['val']:>14,} tokens  "
          f"({tellingen['val']*2/1e9:.2f} GB)  {docs['val']:,} documenten")
    print("\n  mengverhouding (zie src/data/mix.py voor het waarom):")
    print("    " + mix.rapport(per_bron, tellingen["train"]).replace("\n", "\n    "))

    # Chinchilla-achtige vuistregel: een model van N parameters wil ongeveer
    # 20*N tokens om compute-optimaal te zijn, en fors meer als je hem daarna
    # nog goedkoop wilt draaien.
    print(f"\n  genoeg voor compute-optimaal:")
    for naam, params in (("boterham-lite (100M)", 100e6), ("boterham-0.5B (488M)", 488e6)):
        nodig = 20 * params
        print(f"    {naam:<24} {nodig/1e9:>6.1f}B nodig  ->  "
              f"{'JA' if totaal >= nodig else f'nog {(nodig-totaal)/1e9:.1f}B te gaan'}")
    return meta


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Corpus omzetten naar uint16-bins")
    p.add_argument("--val-fractie", type=float, default=0.005)
    a = p.parse_args()
    tokeniseer(val_fractie=a.val_fractie)
