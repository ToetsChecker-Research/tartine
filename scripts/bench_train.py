"""Meet doorvoer en piekgeheugen van een trainingsstap, per micro-batch.

Waarom dit bestaat: de doorvoer van deze trainer hangt aan twee dingen die je
niet kunt beredeneren, alleen meten.

  1. Welke SDPA-kernel je PyTorch-build heeft. Een build zonder FlashAttention
     valt bij GQA terug op de math-backend, en dat kost een factor tien.
  2. Waar de micro-batch precies tegen de VRAM-grens aan loopt. Windows OOM't
     niet maar wijkt uit naar systeem-RAM, en dan zakt de doorvoer zonder dat
     er iets in de logs staat.

Draai dit met een vrije GPU, anders meet je de andere run mee.

    python scripts/bench_train.py
    python scripts/bench_train.py --micro-batches 2,4,8 --preset lite
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.model import (BoterhamConfig, BoterhamForCausalLM, PRESETS,  # noqa: E402
                       gqa_kernel_beschikbaar)

DOEL_BATCH = 128          # sequenties per optimizerstap, gelijk aan de echte run


def meet(preset: str, micro_batch: int, seq_len: int, vocab: int,
         compileren: bool, stappen: int = 3) -> dict:
    accum = max(1, DOEL_BATCH // micro_batch)
    # Zonder dit draait de fp32-kant (o.a. de logits in de loss) over de trage
    # fp32-eenheden in plaats van over de tensor cores, en meet je iets anders
    # dan train.py doet.
    torch.set_float32_matmul_precision("high")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = BoterhamForCausalLM(BoterhamConfig(
        **{**PRESETS[preset], "vocab_size": vocab,
           "max_position_embeddings": max(seq_len, 2048)})).to("cuda")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    if compileren:
        model = torch.compile(model)

    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randint(0, vocab, (micro_batch, seq_len), device="cuda",
                      generator=g, dtype=torch.long)

    def stap():
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with autocast:
                verlies = model(x, labels=x)["loss"] / accum
            verlies.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    stap()                                  # warmdraaien plus compileren
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(stappen):
        stap()
    torch.cuda.synchronize()
    duur = (time.perf_counter() - t0) / stappen

    piek = torch.cuda.max_memory_allocated() / 1e9
    del model, opt, x
    torch.cuda.empty_cache()
    return {"micro_batch": micro_batch, "accum": accum, "sec": duur,
            "tok_s": micro_batch * accum * seq_len / duur, "vram": piek}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", default="lite", choices=list(PRESETS))
    p.add_argument("--micro-batches", default="2,4,8")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--geen-compile", action="store_true")
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Geen CUDA, dan valt er niets te meten.")

    naam = torch.cuda.get_device_name(0)
    totaal = torch.cuda.get_device_properties(0).total_memory / 1e9
    vrij = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n{naam} | {totaal:.1f} GB, nu {vrij:.1f} GB vrij | torch {torch.__version__}")
    if vrij < 0.8 * totaal:
        print("  LET OP: er draait nog iets anders op deze GPU. De getallen "
              "hieronder zijn dan te laag.")
    mcfg = BoterhamConfig(**PRESETS[a.preset])
    gqa = gqa_kernel_beschikbaar(mcfg.num_attention_heads,
                                 mcfg.num_key_value_heads, mcfg.head_dim)
    print(f"GQA-pad: {'enable_gqa in de kernel' if gqa else 'repeat_kv (kernel kan het niet)'}")
    print(f"preset {a.preset} | seq {a.seq_len} | doelbatch {DOEL_BATCH} sequenties "
          f"= {DOEL_BATCH * a.seq_len:,} tokens per stap\n")

    print(f"{'micro':>6} {'accum':>6} {'sec/stap':>9} {'tok/s':>9} {'VRAM':>7}   uren voor 12k stappen")
    print("-" * 66)
    beste = None
    for mb in [int(v) for v in a.micro_batches.split(",")]:
        try:
            r = meet(a.preset, mb, a.seq_len, a.vocab, not a.geen_compile)
        except RuntimeError as e:
            # Een echte OOM komt hier soms als torch.cuda.OutOfMemoryError en
            # soms, vanuit een inductor-kernel, als kale RuntimeError binnen.
            if "out of memory" not in str(e).lower():
                raise
            print(f"{mb:>6} {'':>6} {'':>9} {'':>9} {'':>7}   past niet")
            torch.cuda.empty_cache()
            # Na een OOM is grotere alsnog proberen zinloos, en de allocator
            # staat er te beroerd voor om er nog iets aan te meten.
            break
        vlag = ""
        if r["vram"] > 0.92 * totaal:
            vlag = "  <- tegen de grens, wijkt uit naar systeem-RAM"
        elif beste is None or r["tok_s"] > beste["tok_s"]:
            beste = r
        print(f"{r['micro_batch']:>6} {r['accum']:>6} {r['sec']:>9.2f} "
              f"{r['tok_s']:>9,.0f} {r['vram']:>6.2f}G   {12000 * r['sec'] / 3600:>6.1f}{vlag}")
        if vlag:
            break

    if beste:
        print(f"\nSnelste dat ruim past: --micro-batch {beste['micro_batch']} "
              f"--grad-accum {beste['accum']}")


if __name__ == "__main__":
    main()
