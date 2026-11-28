"""Meet de doorvoer van een finetune-stap: tokenbudget, compile, en de CPU-kant.

Waarom dit los van `bench_train.py` bestaat: die meet één vaste vorm, want
pretraining knipt alles op precies `seq_len`. Finetuning heeft dat niet: elke
micro-batch heeft een eigen `(rijen, lengte)` en de verhouding tussen die twee
komt uit de lengteverdeling van de instructiedata. Een meting op willekeurige
tensors van 2048 tokens zegt daar niets over, want daar zit geen padding in en
hier gemiddeld tientallen procenten.

Drie dingen die je alleen zo te weten komt:

  1. Waar `--micro-tokens` tegen de VRAM-grens loopt. De getallen in de
     docstring van `finetune.py` (2.048 -> 4,9 GB, 4.096 -> 9,7 GB) zijn van
     vóór de geheugenfix van 17-08 en dus niet meer te vertrouwen.
  2. Of `torch.compile` hier kan. Dat staat uit op het argument "elke batch
     heeft een andere vorm", maar `_bucket` rondt lengtes al af op 64, dus het
     zijn er hooguit 32. Met `dynamic=True` compileert hij daar één kernel voor.
     Deze meting telt de hercompilaties, dus het argument wordt een getal.
  3. Hoeveel wandtijd er in `naar_tensor` gaat in plaats van in de GPU. Dat is
     een Python-lus plus een `pin_memory()` per micro-batch, synchroon vóór de
     forward. Is dat aandeel groot, dan is een vooruitlopende thread meer waard
     dan welke kernel dan ook.

Draai dit met een vrije GPU, anders meet je de andere run mee. De gewichten
doen er voor de snelheid niet toe, dus het model wordt willekeurig
geïnitialiseerd met de geometrie uit het checkpoint.

    python scripts/bench_finetune.py
    python scripts/bench_finetune.py --tokenbudgetten 2048,3072,4096 --compile
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import finetune as ft  # noqa: E402
from src.model import BoterhamConfig, BoterhamForCausalLM, PRESETS  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def bouw_model(checkpoint: str | None) -> BoterhamForCausalLM:
    """Geometrie uit het checkpoint, gewichten willekeurig.

    De gewichten laden kost een minuut aan schijf-IO en verandert geen enkele
    kernel. De *vorm* verandert alles, dus die komt wel uit het checkpoint.
    """
    if checkpoint:
        pad = pathlib.Path(checkpoint)
        if not pad.is_absolute():
            pad = ROOT / pad
        if pad.exists():
            ck = torch.load(pad, map_location="meta", weights_only=False,
                            mmap=True)
            mc = ck.get("model_config")
            if mc:
                print(f"  geometrie  : uit {pad.name}")
                return BoterhamForCausalLM(BoterhamConfig(**mc))
    print("  geometrie  : preset lite (geen checkpoint gevonden)")
    return BoterhamForCausalLM(BoterhamConfig(**PRESETS["lite"]))


def meet(model, data, cfg: ft.FinetuneConfig, pad_id: int, compileren: bool,
         stappen: int = 3) -> dict:
    """Eén optimizerstap timen, opgesplitst in CPU-kant en GPU-kant."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.set_float32_matmul_precision("high")

    model = model.to("cuda")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    draai = torch.compile(model, dynamic=True) if compileren else model
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)

    rng = np.random.default_rng(0)
    batches = ft.maak_batches(data, cfg, rng)
    nodig = cfg.grad_accum * (stappen + 1)
    if len(batches) < nodig:
        batches = (batches * (nodig // len(batches) + 1))[:nodig]

    # Padding is hier geen detail: het is het verschil tussen wat je betaalt en
    # wat je traint. Beide tellen we, zodat "tokens per seconde" niet vleiend is.
    def stap(groep, meet_cpu: bool):
        cpu = 0.0
        opt.zero_grad(set_to_none=True)
        betaald = echt = antwoord = 0
        for b in groep:
            t = time.perf_counter()
            x, y, n_i = ft.naar_tensor(data, b, pad_id, "cuda", cfg.bucket)
            if meet_cpu:
                torch.cuda.synchronize()
                cpu += time.perf_counter() - t
            with autocast:
                verlies = draai(x, labels=y)["loss"]
            verlies.backward()
            betaald += x.numel()
            echt += int(data.lengtes[b].sum())
            antwoord += n_i
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        return cpu, betaald, echt, antwoord

    # Warmdraaien. Bij compileren zit hier het gros van de compilaties, en de
    # rest komt uit de vormen die pas later langskomen; die tellen we apart.
    t_warm = time.perf_counter()
    stap(batches[:cfg.grad_accum], meet_cpu=False)
    torch.cuda.synchronize()
    warm = time.perf_counter() - t_warm
    voor = torch._dynamo.utils.counters["stats"]["unique_graphs"] if compileren else 0

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    cpu_som = betaald = echt = antwoord = 0
    for s in range(stappen):
        groep = batches[cfg.grad_accum * (s + 1):cfg.grad_accum * (s + 2)]
        c, b_, e_, a_ = stap(groep, meet_cpu=True)
        cpu_som += c
        betaald += b_
        echt += e_
        antwoord += a_
    torch.cuda.synchronize()
    duur = time.perf_counter() - t0

    na = torch._dynamo.utils.counters["stats"]["unique_graphs"] if compileren else 0
    piek = torch.cuda.max_memory_allocated() / 1e9
    del opt, draai
    model.to("cpu")
    torch.cuda.empty_cache()
    return {
        "sec": duur / stappen,
        "tok_s": betaald / duur,
        "antwoord_s": antwoord / duur,
        "padding": 1 - echt / max(betaald, 1),
        "cpu_frac": cpu_som / duur,
        "vram": piek,
        "warm": warm,
        "grafen": na - voor,
    }


def meet_eval(model, data, cfg, pad_id: int, hoe: str, batches) -> dict:
    """Piekgeheugen van één evaluatiepas.

    `evalueer()` in finetune.py vraagt de logits op en doet daarna zelf een
    cross-entropy op een fp32-kopie daarvan. Dat is precies wat `_verlies`
    vermijdt. Hier meten we wat die keuze kost, want zolang de eval de hoogste
    piek zet, bepaalt de eval hoe hoog --micro-tokens mag.
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = model.to("cuda")
    model.eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16)
    t0 = time.perf_counter()
    with torch.no_grad():
        for b in batches:
            x, y, _ = ft.naar_tensor(data, b, pad_id, "cuda", cfg.bucket)
            with autocast:
                if hoe == "nu":
                    logits = model(x)["logits"]
                    torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)).float(), y.reshape(-1),
                        ignore_index=ft.NEGEER, reduction="none")
                else:
                    model(x, labels=y)["loss"]
    torch.cuda.synchronize()
    duur = time.perf_counter() - t0
    piek = torch.cuda.max_memory_allocated() / 1e9
    model.train()
    model.to("cpu")
    torch.cuda.empty_cache()
    return {"sec": duur, "vram": piek}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="runs/boterham-lite-v2/beste.pt")
    p.add_argument("--data", default=ft.FinetuneConfig.data)
    p.add_argument("--tokenbudgetten", default="2048,3072,4096")
    p.add_argument("--grad-accum", type=int, default=8,
                   help="lager dan de echte run, want we meten per stap")
    p.add_argument("--compile", action="store_true",
                   help="ook een meting met torch.compile(dynamic=True)")
    p.add_argument("--alleen-compile", action="store_true",
                   help="sla de eager-meting over, scheelt tijd bij grote budgetten")
    p.add_argument("--max-micro-batch", type=int,
                   default=ft.FinetuneConfig.max_micro_batch,
                   help="plafond op het aantal rijen; bij korte voorbeelden is "
                        "dat en niet het tokenbudget de bindende beperking")
    p.add_argument("--stappen", type=int, default=3)
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("Geen CUDA, dan valt er niets te meten.")
    totaal = torch.cuda.get_device_properties(0).total_memory / 1e9
    vrij = torch.cuda.mem_get_info()[0] / 1e9
    print(f"\n{torch.cuda.get_device_name(0)} | {totaal:.1f} GB, nu {vrij:.1f} GB vrij "
          f"| torch {torch.__version__}")
    if vrij < 0.8 * totaal:
        print("  LET OP: er draait nog iets op deze GPU, de getallen zijn te laag.")

    model = bouw_model(a.checkpoint)
    tok = Tokenizer.from_file(str(ft.TOKENIZER))
    pad_id = tok.token_to_id("<pad>") or 0
    data = ft.laad_data(pathlib.Path(a.data), tok, ft.FinetuneConfig.max_len)
    print(f"  voorbeelden: {len(data):,} | mediane lengte "
          f"{int(np.median(data.lengtes))} tokens | antwoord "
          f"{100 * data.antwoordtokens.sum() / data.lengtes.sum():.1f}% daarvan\n")

    print(f"{'budget':>7} {'compile':>8} {'sec/stap':>9} {'tok/s':>9} {'antw/s':>8} "
          f"{'padding':>8} {'CPU':>6} {'VRAM':>7}")
    print("-" * 74)

    for budget in [int(v) for v in a.tokenbudgetten.split(",")]:
        varianten = [True] if a.alleen_compile else ([False, True] if a.compile else [False])
        for compileren in varianten:
            cfg = ft.FinetuneConfig(micro_tokens=budget, grad_accum=a.grad_accum,
                                    max_micro_batch=a.max_micro_batch)
            try:
                r = meet(model, data, cfg, pad_id, compileren, a.stappen)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" not in str(e).lower():
                    raise
                print(f"{budget:>7} {str(compileren):>8}   past niet")
                torch.cuda.empty_cache()
                break
            vlag = ""
            if r["vram"] > 0.92 * totaal:
                vlag = "  <- tegen de grens, wijkt uit naar systeem-RAM"
            elif r["grafen"]:
                vlag = f"  <- {r['grafen']} nieuwe grafen ná het warmdraaien"
            print(f"{budget:>7} {str(compileren):>8} {r['sec']:>9.2f} {r['tok_s']:>9,.0f} "
                  f"{r['antwoord_s']:>8,.0f} {r['padding']:>7.1%} {r['cpu_frac']:>5.0%} "
                  f"{r['vram']:>6.2f}G{vlag}")
            if compileren:
                print(f"{'':>7} {'':>8} warmdraaien plus compileren: {r['warm']:.0f}s")

    # De evaluatiepas, met en zonder de fp32-kopie van de logits.
    cfg = ft.FinetuneConfig(grad_accum=a.grad_accum)
    eb = ft.maak_batches(data, cfg, np.random.default_rng(1))[:20]
    print(f"\n{'evaluatie':>22} {'sec':>7} {'VRAM':>8}")
    print("-" * 40)
    for hoe, uitleg in [("nu", "zoals nu (fp32-logits)"), ("fused", "via model(labels=)")]:
        r = meet_eval(model, data, cfg, pad_id, hoe, eb)
        print(f"{uitleg:>22} {r['sec']:>7.2f} {r['vram']:>7.2f}G")


if __name__ == "__main__":
    main()
