"""Hoe goed voorspelt het model tokens voorbij zijn getrainde contextlengte?

Boterham is voorgetraind en gefinetuned op 2.048 tokens. Deze meting legt de
loss per positieblok naast elkaar op lange documenten, met en zonder
RoPE-schaling, om te zien of een langer venster zonder extra training
bruikbaar is of dat het eerst getraind moet worden. Stijgt de loss na positie
2.048 sterk, dan kijkt het model daar niet goed meer terug.

    py scripts/meet_context.py --model export/boterham-0.5B-r3 --lengte 4096
"""
from __future__ import annotations

import argparse
import gzip
import json
import math

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def lange_documenten(tok, lengte: int, n: int) -> list[list[int]]:
    uit = []
    for bron in ("wikipedia", "kamerstukken"):
        with gzip.open(f"data/corpus/{bron}.jsonl.gz", "rt", encoding="utf-8") as f:
            for i, regel in enumerate(f):
                if i % 7:
                    continue
                t = json.loads(regel)["text"]
                if len(t) < lengte * 5:
                    continue
                ids = tok(t).input_ids
                if len(ids) >= lengte:
                    uit.append(ids[:lengte])
                if len(uit) >= n * (1 if bron == "wikipedia" else 2):
                    break
    return uit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--lengte", type=int, default=4096)
    p.add_argument("--n", type=int, default=12)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    docs = lange_documenten(tok, args.lengte, args.n)
    print(f"{len(docs)} documenten van {args.lengte} tokens")
    blok = 512
    for naam, schaal in (("geen schaling", None),
                         ("lineair", {"rope_type": "linear", "factor": args.lengte / 2048}),
                         ("dynamisch NTK", {"rope_type": "dynamic", "factor": args.lengte / 2048})):
        cfg = AutoConfig.from_pretrained(args.model)
        rp = dict(getattr(cfg, "rope_parameters", None) or {"rope_type": "default",
                                                             "rope_theta": cfg.rope_theta})
        if schaal:
            rp.update(schaal)
            rp["original_max_position_embeddings"] = 2048
        cfg.rope_parameters = rp
        # Dynamisch NTK in transformers schaalt pas als de invoer langer is dan
        # `max_position_embeddings`. Op 08-11-2026 stond die hier ook op 4.096
        # en gaf "dynamisch" tot op de derde decimaal dezelfde loss als geen
        # schaling: er was niets geschaald. Voor die variant blijft hij 2.048.
        cfg.max_position_embeddings = 2048 if schaal and schaal["rope_type"] == "dynamic" else args.lengte
        model = AutoModelForCausalLM.from_pretrained(
            args.model, config=cfg, dtype=torch.bfloat16).cuda().eval()
        som = torch.zeros(args.lengte // blok)
        for ids in docs:
            x = torch.tensor([ids], device="cuda")
            with torch.inference_mode():
                logits = model(x).logits.float()
            nll = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="none").cpu()
            nll = torch.cat([nll, nll[-1:]])
            som += nll.view(-1, blok).mean(1)
        gem = som / len(docs)
        print(f"{naam:<15}" + " ".join(f"{b * blok:>5}:{v:.3f}" for b, v in enumerate(gem.tolist())))
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
