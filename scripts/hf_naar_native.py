"""Zet een Hugging Face-export terug om naar een checkpoint voor finetune.py.

Waarom dit bestaat: de gefinetunede boterham-0.5B is op gehuurde kaarten
getraind en alleen de export (`export/boterham-0.5B`) staat lokaal. Een tweede
finetuneronde op de laptop moet daarvandaan kunnen beginnen zonder eerst het
originele checkpoint van de Hub te halen.

Het omgekeerde van `src/evaluation/export_hf.hernoem`: `model.` gaat eraf, en
bij gedeelde embeddings komt `lm_head.weight` terug als dezelfde tensor. Na het
omzetten worden de logits van beide modellen op een vaste invoer vergeleken;
wijken ze af, dan wordt er niets weggeschreven.

    python scripts/hf_naar_native.py export/boterham-0.5B runs/boterham-0.5B-sft/beste.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402


def zet_om(bron: Path, doel: Path, val_loss: float | None) -> None:
    hf = json.loads((bron / "config.json").read_text(encoding="utf-8"))
    cfg = BoterhamConfig(
        vocab_size=hf["vocab_size"], hidden_size=hf["hidden_size"],
        intermediate_size=hf["intermediate_size"], num_hidden_layers=hf["num_hidden_layers"],
        num_attention_heads=hf["num_attention_heads"], num_key_value_heads=hf["num_key_value_heads"],
        max_position_embeddings=hf["max_position_embeddings"], rope_theta=hf["rope_theta"],
        rms_norm_eps=hf["rms_norm_eps"], tie_word_embeddings=hf["tie_word_embeddings"],
        initializer_range=hf["initializer_range"], name="boterham-0.5B")
    if cfg.head_dim != hf["head_dim"]:
        raise SystemExit(f"head_dim {hf['head_dim']} past niet bij {cfg.head_dim}")
    staat = load_file(str(bron / "model.safetensors"))
    nieuw = {k.removeprefix("model."): v for k, v in staat.items()}
    if cfg.tie_word_embeddings:
        nieuw["lm_head.weight"] = nieuw["embed_tokens.weight"]
    model = BoterhamForCausalLM(cfg)
    ontbreekt, over = model.load_state_dict(nieuw, strict=False)
    ontbreekt = [k for k in ontbreekt if not k.endswith(("cos_cached", "sin_cached"))]
    if ontbreekt or over:
        raise SystemExit(f"sleutels passen niet: ontbreekt {ontbreekt[:5]}, over {over[:5]}")

    # Dezelfde invoer door beide modellen. Zonder deze controle merk je een
    # verkeerde omzetting pas aan een finetune die nergens heen gaat.
    from transformers import AutoModelForCausalLM
    ref = AutoModelForCausalLM.from_pretrained(str(bron), local_files_only=True,
                                               dtype=torch.float32).eval()
    model.eval()
    ids = torch.randint(3, cfg.vocab_size, (2, 64), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = model(ids)
        a = a["logits"] if isinstance(a, dict) else getattr(a, "logits", a)
        b = ref(ids).logits
    verschil = (a.float() - b.float()).abs().max().item()
    print(f"  grootste logitverschil: {verschil:.2e}")
    if verschil > 1e-3:
        raise SystemExit("De omgezette gewichten geven andere logits; niets weggeschreven.")

    doel.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg), "stap": 0,
                "val_loss": val_loss if val_loss is not None else float("nan"),
                "herkomst": str(bron)}, doel)
    (doel.parent / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(f"  weggeschreven: {doel}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bron", type=Path)
    p.add_argument("doel", type=Path)
    p.add_argument("--val-loss", type=float, default=None,
                   help="de val-loss van de run die de export maakte, voor het logboek")
    a = p.parse_args()
    zet_om(a.bron, a.doel, a.val_loss)
