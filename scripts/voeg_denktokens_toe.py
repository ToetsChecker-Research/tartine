"""Maakt van `<|denken|>` en `<|einde_denken|>` echte tokens, zonder opnieuw te pretrainen.

Het probleem, gemeten 18-08-2026. Beide markeringen staan in `CHAT_TOKENS` in
`src/build_tokenizer.py`, maar de tokenizer die er ligt is gebouwd voordat ze
erbij kwamen. Gevolg:

    <|denken|>        -> ['Ġ', '<', '|', 'denken', '|', '>']     6 tokens
    <|einde_denken|>  -> ['Ġ', '<', '|', 'einde', '_', 'denken', '|', '>']  8 tokens

Dat kost niet alleen plek. Het model moet de markering *produceren* als een
reeks van zes exacte tokens die met een spatietoken begint, en één misstap
betekent dat `splits_denken()` niets meer vindt en de redenering als antwoord
naar de gebruiker gaat. Precies dat gebeurde: op de prompt "Wat is " kwam er
letterlijk `<|denken|>` als tekst uit.

De nette oplossing is de tokenizer opnieuw trainen, maar dat maakt elk
bestaand checkpoint waardeloos en kost achttien uur pretrainen. Dit script doet
het goedkope deel alvast: twee tokens erbij aan het eind van het vocabulaire,
en de embedding van het checkpoint twee rijen groter. De bestaande id's
verschuiven niet, dus `data/bin/` en elk ouder checkpoint blijven geldig.

    python scripts/voeg_denktokens_toe.py
    python scripts/voeg_denktokens_toe.py --checkpoint runs/boterham-lite-v2/beste.pt

De nieuwe rijen worden geïnitialiseerd op het gemiddelde van de bestaande
embeddings plus een beetje ruis. Nul zou ook kunnen, maar dan staat het token
buiten de wolk waar alle andere in liggen en duurt het langer voordat de
finetuning er iets zinnigs van maakt.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

NIEUW = ["<|denken|>", "<|einde_denken|>"]


def pas_tokenizer_aan(pad: Path) -> tuple[int, int]:
    """Voegt de tokens toe. Geeft (oude grootte, nieuwe grootte)."""
    tok = Tokenizer.from_file(str(pad))
    oud = tok.get_vocab_size()
    ontbreekt = [t for t in NIEUW if tok.token_to_id(t) is None]
    if not ontbreekt:
        print(f"  {pad.name}: de tokens staan er al in ({oud} tokens)")
        return oud, oud

    rug = pad.with_suffix(".voor-denktokens.json")
    if not rug.exists():
        shutil.copy2(pad, rug)
        print(f"  reservekopie: {rug.name}")

    # add_special_tokens en niet add_tokens: alleen dan slaat de pre-tokenizer
    # ze over en blijft de markering één token in plaats van dat hij alsnog
    # door de byte-level splitter gaat.
    tok.add_special_tokens(ontbreekt)
    tok.save(str(pad))
    nieuw = Tokenizer.from_file(str(pad)).get_vocab_size()
    print(f"  {pad.name}: {oud} -> {nieuw} tokens, toegevoegd {ontbreekt}")
    return oud, nieuw


def pas_checkpoint_aan(pad: Path, nieuw: int, uit: Path | None) -> Path:
    from src.model import BoterhamConfig, BoterhamForCausalLM

    ck = torch.load(pad, map_location="cpu", weights_only=False)
    conf = dict(ck["model_config"])
    oud = conf["vocab_size"]
    if oud >= nieuw:
        print(f"  {pad.name}: vocab is al {oud}, niets te doen")
        return pad

    gewichten = ck["model"]
    embed = gewichten["embed_tokens.weight"]
    gemiddelde = embed.mean(dim=0, keepdim=True)
    ruis = torch.randn(nieuw - oud, embed.size(1)) * embed.std().item() * 0.1
    gewichten["embed_tokens.weight"] = torch.cat(
        [embed, gemiddelde.repeat(nieuw - oud, 1) + ruis], dim=0)
    # Bij losse gewichten moet de kop mee; bij gebonden gewichten wijst hij naar
    # dezelfde tensor en zou een tweede rij toevoegen hem juist stukmaken.
    if not conf.get("tie_word_embeddings", True) and "lm_head.weight" in gewichten:
        kop = gewichten["lm_head.weight"]
        gewichten["lm_head.weight"] = torch.cat(
            [kop, kop.mean(dim=0, keepdim=True).repeat(nieuw - oud, 1)], dim=0)
    elif "lm_head.weight" in gewichten:
        gewichten["lm_head.weight"] = gewichten["embed_tokens.weight"]

    conf["vocab_size"] = nieuw
    ck["model_config"] = conf

    # Laden om te bewijzen dat het klopt: een checkpoint dat niet laadt is een
    # fout die je pas drie uur later ziet.
    model = BoterhamForCausalLM(BoterhamConfig(**conf))
    model.load_state_dict(gewichten)
    print(f"  {pad.name}: vocab {oud} -> {nieuw}, "
          f"{model.num_parameters()/1e6:.1f}M params, laadt")

    uit = uit or pad.with_name(pad.stem + "-denktokens.pt")
    torch.save(ck, uit)
    print(f"  opgeslagen: {uit}")
    return uit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "boterham.json"))
    p.add_argument("--checkpoint", default=str(ROOT / "runs" / "boterham-lite-v2" / "beste.pt"))
    p.add_argument("--uit", default=None)
    a = p.parse_args()

    print("Denktokens toevoegen")
    _, nieuw = pas_tokenizer_aan(Path(a.tokenizer))

    ck = Path(a.checkpoint)
    if not ck.exists():
        raise SystemExit(f"  {ck} bestaat niet")
    doel = pas_checkpoint_aan(ck, nieuw, Path(a.uit) if a.uit else None)

    tok = Tokenizer.from_file(a.tokenizer)
    for t in NIEUW:
        n = len(tok.encode(t, add_special_tokens=False).ids)
        print(f"  {t:<18} id={tok.token_to_id(t)}  tokens={n}")
    print(f"\n  Finetunen met:\n    python finetune.py --checkpoint {doel} ...")
