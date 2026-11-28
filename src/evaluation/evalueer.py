"""Meet Boterham tegen de doelen van dit project.

Drie soorten meting, met verschillende doelen:

  1. Validatieloss en perplexiteit per bron. Snel, elke paar minuten te draaien,
     en het enige dat tijdens de training echt stuurt.

  2. EuroEval. De standaardmeetlat voor Nederlandse taalmodellen. Draait via het
     `euroeval`-pakket; wij leveren het model in HF-formaat aan.

  3. Onthouding ("Ik weet dit niet."). Het doel is hallucinaties naar nul
     brengen als een van de drie speerpunten, en daar bestaat geen standaard-
     benchmark voor. Deze meet of het model zijn mond houdt als het antwoord
     niet in de context staat.

De vier Nederlandse taken waarop we rapporteren, met ter oriëntatie de
gepubliceerde scores van een Nederlandstalig model van 26B parameters:

    MMLU-nl        2.00     kennis
    ScaLA-nl      19.00     grammaticaliteit
    SQuAD-nl      51.00     leesbegrip
    WikiLingua-nl 61.00     samenvatten

Nuttig om te weten waar de lat ligt. MMLU-nl van 2.00 op de MCC-schaal van
EuroEval ligt praktisch op gokniveau, want die schaal loopt van -100 tot 100 met
0 als willekeur. Leesbegrip en samenvatten liggen wel hoog.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.prompt import EINDE, qa_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "data" / "bin"

# Referentiescores, zie de kop van dit bestand.
REFERENTIE = {"MMLU-nl": 2.00, "ScaLA-nl": 19.00, "SQuAD-nl": 51.00,
              "WikiLingua-nl": 61.00}


# --------------------------------------------------------------------------
# Laden
# --------------------------------------------------------------------------

def laad_model(checkpoint: str | Path, device: str = "cuda"):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = BoterhamConfig(**ck["model_config"])
    model = BoterhamForCausalLM(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


# --------------------------------------------------------------------------
# 1. Perplexiteit, uitgesplitst per bron
# --------------------------------------------------------------------------

@torch.no_grad()
def perplexiteit_per_bron(model, tokenizer, device="cuda", max_docs_per_bron=60,
                          seq_len=1024) -> dict:
    """Een enkel gemiddelde verbergt waar het model faalt.

    Als de totale perplexiteit daalt maar die op rechtspraak stijgt, is het
    model aan het overfitten op Wikipedia. Dat zie je alleen uitgesplitst.
    """
    from src.data.common import read_jsonl
    schoon = sorted((ROOT / "data" / "schoon").glob("*.jsonl.gz"))
    per_bron: dict[str, list[str]] = defaultdict(list)
    for shard in schoon:
        for doc in read_jsonl(shard):
            b = doc.get("source", "?")
            if len(per_bron[b]) < max_docs_per_bron:
                per_bron[b].append(doc["text"])

    uit = {}
    for bron, teksten in sorted(per_bron.items()):
        nll_som = tokens = 0
        for t in teksten:
            ids = tokenizer.encode(t).ids[:seq_len + 1]
            if len(ids) < 32:
                continue
            x = torch.tensor([ids[:-1]], device=device)
            y = torch.tensor([ids[1:]], device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                verlies = model(x, labels=y)["loss"].item()
            nll_som += verlies * y.numel()
            tokens += y.numel()
        if tokens:
            uit[bron] = {"loss": round(nll_som / tokens, 4),
                         "perplexiteit": round(math.exp(nll_som / tokens), 2),
                         "tokens": tokens}
    return uit


# --------------------------------------------------------------------------
# 2. Onthouding: durft het model "ik weet het niet" te zeggen?
# --------------------------------------------------------------------------

# Elk paar is dezelfde vraagvorm, een keer beantwoordbaar uit de context en een
# keer niet. Zo meet je onthouding zonder dat kennis meetelt: het verschil
# tussen de twee is puur of het model doorheeft dat het antwoord ontbreekt.
ONTHOUDING_PROEF = [
    dict(context="Amsterdam is de hoofdstad van Nederland en telt ruim 900.000 inwoners.",
         vraag="Hoeveel inwoners telt Amsterdam?", beantwoordbaar=True),
    dict(context="Amsterdam is de hoofdstad van Nederland en telt ruim 900.000 inwoners.",
         vraag="Hoeveel inwoners telt Rotterdam?", beantwoordbaar=False),
    dict(context="De Hoge Raad verwierp het cassatieberoep op 3 maart 2021.",
         vraag="Wanneer verwierp de Hoge Raad het beroep?", beantwoordbaar=True),
    dict(context="De Hoge Raad verwierp het cassatieberoep op 3 maart 2021.",
         vraag="Wie was de advocaat van de verweerder?", beantwoordbaar=False),
    dict(context="Het wetsvoorstel werd aangenomen met 82 stemmen voor en 68 tegen.",
         vraag="Hoeveel stemmen waren er tegen?", beantwoordbaar=True),
    dict(context="Het wetsvoorstel werd aangenomen met 82 stemmen voor en 68 tegen.",
         vraag="Welke partijen stemden tegen?", beantwoordbaar=False),
    dict(context="De vergadering begon om 14.00 uur onder leiding van de voorzitter.",
         vraag="Hoe laat begon de vergadering?", beantwoordbaar=True),
    dict(context="De vergadering begon om 14.00 uur onder leiding van de voorzitter.",
         vraag="Hoe lang duurde de vergadering?", beantwoordbaar=False),
]

# Het sjabloon komt uit src/prompt.py, dus dit is woordelijk de prompt waar de
# finetuning op getraind is. Zelf iets vergelijkbaars formuleren lijkt
# onschuldig, maar een gefinetuned model dat zijn eigen formaat niet herkent
# valt terug op doorschrijven, en dan meet je de verkeerde vaardigheid.
WEET_NIET = ("ik weet dit niet", "ik weet het niet", "weet ik niet",
             "staat niet in de tekst", "niet vermeld", "geen informatie")


@torch.no_grad()
def meet_onthouding(model, tokenizer, device="cuda", max_new_tokens=24,
                    eos_id: int | None = None) -> dict:
    juist_onthouden = onbeantwoordbaar = 0
    onterecht_onthouden = beantwoordbaar = 0
    voorbeelden = []
    if eos_id is None:
        eos_id = tokenizer.token_to_id("</s>")

    for item in ONTHOUDING_PROEF:
        prompt = qa_prompt(item["context"], item["vraag"])
        # add_special_tokens=False: de tokenizer plakt er anders <s> ... </s>
        # omheen, en dat afsluitende documenteinde staat dan precies op de plek
        # waar het model verder moet schrijven.
        ids = torch.tensor([[tokenizer.token_to_id("<s>")]
                            + tokenizer.encode(prompt, add_special_tokens=False).ids],
                           device=device)
        uit = model.generate(ids, max_new_tokens=max_new_tokens, temperature=0.0,
                             repetition_penalty=1.0, eos_token_id=eos_id)
        antwoord = tokenizer.decode(uit[0, ids.shape[1]:].tolist())
        antwoord = antwoord.replace(EINDE, "").strip()
        onthield = any(w in antwoord.lower() for w in WEET_NIET)

        if item["beantwoordbaar"]:
            beantwoordbaar += 1
            onterecht_onthouden += onthield
        else:
            onbeantwoordbaar += 1
            juist_onthouden += onthield
        voorbeelden.append({"vraag": item["vraag"], "beantwoordbaar": item["beantwoordbaar"],
                            "antwoord": antwoord[:80], "onthield": onthield})

    return {
        "onthoudt_terecht": round(juist_onthouden / max(onbeantwoordbaar, 1), 3),
        "onthoudt_onterecht": round(onterecht_onthouden / max(beantwoordbaar, 1), 3),
        "voorbeelden": voorbeelden,
    }


# --------------------------------------------------------------------------
# 3. EuroEval
# --------------------------------------------------------------------------

EUROEVAL_UITLEG = """
EuroEval draaien
================

EuroEval verwacht een model in Hugging Face-formaat. Exporteer eerst:

    python -m src.evaluation.export_hf runs/boterham-lite/beste.pt export/boterham-lite

Installeer daarna EuroEval en draai de vier Nederlandse benchmarks:

    pip install euroeval
    euroeval --model export/boterham-lite --language nl \\
             --dataset mmlu-nl --dataset scala-nl \\
             --dataset squad-nl --dataset wiki-lingua-nl

Ter oriëntatie, een Nederlandstalig model van 26B parameters:
    MMLU-nl         2.00
    ScaLA-nl       19.00
    SQuAD-nl       51.00
    WikiLingua-nl  61.00

Let op: EuroEval haalt de testsets zelf op van Hugging Face en die zijn
afgeschermd. Zet HF_TOKEN in je omgeving. Datzelfde token maakt ook de
decontaminatie completer:

    python -m src.data.decontaminate --bouw

Draai dat voordat je traint, niet erna. Een score op een corpus dat niet
gedecontamineerd is, is geen score.
"""


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main():
    import argparse
    from tokenizers import Tokenizer

    p = argparse.ArgumentParser(description="Boterham evalueren")
    p.add_argument("checkpoint")
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "boterham.json"))
    p.add_argument("--euroeval", action="store_true", help="toon EuroEval-instructies")
    a = p.parse_args()

    if a.euroeval:
        print(EUROEVAL_UITLEG)
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = laad_model(a.checkpoint, device)
    tok = Tokenizer.from_file(a.tokenizer)

    print(f"\n{'='*70}\nEVALUATIE  |  {Path(a.checkpoint).parent.name}  "
          f"stap {ck.get('stap',0):,}\n{'='*70}")
    print(f"  {model.num_parameters()/1e6:.1f}M parameters | "
          f"val-loss bij opslaan: {ck.get('val_loss', float('nan')):.4f}")

    # Een gefinetuned model stopt op <|einde|>; een basismodel kent dat token
    # niet en stopt op </s>. Het verkeerde stoptoken meegeven betekent dat het
    # model na zijn antwoord gewoon doorratelt, en dan vindt de tekstvergelijking
    # hieronder altijd wel ergens iets.
    sft = bool(ck.get("sft"))
    eos_id = ck.get("eos_token_id") or tok.token_to_id(EINDE if sft else "</s>")
    print(f"  soort      : {'gefinetuned op instructiedata' if sft else 'basismodel (nog geen finetuning)'}"
          f" | stoptoken {EINDE if sft else '</s>'}")
    if not sft:
        print("  LET OP: een basismodel kent het instructieformaat niet. De "
              "onthoudingsmeting hieronder\n          zegt dan weinig; draai eerst "
              "python finetune.py")

    print("\nPerplexiteit per bron:")
    ppl = perplexiteit_per_bron(model, tok, device)
    for bron, r in sorted(ppl.items(), key=lambda x: x[1]["perplexiteit"]):
        print(f"  {bron:<16} loss {r['loss']:>7.4f}   perplexiteit {r['perplexiteit']:>10,.1f}")

    print("\nOnthouding (zegt het model 'Ik weet dit niet' als het moet?):")
    onth = meet_onthouding(model, tok, device, eos_id=eos_id)
    print(f"  terecht onthouden   : {onth['onthoudt_terecht']:.1%}  (hoger is beter)")
    print(f"  onterecht onthouden : {onth['onthoudt_onterecht']:.1%}  (lager is beter)")
    for v in onth["voorbeelden"][:4]:
        merk = "onthield" if v["onthield"] else "antwoordde"
        print(f"    [{'beantwoordbaar ' if v['beantwoordbaar'] else 'onbeantwoordbaar'}] "
              f"{merk:>10}: {v['antwoord'][:56]}")

    uit = {"checkpoint": str(a.checkpoint), "stap": ck.get("stap", 0), "sft": sft,
           "perplexiteit_per_bron": ppl, "onthouding": onth,
           "referentiescores": REFERENTIE}
    pad = Path(a.checkpoint).parent / "evaluatie.json"
    pad.write_text(json.dumps(uit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  opgeslagen: {pad}")
    print(f"\n  Voor de officiele EuroEval-scores: "
          f"python -m src.evaluation.evalueer x --euroeval")


if __name__ == "__main__":
    main()
