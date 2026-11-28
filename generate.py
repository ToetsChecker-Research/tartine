"""Tekst genereren met een getrainde Boterham.

Verschillen met de eerste versie:

  - KV-cache. De oude versie voerde bij elk nieuw token de hele reeks opnieuw
    door het model. Dat is kwadratisch in de lengte; met cache is het lineair.
  - top-k en top-p. Alleen temperatuur betekent dat het model bij elke stap uit
    de volledige 32.000 tokens mag trekken, inclusief de staart van onzin.
  - Stopt op </s>. De oude versie ratelde altijd tot max_new_tokens door.
  - Het contextvenster wordt bewaakt in plaats van stilzwijgend overschreden.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.prompt import (EINDE, knip_herhaling,  # noqa: E402
                        prompt as chatprompt, splits_denken)

ROOT = Path(__file__).resolve().parent


def laad(checkpoint: str, tokenizer_pad: str, device: str):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = BoterhamForCausalLM(BoterhamConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, Tokenizer.from_file(tokenizer_pad), ck


def genereer(model, tok, prompt: str, device: str, max_new_tokens=120,
             temperature=0.8, top_k=50, top_p=0.95, repetition_penalty=1.15,
             eos: str = "</s>") -> str:
    ids = tok.encode(prompt, add_special_tokens=False).ids
    ruimte = model.config.max_position_embeddings - max_new_tokens
    if len(ids) > ruimte:
        # Achterkant houden: het einde van de prompt is voor een LM het meest
        # relevant voor wat er nu moet komen.
        ids = ids[-ruimte:]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        uit = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature,
                             top_k=top_k, top_p=top_p,
                             repetition_penalty=repetition_penalty,
                             eos_token_id=tok.token_to_id(eos))
    # skip_special_tokens=False, want <|denken|> en <|einde_denken|> zijn
    # speciale tokens zodra de tokenizer opnieuw is gebouwd. Met de standaard
    # (True) verdwijnen ze uit de gedecodeerde tekst, en dan vindt
    # splits_denken() niets meer en lijkt het model nooit te denken. Dat gaat
    # stil fout: er komt gewoon een antwoord uit, alleen zonder de scheiding.
    tekst = tok.decode(uit[0, len(ids):].tolist(), skip_special_tokens=False)
    return knip_herhaling(tekst.split(EINDE)[0].replace("</s>", ""))


# Vragen die precies de drie taken uit de finetuning raken, plus een vraag
# waarvan het antwoord er niet in staat. Die laatste is de enige die telt voor
# het doel van dit project.
CHAT_PROEF = [
    "Vat de volgende tekst samen in een paar zinnen.\n\n"
    "De gemeente heeft in 2023 besloten het parkeerterrein aan de Havenweg te "
    "sluiten. Omwonenden hadden geklaagd over geluidsoverlast en over auto's die "
    "'s nachts in de wijk rondreden. Het college heeft toegezegd dat er binnen "
    "twee jaar een alternatieve parkeervoorziening komt aan de rand van het "
    "centrum, betaald uit het mobiliteitsfonds.",

    "Beantwoord de vraag uitsluitend op basis van de tekst. Staat het antwoord "
    "er niet in, antwoord dan precies: Ik weet dit niet.\n\n"
    "Tekst: De rechtbank heeft het beroep op 12 maart 2019 ongegrond verklaard "
    "en eiser veroordeeld in de proceskosten van 1.050 euro.\n\n"
    "Vraag: Welk bedrag aan proceskosten wordt genoemd?",

    "Beantwoord de vraag uitsluitend op basis van de tekst. Staat het antwoord "
    "er niet in, antwoord dan precies: Ik weet dit niet.\n\n"
    "Tekst: De rechtbank heeft het beroep op 12 maart 2019 ongegrond verklaard "
    "en eiser veroordeeld in de proceskosten van 1.050 euro.\n\n"
    "Vraag: Wie was de advocaat van eiser?",
]


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Genereren met Boterham")
    p.add_argument("--checkpoint", default="runs/boterham-lite/beste.pt")
    p.add_argument("--tokenizer", default=str(ROOT / "tokenizer" / "boterham.json"))
    p.add_argument("--prompt", default=None)
    p.add_argument("--tokens", type=int, default=256,
                   help="ruim genomen: de redenering tussen de denktokens "
                        "komt voor het antwoord en telt dus mee")
    p.add_argument("--temperatuur", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--chat", action="store_true",
                   help="behandel de prompt als vraag aan een gefinetuned model")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, ck = laad(a.checkpoint, a.tokenizer, device)
    sft = bool(ck.get("sft"))
    print(f"{model.num_parameters()/1e6:.0f}M params | stap {ck.get('stap',0):,} | "
          f"val-loss {ck.get('val_loss', float('nan')):.4f}"
          f"{' | gefinetuned' if sft else ''}\n")

    chat = a.chat or sft
    if not chat and sft:
        print("(dit checkpoint is gefinetuned; --chat staat daarom aan)\n")
    if chat and not sft:
        print("LET OP: dit checkpoint is niet gefinetuned. Het kent het "
              "vraag-antwoordformaat niet en schrijft door.\n")

    if a.prompt:
        prompts = [a.prompt]
    else:
        prompts = CHAT_PROEF if chat else [
            "Een boterham is",
            "De rechtbank overweegt dat",
            "De voorzitter: Ik geef het woord aan",
            "Nederland is een land dat",
        ]

    # Bij een vraag hoort een deterministisch antwoord: temperatuur 0 en geen
    # repetitiestraf, anders wijkt het model af van de exacte tekst uit de
    # context en dat is precies wat een extractieve taak fout rekent.
    #
    # Maar dat geldt alleen voor een gefinetuned model. Een basismodel kent het
    # vraag-antwoordformaat niet en heeft geen reden om te stoppen, en greedy
    # zonder straf loopt dan vast in een lus ("de IND de opdracht te geven om de
    # IND de opdracht te geven om ..."). Dat is geen tokenizerprobleem en geen
    # modelprobleem: het is deze knop. Dus hangt de keuze aan `sft` en niet aan
    # `chat`.
    streng = chat and sft
    temperatuur = (0.0 if (streng and a.temperatuur == p.get_default("temperatuur"))
                   else a.temperatuur)

    for prompt in prompts:
        volledig = f"<s>{chatprompt(prompt)}" if chat else prompt
        antwoord = genereer(model, tok, volledig, device, a.tokens, temperatuur,
                            a.top_k, a.top_p,
                            repetition_penalty=1.0 if streng else 1.15,
                            eos=EINDE if chat else "</s>")
        # De redenering apart tonen, en niet verstoppen. Bij een testgeneratie
        # is juist dát het interessante deel: een model dat het goede antwoord
        # geeft en een model dat het goede antwoord gokt zijn van buiten niet te
        # onderscheiden, en van binnen wel.
        gedachte, tekst = splits_denken(antwoord.strip())
        print(f"> {prompt}")
        if gedachte:
            for regel in gedachte.split("\n"):
                print(f"  | {regel}")
        print(f"  {tekst}\n")
