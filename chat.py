"""Interactief chatten met de lokale Hugging Face-export van Boterham.

Het gesprek wordt onthouden: eerdere vragen en antwoorden gaan mee in de
prompt, zodat doorvragen werkt ("En de hoofdstad van Friesland?"). Past het
gesprek niet meer in het venster van 2.048 tokens, dan vallen de oudste
beurten eraf; het systeembericht blijft altijd staan. `/nieuw` begint opnieuw.

De herhaalstraf (standaard 1,15) remt de lussen waarin een klein model bij
greedy decoding vastloopt ("Pak een goed glas, want ..."). Bij het meten met
EuroEval staat hij uit; dit is alleen de chatstand.

    py chat.py --model export/boterham-0.5B-r4
    py chat.py --model export/boterham-0.5B-r4 --systeem "Antwoord in het Engels."
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def eindantwoord(tekst: str) -> tuple[str, str]:
    """Geeft (verborgen redenering, zichtbaar antwoord) terug."""
    tekst = tekst.split("<|einde|>", 1)[0].strip()
    if "<|einde_denken|>" not in tekst:
        return "", tekst.replace("<|denken|>", "").strip()
    denken, antwoord = tekst.split("<|einde_denken|>", 1)
    return denken.replace("<|denken|>", "").strip(), antwoord.strip()


def main() -> None:
    p = argparse.ArgumentParser(description="Chat lokaal met Boterham")
    p.add_argument("--model", default="export/boterham-0.5B-r4")
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--temperatuur", type=float, default=0.0)
    p.add_argument("--herhaalstraf", type=float, default=1.15)
    p.add_argument("--systeem", default=None, help="systeembericht voor het hele gesprek")
    p.add_argument("--los", action="store_true", help="elke vraag los, zonder geheugen")
    p.add_argument("--toon-denken", action="store_true")
    args = p.parse_args()

    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if apparaat == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=dtype
    ).to(apparaat).eval()
    venster = model.config.max_position_embeddings

    print(f"Boterham draait op {apparaat}. /nieuw begint een nieuw gesprek, /stop sluit af.\n")
    gesprek: list[dict] = []
    while True:
        try:
            vraag = input("Jij> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not vraag:
            continue
        if vraag.lower() in {"/stop", "/quit", "/exit"}:
            break
        if vraag.lower() == "/nieuw":
            gesprek = []
            print("(nieuw gesprek)\n")
            continue

        if args.los:
            gesprek = []
        gesprek.append({"role": "user", "content": vraag})
        kop = [{"role": "system", "content": args.systeem}] if args.systeem else []
        # Oudste beurten eraf tot prompt plus een redelijk antwoord past.
        while True:
            prompt = tok.apply_chat_template(kop + gesprek, tokenize=False, add_generation_prompt=True)
            invoer = tok(prompt, return_tensors="pt").to(apparaat)
            n = invoer.input_ids.shape[1]
            if n + min(args.max_tokens, 256) <= venster or len(gesprek) <= 1:
                break
            gesprek = gesprek[2:]
        ruimte = venster - n
        if ruimte < 32:
            print("Boterham> Deze vraag is te lang voor het venster van "
                  f"{venster} tokens ({n} tokens).\n")
            gesprek.pop()
            continue

        kwargs = {
            "max_new_tokens": min(args.max_tokens, ruimte),
            "do_sample": args.temperatuur > 0,
            "repetition_penalty": args.herhaalstraf,
            "eos_token_id": tok.eos_token_id,
            "pad_token_id": tok.pad_token_id,
        }
        if args.temperatuur > 0:
            kwargs["temperature"] = args.temperatuur

        with torch.inference_mode():
            uitvoer = model.generate(**invoer, **kwargs)
        nieuw = uitvoer[0, n:]
        rauw = tok.decode(nieuw, skip_special_tokens=False)
        denken, antwoord = eindantwoord(rauw)
        if args.toon_denken and denken:
            print(f"Denken> {denken}")
        afgekapt = tok.eos_token_id not in nieuw.tolist()
        print(f"Boterham> {antwoord}" + ("  [afgekapt op de tokengrens]" if afgekapt else "") + "\n")
        gesprek.append({"role": "assistant", "content": antwoord})


if __name__ == "__main__":
    main()
