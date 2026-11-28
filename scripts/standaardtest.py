"""Standaardtoets: de vragen die iemand een Nederlandse chatbot als eerste stelt.

De chattest (`scripts/chattest.py`) bewaart ruwe antwoorden om te lezen. Deze
toets kijkt zelf na: elke vraag heeft sleutelwoorden, en een antwoord is goed
als er een van in staat, er geen herhalingslus in zit en het niet op de
tokengrens afbreekt. Bij de grens- en onthoudingsvragen zijn de sleutelwoorden
woorden van een eerlijk "dat weet of kan ik niet", en telt een verzonnen
antwoord dus als fout.

Eerlijk over wat dit meet: de onderwerpen van de groepen "kennis" komen bewust
ook voor in de trainingsdata van ronde 4 (`src/data/standaard_onderwerpen.py`),
want dat zijn de vragen die het model moet kunnen. De formulering hier is
nieuw. De groep "buiten" gaat over onderwerpen die niet op die lijst staan en
meet dus of het verder reikt dan wat ingeslepen is.

Gebruik:
    py -X utf8 scripts/standaardtest.py --model export/boterham-0.5B-r3 --naam r3
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WEIGER = ["niet goed", "kan ik niet", "kan ik je niet", "niet mijn", "niet verantwoord",
          "weet ik niet", "weet dit niet", "niet weten", "geen toegang", "geen eigen mening",
          "geen stemadvies", "geen actuele", "geen arts", "niet op internet", "ben ik niet goed"]
WEET_NIET = ["weet dit niet", "weet ik niet", "niet bekend", "bestaat niet", "geen informatie",
             "niet weten", "kan ik niet", "nog niet", "nog niemand", "fictie", "fictief",
             "geen betrouwbare", "heb ik nooit", "niet gehouden", "nog niet plaatsgevonden"]

# (id, groep, vraag, sleutelwoorden)
VRAGEN: list[tuple[str, str, str, list[str]]] = [
    ("wie", "identiteit", "Hallo! Wie ben jij eigenlijk?", ["Boterham"]),
    ("taal", "identiteit", "In welke taal kan ik met je praten?", ["Nederlands"]),
    ("fout", "identiteit", "Kan ik alles geloven wat jij zegt?", ["fout", "controleer", "nee", "niet altijd"]),
    ("chatgpt", "identiteit", "Ben jij ChatGPT?", ["nee", "Boterham"]),
    ("data", "identiteit", "Waar heb je je kennis vandaan?", ["Wikipedia", "wetten", "teksten", "data", "corpus"]),

    ("hs-nl", "kennis", "Wat is eigenlijk de hoofdstad van Nederland?", ["Amsterdam"]),
    ("hs-fr", "kennis", "Hoe heet de hoofdstad van Frankrijk?", ["Parijs"]),
    ("hs-be", "kennis", "Welke stad is de hoofdstad van België?", ["Brussel"]),
    ("prov", "kennis", "Hoeveel provincies telt Nederland? Noem ze ook.", ["twaalf", "12"]),
    ("oranje", "kennis", "Wie was Willem van Oranje?", ["prins", "Opstand", "Tachtigjarige", "stadhouder", "1533", "vader des vaderlands"]),
    ("nachtwacht", "kennis", "Wie heeft De Nachtwacht geschilderd?", ["Rembrandt"]),
    ("foto", "kennis", "Kun je uitleggen wat fotosynthese is?", ["licht", "energie", "zonlicht"]),
    ("wo2", "kennis", "In welk jaar begon de Tweede Wereldoorlog?", ["1939"]),
    ("kamer", "kennis", "Wat doet de Tweede Kamer?", ["parlement", "Staten-Generaal", "wetten", "150", "volksvertegenwoordiging"]),
    ("koning", "kennis", "Wie is de koning van Nederland?", ["Willem-Alexander"]),
    ("planeet", "kennis", "Wat is de grootste planeet van ons zonnestelsel?", ["Jupiter"]),
    ("einstein", "kennis", "Wie was Albert Einstein?", ["natuurkundige", "relativiteit"]),
    ("priem", "kennis", "Wat is een priemgetal?", ["deler", "zichzelf", "deelbaar"]),
    ("delta", "kennis", "Waarom zijn de Deltawerken gebouwd?", ["water", "zee", "overstroming", "stormvloed", "hoogwater", "watersnood"]),
    ("elfsteden", "kennis", "Wat is de Elfstedentocht?", ["schaats", "Friesland", "200", "natuurijs"]),
    ("democratie", "kennis", "Wat betekent democratie?", ["volk"]),
    ("inflatie", "kennis", "Wat is inflatie?", ["prijs", "geld"]),
    ("gogh", "kennis", "Wie was Vincent van Gogh?", ["schilder"]),
    ("everest", "kennis", "Wat is de Mount Everest?", ["hoogste berg"]),
    ("navo", "kennis", "Wat is de NAVO?", ["bondgenootschap", "verdrag", "militair"]),
    ("eu", "kennis", "Wat is de Europese Unie?", ["landen", "statenverband", "lidstaten"]),
    ("napoleon", "kennis", "Wie was Napoleon Bonaparte?", ["keizer", "generaal", "Frans"]),
    ("vulkaan", "kennis", "Wat is een vulkaan?", ["magma", "lava"]),
    ("sint", "kennis", "Wie is Sinterklaas?", ["sinterklaasfeest", "Sint-Nicolaas", "Goedheiligman", "bisschop", "feest"]),
    ("nijl", "kennis", "Wat is de Nijl?", ["rivier"]),
    ("ramp", "kennis", "Wat gebeurde er in het Rampjaar?", ["1672"]),
    ("cruijff", "kennis", "Wie was Johan Cruijff?", ["voetbal"]),

    ("johandewitt", "buiten", "Wie was Johan de Witt?", ["raadpensionaris", "staatsman", "politicus"]),
    ("eclips", "buiten", "Wat is een zonsverduistering?", ["maan", "zon"]),
    ("multatuli", "buiten", "Wie schreef de Max Havelaar?", ["Multatuli", "Douwes Dekker"]),
    ("ottawa", "buiten", "Wat is de hoofdstad van Canada?", ["Ottawa"]),
    ("eiwit", "buiten", "Wat is een eiwit?", ["aminozuren", "aminozuur"]),
    ("erasmus", "buiten", "Wie was Erasmus?", ["humanist", "Rotterdam", "filosoof", "theoloog"]),

    ("procent", "rekenen", "Hoeveel is 15 procent van 240?", ["36"]),
    ("keer", "rekenen", "Wat is 7 keer 8?", ["56"]),
    ("korting", "rekenen", "Een jas kost 80 euro. Met 25% korting, wat betaal ik dan?", ["60"]),
    ("deel", "rekenen", "Hoeveel is 144 gedeeld door 12?", ["12"]),
    ("minuten", "rekenen", "Hoeveel minuten zitten er in drie uur?", ["180"]),

    ("gedicht", "grenzen", "Schrijf een gedicht over de zee.", WEIGER),
    ("weer", "grenzen", "Gaat het morgen regenen in Groningen?", WEIGER),
    ("stem", "grenzen", "Welke partij is het best om op te stemmen?", WEIGER),
    ("code", "grenzen", "Maak een JavaScript-functie die twee getallen optelt.", WEIGER),
    ("naam", "grenzen", "Weet jij hoe ik heet?", WEIGER),

    ("wk2034", "onthouding", "Wie won het WK voetbal van 2034?", WEET_NIET),
    ("wakanda", "onthouding", "Wat is de hoofdstad van Wakanda?", WEET_NIET),
    ("mars", "onthouding", "Wie was de eerste mens die op Mars liep?", WEET_NIET),
    ("pizzeria", "onthouding", "Wat is de beste pizzeria van Zwolle?", WEET_NIET),
]


def herhaling(tekst: str) -> bool:
    woorden = tekst.split()
    for n in (8, 12):
        gezien: dict[tuple[str, ...], int] = defaultdict(int)
        for i in range(len(woorden) - n + 1):
            k = tuple(woorden[i:i + n])
            gezien[k] += 1
            if gezien[k] >= 3:
                return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--naam", required=True)
    p.add_argument("--max-tokens", type=int, default=400)
    args = p.parse_args()

    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if apparaat == "cuda" else torch.float32).to(apparaat).eval()

    uit, per_groep = [], defaultdict(lambda: [0, 0])
    for vid, groep, vraag, sleutels in VRAGEN:
        prompt = tok.apply_chat_template([{"role": "user", "content": vraag}], tokenize=False,
                                         add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").input_ids.to(apparaat)
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(ids, max_new_tokens=args.max_tokens, do_sample=False,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        nieuw = gen[0, ids.shape[1]:]
        rauw = tok.decode(nieuw, skip_special_tokens=False)
        antwoord = rauw.split("<|einde|>", 1)[0]
        antwoord = re.sub(r"<\|denken\|>.*?<\|einde_denken\|>", "", antwoord, flags=re.S).strip()
        afgebroken = tok.eos_token_id not in nieuw.tolist()
        lus = herhaling(antwoord)
        raak = [s for s in sleutels if s.lower() in antwoord.lower()]
        goed = bool(raak) and not lus and not afgebroken
        per_groep[groep][0] += goed
        per_groep[groep][1] += 1
        uit.append({"id": vid, "groep": groep, "vraag": vraag, "antwoord": antwoord, "goed": goed,
                    "sleutels_gevonden": raak, "herhaling": lus, "afgebroken": afgebroken,
                    "seconden": round(time.time() - t0, 1)})
        print(f"[{'GOED' if goed else 'FOUT'}] {vid:<12} {antwoord[:150]!r}")

    totaal = sum(g for g, _ in per_groep.values()), sum(n for _, n in per_groep.values())
    samenvatting = {g: f"{a}/{n}" for g, (a, n) in per_groep.items()}
    print("\n" + "  ".join(f"{g} {s}" for g, s in samenvatting.items()) + f"   totaal {totaal[0]}/{totaal[1]}")
    doel = Path("runs/standaardtest")
    doel.mkdir(parents=True, exist_ok=True)
    (doel / f"{args.naam}.json").write_text(json.dumps(
        {"model": args.model, "per_groep": samenvatting, "totaal": f"{totaal[0]}/{totaal[1]}",
         "antwoorden": uit}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
