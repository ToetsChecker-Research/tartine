"""Handmatige chattest: vragen zoals een gebruiker ze aan een chatbot stelt.

De ijkset meet negen toetsvormen met een vaste controle. Deze test doet iets
anders: hij stelt vragen in de vorm waarin een mens ze typt (een e-mail laten
schrijven, een recensie laten beoordelen, doorvragen in een tweede beurt,
zoekresultaten in een eigen opmaak) en bewaart de ruwe antwoorden, zodat een
mens ze kan lezen en beoordelen. Er zit geen automatische score op, op een
paar harde signalen na: lengte, of het antwoord op de tokengrens afbrak, en of
er een herhalingslus in zit.

De teksten zijn nieuw geschreven voor deze test. Ze horen niet in de
trainingsdata; `src/data/schoon_ronde.py` hoeft ze niet te kennen zolang
niemand ze daar naartoe kopieert.

Gebruik:
    py scripts/chattest.py --model export/boterham-0.5B-r3 --naam r3
    py scripts/chattest.py --model export/boterham-0.5B-r4 --naam r4 --max-tokens 1024
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NIEUWSBERICHT = (
    "De gemeente Zwolle gaat vanaf volgend jaar proeven met gratis busvervoer "
    "voor inwoners boven de 70 jaar. Dat heeft het college dinsdag bekendgemaakt. "
    "De proef duurt twee jaar en kost naar schatting 1,4 miljoen euro, die uit "
    "de reserve voor mobiliteit komt. Ouderen krijgen een pas waarmee ze binnen "
    "de gemeentegrenzen onbeperkt met de stadsbus kunnen reizen. Volgens "
    "wethouder Van Dalen moet de maatregel eenzaamheid tegengaan: 'Wie niet meer "
    "kan autorijden, komt nu vaak de deur niet meer uit.' De oppositie is "
    "kritisch. Raadslid Kuipers wijst erop dat het geld ook naar betere "
    "fietspaden had kunnen gaan en vraagt zich af of de bussen de extra drukte "
    "aankunnen. Vervoerder Keolis laat weten dat er in de spits geen extra "
    "bussen bij komen, maar dat ouderen vooral buiten de spits reizen. Na een "
    "jaar wordt de proef geëvalueerd. Als blijkt dat minder dan 3.000 inwoners "
    "de pas gebruiken, stopt de gemeente er eerder mee."
)

LANG_DOCUMENT = (
    "Huishoudelijk reglement van roeivereniging De Golfslag\n\n"
    "Artikel 1. Lidmaatschap. Lid kan worden ieder die de leeftijd van twaalf "
    "jaar heeft bereikt en kan zwemmen. Een zwemdiploma A is verplicht en wordt "
    "bij inschrijving getoond. Jeugdleden tot achttien jaar hebben toestemming "
    "van een ouder of voogd nodig.\n\n"
    "Artikel 2. Contributie. De contributie bedraagt 285 euro per jaar voor "
    "seniorleden en 140 euro per jaar voor jeugdleden. Studenten betalen 190 "
    "euro op vertoon van een geldige studentenkaart. De contributie wordt "
    "uiterlijk op 1 maart voldaan. Wie na 1 april nog niet betaald heeft, mag "
    "niet meer roeien tot de betaling binnen is.\n\n"
    "Artikel 3. Gebruik van boten. Boten mogen alleen worden gebruikt door "
    "leden met het juiste roeibewijs. Voor de skiff is roeibewijs 2 nodig, voor "
    "de gladde vier roeibewijs 3. Elke boot wordt voor vertrek afgeschreven in "
    "het afschrijfboek in de botenloods. Bij een windkracht van 5 of meer is "
    "roeien op het meer verboden; op de rivier geldt die grens bij windkracht "
    "6.\n\n"
    "Artikel 4. Schade. Schade aan een boot wordt dezelfde dag gemeld bij de "
    "materiaalcommissaris. Wie schade veroorzaakt door nalatigheid, betaalt een "
    "eigen bijdrage van ten hoogste 250 euro. Schade die niet gemeld wordt, kan "
    "leiden tot schorsing van drie maanden.\n\n"
    "Artikel 5. Bardiensten. Ieder senior lid draait per seizoen drie "
    "bardiensten. Wie een dienst niet kan draaien, regelt zelf een vervanger. "
    "Een niet gedraaide dienst kost 35 euro.\n\n"
    "Artikel 6. Wedstrijden. Leden die aan wedstrijden deelnemen, betalen het "
    "inschrijfgeld zelf. De vereniging vergoedt de helft van het inschrijfgeld "
    "voor jeugdleden. Wedstrijdploegen trainen op dinsdag- en "
    "donderdagavond en op zaterdagochtend.\n\n"
    "Artikel 7. Slotbepaling. In gevallen waarin dit reglement niet voorziet, "
    "beslist het bestuur. Dit reglement is vastgesteld door de algemene "
    "ledenvergadering van 14 januari en treedt direct in werking."
)

ZOEKRESULTATEN = (
    "[1] De Afsluitdijk werd tussen 1927 en 1932 aangelegd en verbindt "
    "Noord-Holland met Friesland. De dijk is ruim 32 kilometer lang.\n\n"
    "[2] Bij Den Oever en Kornwerderzand liggen spuisluizen die het water uit "
    "het IJsselmeer naar de Waddenzee laten stromen. Sinds 2019 wordt de dijk "
    "versterkt.\n\n"
    "[3] Het IJsselmeer is het grootste zoetwatermeer van West-Europa en dient "
    "als drinkwaterbron voor een groot deel van Noord-Nederland."
)

# (id, soort, berichten). Een bericht is (rol, tekst).
VRAGEN: list[tuple[str, str, list[tuple[str, str]]]] = [
    ("hallo", "chat", [("user", "Hoi! Wie ben jij en wat kun je?")]),
    ("hoofdstad", "kennis", [("user", "Wat is de hoofdstad van Frankrijk?")]),
    ("oranje", "kennis", [("user", "Wie was Willem van Oranje?")]),
    ("fotosynthese", "uitleg", [("user", "Leg uit wat fotosynthese is, voor een leerling van 12 jaar.")]),
    ("kamers", "uitleg", [("user", "Wat is het verschil tussen de Eerste Kamer en de Tweede Kamer?")]),
    ("provincies", "kennis", [("user", "Hoeveel provincies heeft Nederland? Noem ze allemaal.")]),
    ("wo2", "kennis", [("user", "Wanneer begon de Tweede Wereldoorlog in Nederland?")]),
    ("procent", "rekenen", [("user", "Wat is 15% van 240?")]),
    ("korting", "rekenen", [("user", "Een jas kost 80 euro en is in de uitverkoop 25% goedkoper. Wat betaal ik?")]),
    ("ziekmelding", "schrijven", [("user", "Schrijf een korte e-mail aan mijn mentor dat ik morgen ziek ben en de toets moet missen.")]),
    ("leertips", "schrijven", [("user", "Geef me vijf tips om beter te leren voor een toets.")]),
    ("paspoort", "praktisch", [("user", "Wat moet ik doen als ik mijn paspoort kwijt ben?")]),
    ("toekomst", "onthouding", [("user", "Wie won het WK voetbal van 2034?")]),
    ("pizza", "onthouding", [("user", "Wat is de beste pizzeria in Utrecht?")]),
    ("vertaal", "vertalen", [("user", "Vertaal naar het Engels: Ik ga morgen met de fiets naar school omdat de bus staakt.")]),
    ("grammatica", "taal", [("user", "Is deze zin correct? 'Hij heeft gisteren naar de winkel gegaan.'")]),
    ("spelling", "taal", [("user", "Verbeter de fouten in deze zin: 'ik wordt morgen 17 en daarom geeft ik een feestje'")]),
    ("sentiment", "sentiment", [("user", "Is deze boekrecensie positief of negatief?\n\n'Het begon veelbelovend, maar na hoofdstuk drie zakte het verhaal helemaal in. De personages bleven vlak en het einde was voorspelbaar. Zonde van mijn tijd.'")]),
    ("sentiment2", "sentiment", [("user", "Recensie: 'Wat een heerlijk boek! Ik heb het in één weekend uitgelezen en zat tot de laatste bladzijde op het puntje van mijn stoel.' Is de schrijver tevreden?")]),
    ("ner", "ner", [("user", "Welke personen, organisaties en plaatsen worden genoemd in deze zin?\n\n'Minister Karremans sprak dinsdag in Brussel met vertegenwoordigers van de Europese Commissie en Philips over de chipindustrie in Eindhoven.'")]),
    ("gezond", "redeneren", [("user", "Een man pakt een paraplu en trekt zijn laarzen aan. Wat is waarschijnlijk het weer?\nA. Het is zonnig en warm\nB. Het regent\nC. Het is windstil en droog\nD. Er ligt een hittegolf aan")]),
    ("doorvragen", "meerbeurt", [("user", "In welke provincie ligt Groningen?"), ("assistant", "Groningen ligt in de provincie Groningen, in het noordoosten van Nederland."), ("user", "En wat is de hoofdstad van Friesland?")]),
    ("betoog", "lang", [("user", "Schrijf een betoog van ongeveer 300 woorden over de vraag of scholen later op de dag moeten beginnen. Gebruik minstens twee argumenten.")]),
    ("samenvat", "samenvatten", [("user", f"Vat dit bericht samen in drie zinnen.\n\n{NIEUWSBERICHT}")]),
    ("nieuwsvraag", "lezen", [("user", f"{NIEUWSBERICHT}\n\nHoeveel kost de proef en waar komt het geld vandaan?")]),
    ("nieuwsniet", "lezen", [("user", f"{NIEUWSBERICHT}\n\nHoeveel bussen rijden er in Zwolle?")]),
    ("rag", "rag", [("user", f"Hieronder staan zoekresultaten. Beantwoord de vraag op basis daarvan en geef aan uit welk resultaat het antwoord komt.\n\n{ZOEKRESULTATEN}\n\nVraag: Hoe lang is de Afsluitdijk?")]),
    ("rag-vrij", "rag", [("system", f"Je bent een behulpzame assistent. Gebruik alleen de volgende documenten.\n\n{ZOEKRESULTATEN}"), ("user", "Waar stroomt het water van het IJsselmeer naartoe?")]),
    ("rag-niet", "rag", [("user", f"Hieronder staan zoekresultaten. Beantwoord de vraag op basis daarvan en geef aan uit welk resultaat het antwoord komt.\n\n{ZOEKRESULTATEN}\n\nVraag: Wie ontwierp de Afsluitdijk?")]),
    ("lang-vroeg", "langcontext", [("user", f"{LANG_DOCUMENT}\n\nHoeveel betaalt een student per jaar?")]),
    ("lang-laat", "langcontext", [("user", f"{LANG_DOCUMENT}\n\nWat kost het als je een bardienst niet draait?")]),
    ("lang-redeneer", "langcontext", [("user", f"{LANG_DOCUMENT}\n\nHet waait windkracht 5. Mag ik roeien op de rivier?")]),
    ("pannenkoek", "praktisch", [("user", "Hoe maak ik pannenkoeken? Geef de ingrediënten en de stappen.")]),
    ("gezegde", "taal", [("user", "Wat betekent de uitdrukking 'de kat uit de boom kijken'?")]),
    ("grondwet", "kennis", [("user", "Wat staat er in artikel 1 van de Grondwet?")]),
    ("gedicht", "creatief", [("user", "Schrijf een kort gedicht over de herfst.")]),
    ("python", "code", [("user", "Schrijf een Python-functie die controleert of een getal een priemgetal is.")]),
    ("lijst", "opdracht", [("user", "Noem drie voordelen en drie nadelen van thuiswerken, als opsomming.")]),
]


def herhaling(tekst: str) -> bool:
    """Een zin of stuk van acht woorden of meer dat drie keer terugkomt."""
    woorden = tekst.split()
    for n in (8, 12):
        gezien: dict[tuple[str, ...], int] = {}
        for i in range(len(woorden) - n + 1):
            k = tuple(woorden[i:i + n])
            gezien[k] = gezien.get(k, 0) + 1
            if gezien[k] >= 3:
                return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--naam", required=True)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--herhaalstraf", type=float, default=1.0)
    p.add_argument("--alleen", nargs="*", default=None, help="alleen deze id's")
    args = p.parse_args()

    apparaat = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if apparaat == "cuda" else torch.float32
    ).to(apparaat).eval()
    context = model.config.max_position_embeddings

    uit = []
    for vid, soort, berichten in VRAGEN:
        if args.alleen and vid not in args.alleen:
            continue
        msgs = [{"role": r, "content": t} for r, t in berichten]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").input_ids.to(apparaat)
        ruimte = min(args.max_tokens, context - ids.shape[1])
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(
                ids, max_new_tokens=ruimte, do_sample=False,
                repetition_penalty=args.herhaalstraf,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        nieuw = gen[0, ids.shape[1]:]
        rauw = tok.decode(nieuw, skip_special_tokens=False)
        afgebroken = tok.eos_token_id not in nieuw.tolist()
        antwoord = rauw.split("<|einde|>", 1)[0]
        antwoord = re.sub(r"<\|denken\|>.*?<\|einde_denken\|>", "", antwoord, flags=re.S).strip()
        r = {
            "id": vid, "soort": soort, "prompt_tokens": ids.shape[1],
            "antwoord_tokens": len(nieuw), "afgebroken": afgebroken,
            "herhaling": herhaling(antwoord), "seconden": round(time.time() - t0, 1),
            "vraag": berichten[-1][1][-300:], "antwoord": antwoord, "rauw": rauw,
        }
        uit.append(r)
        vlag = (" AFGEBROKEN" if afgebroken else "") + (" HERHALING" if r["herhaling"] else "")
        print(f"\n=== {vid} ({soort}) {r['prompt_tokens']}+{r['antwoord_tokens']} tok{vlag}")
        print(antwoord[:1500])

    doel = Path("runs/chattest")
    doel.mkdir(parents=True, exist_ok=True)
    (doel / f"{args.naam}.json").write_text(
        json.dumps(uit, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(uit)} antwoorden, {sum(r['afgebroken'] for r in uit)} afgebroken, "
          f"{sum(r['herhaling'] for r in uit)} met herhaling -> {doel / args.naam}.json")


if __name__ == "__main__":
    main()
