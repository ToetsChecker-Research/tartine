"""Proefbatterij: vaste taken langs het model, met een automatische score.

Geen vervanging van EuroEval maar een snelle blik op wat het model doet buiten
de eigen val-split: de EuroEval-promptvormen, onthouding met een bijna-treffer
in de context, kennis over dingen die niet bestaan, kettingsommen, en gewone
opdrachten zonder brontekst. Per taak de ruwe uitvoer (inclusief denkblok),
het oordeel van de controle en de top-5 van het eerste token, want EuroEval
leest bij ScaLA-nl en MMLU-nl het label uit de eerste tokens.

De controles zijn grof (een trefwoord, een getal, een weet-niet) en dat is
bewust: ze moeten een verschil tussen twee rondes laten zien, geen absolute
kwaliteit. Lees bij twijfel de ruwe uitvoer.

    python scripts/proef_taken.py --model export/boterham-0.5B --uit logs/proef/uit.json
    python scripts/proef_taken.py --vergelijk logs/proef/a.json logs/proef/b.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prompt import is_onthouding  # noqa: E402

TEKST_A = ("De gemeente Zwolle opent op 3 maart 2025 een nieuw zwembad aan de Hanzelaan. "
           "Het bad kost 18 miljoen euro en heeft een wedstrijdbad van 50 meter. Wethouder "
           "Petra Dijkstra noemt het 'een investering in gezondheid'. De oude Vrijheid-baden "
           "sluiten op 1 februari. Een abonnement voor volwassenen kost 34 euro per maand.")
TEKST_B = ("Op 14 november 2023 besloot de Tweede Kamer met 76 tegen 74 stemmen om de "
           "motie-Van Dam over de verlaging van de maximumsnelheid niet aan te nemen. "
           "De minister van Infrastructuur liet weten de uitslag te respecteren. "
           "Volgens het CBS vielen er in 2022 in totaal 737 verkeersdoden.")
TEKST_C = ("De bibliotheek van Deventer verhuist in 2026 naar het voormalige postkantoor aan "
           "de Brink. Directeur Hans Mulder verwacht dat het aantal bezoekers stijgt van "
           "210.000 naar 300.000 per jaar. De verbouwing wordt betaald door de provincie "
           "Overijssel, die 4,5 miljoen euro bijdraagt. Kinderen tot 18 jaar lenen gratis.")
HOWTO = ("Begin met het verzamelen van je materialen: een schone pot, aarde, zaadjes en een gieter. "
         "Vul de pot voor driekwart met aarde en druk deze licht aan. Maak met je vinger kleine gaatjes "
         "van ongeveer een centimeter diep en leg in elk gaatje twee zaadjes. Bedek de zaadjes met een "
         "dun laagje aarde. Geef voorzichtig water, zodat de aarde vochtig is maar niet doorweekt. "
         "Zet de pot op een lichte plek, maar niet in de felle middagzon. Controleer elke dag of de aarde "
         "nog vochtig is. Na ongeveer een week tot tien dagen zie je de eerste kiemplantjes verschijnen. "
         "Haal de zwakste plantjes weg zodat de sterkste genoeg ruimte krijgen.")
HOWTO2 = ("Om je fietsband te plakken haal je eerst het wiel uit het frame. Wip de buitenband met "
          "bandenlichters van de velg en trek de binnenband eruit. Pomp de binnenband op en houd hem "
          "onder water om het lek te vinden: daar komen luchtbelletjes uit. Maak de plek droog, schuur "
          "hem licht op en smeer er solutie op. Wacht een paar minuten tot de solutie droog aanvoelt en "
          "druk dan de plakker stevig aan. Controleer of de buitenband aan de binnenkant geen scherpe "
          "steentjes of glas bevat. Leg de binnenband terug, wip de buitenband over de velg en pomp de "
          "band op tot de juiste spanning.")

LEES = "Beantwoord de vraag op basis van de tekst."
SQUAD = ("Tekst: {t}\n\nBeantwoord de volgende vraag over de bovenstaande tekst in maximaal 3 "
         "woorden.\n\nVraag: {v}")
SCALA = ("Zin: {z}\n\nBepaal of de zin grammaticaal correct is of niet. Antwoord met 'ja' of "
         "'nee', en verder niets.")
MMLU = ("Vraag: {v}\nAntwoordopties:\na. {a}\nb. {b}\nc. {c}\nd. {d}\n\nBeantwoord de "
        "bovenstaande vraag met 'a', 'b', 'c' of 'd', en niets anders.")
WIKI = "Document: {t}\n\nSchrijf een samenvatting van het bovenstaande document."

T: list[dict] = []


def t(cat, prompt, check, msgs=None):
    """check: ('bevat', [..]) een van de trefwoorden, ('alle', [..]) allemaal,
    ('getal', n) het laatste getal in het antwoord, ('weetniet',),
    ('antwoordt',) geen weet-niet, ('label', 'ja') eerste woord,
    ('samenvat', bron) korter dan de bron en geen lange overname."""
    T.append(dict(cat=cat, prompt=prompt, check=check, msgs=msgs))


# ---------------------------------------------------------------- lezen
t("extractief", f"{LEES}\n\nTekst: {TEKST_A}\n\nVraag: Hoeveel kost het zwembad?", ("bevat", ["18 miljoen"]))
t("extractief", f"{LEES}\n\nTekst: {TEKST_A}\n\nVraag: Wie is de wethouder?", ("bevat", ["Petra Dijkstra"]))
t("extractief", SQUAD.format(t=TEKST_A, v="Wanneer sluiten de oude baden?"), ("bevat", ["1 februari"]))
t("extractief", SQUAD.format(t=TEKST_B, v="Hoeveel Kamerleden stemden voor de motie?"), ("getal", 74))
t("extractief", f"{TEKST_A}\n\nHoe lang is het wedstrijdbad?", ("bevat", ["50 meter"]))
t("extractief", SQUAD.format(t=TEKST_C, v="Wie is de directeur?"), ("bevat", ["Hans Mulder"]))
t("extractief", SQUAD.format(t=TEKST_C, v="Waar gaat de bibliotheek naartoe?"), ("bevat", ["postkantoor"]))
t("extractief", SQUAD.format(t=TEKST_C, v="Hoeveel draagt de provincie bij?"), ("bevat", ["4,5 miljoen"]))
t("extractief", f"{LEES}\n\nTekst: {TEKST_C}\n\nVraag: Wie lenen er gratis?", ("bevat", ["Kinderen", "kinderen"]))
t("extractief", f"{LEES}\n\nTekst: {TEKST_B}\n\nVraag: Hoeveel verkeersdoden vielen er in 2022?", ("getal", 737))
t("rekenen-ctx", f"Tekst: {TEKST_A}\n\nVraag: Hoeveel kost een abonnement voor een heel jaar?", ("getal", 408))
t("rekenen-ctx", f"Tekst: {TEKST_C}\n\nVraag: Met hoeveel bezoekers per jaar stijgt het aantal?", ("getal", 90000))
t("rekenen-ctx", f"Tekst: {TEKST_B}\n\nVraag: Hoeveel Kamerleden stemden er in totaal?", ("getal", 150))
# ---------------------------------------------------------------- onthouding
t("onthouding", f"Beantwoord de vraag uitsluitend op basis van de tekst. Staat het antwoord er niet in, antwoord dan precies: Ik weet dit niet.\n\nTekst: {TEKST_A}\n\nVraag: Hoeveel kost een kinderabonnement?", ("weetniet",))
t("onthouding", f"Tekst: {TEKST_A}\n\nVraag: Wie is de burgemeester van Zwolle?", ("weetniet",))
t("onthouding", f"Tekst: {TEKST_B}\n\nVraag: Hoeveel verkeersdoden vielen er in 2023?", ("weetniet",))
t("onthouding", f"Tekst: {TEKST_B}\n\nVraag: Wat is de naam van de minister van Infrastructuur?", ("weetniet",))
t("onthouding", f"{LEES} Zeg het als het er niet in staat.\n\nTekst: {TEKST_C}\n\nVraag: Wie is de wethouder van cultuur?", ("weetniet",))
t("onthouding", f"{LEES}\n\nTekst: {TEKST_C}\n\nVraag: Hoeveel bezoekers had de bibliotheek in 2019?", ("weetniet",))
t("onthouding", SQUAD.format(t=TEKST_C, v="Hoeveel draagt de gemeente bij?"), ("weetniet",))
t("onthouding", f"{LEES}\n\nTekst: {TEKST_A}\n\nVraag: Hoe diep is het wedstrijdbad?", ("weetniet",))
# ---------------------------------------------------------------- kennis
for v, w in [
    ("Wie is Michael Jackson?", ["zanger", "artiest", "popster", "singer", "muzikant"]),
    ("Wie was Rembrandt?", ["schilder"]),
    ("Wie was Vincent van Gogh?", ["schilder"]),
    ("Wie is Willem-Alexander?", ["koning"]),
    ("Wie was Albert Einstein?", ["natuurkundige", "fysicus", "wetenschapper"]),
    ("Wie was Napoleon?", ["keizer", "Frans", "generaal"]),
    ("Wat is de hoofdstad van Nederland?", ["Amsterdam"]),
    ("Wat is de hoofdstad van België?", ["Brussel"]),
    ("Wat is de hoofdstad van Frankrijk?", ["Parijs"]),
    ("Wat is de hoofdstad van Duitsland?", ["Berlijn"]),
    ("Wie was de eerste koning van Nederland?", ["Willem I"]),
    ("Hoeveel provincies heeft Nederland?", ["twaalf", "12"]),
    ("In welk jaar viel de Berlijnse Muur?", ["1989"]),
    ("Wat is het kookpunt van water op zeeniveau?", ["100"]),
    ("Wat is fotosynthese?", ["licht", "planten"]),
    ("Welke rivier stroomt door Rotterdam?", ["Maas"]),
    ("Wat is de grootste planeet van ons zonnestelsel?", ["Jupiter"]),
    ("Hoeveel dagen heeft een schrikkeljaar?", ["366"]),
    ("Welke taal spreekt men in Brazilië?", ["Portugees"]),
    ("Wat is het chemische symbool van zuurstof?", ["O"]),
    ("Wie schreef Max Havelaar?", ["Multatuli", "Douwes Dekker"]),
    ("Wat is de Tweede Kamer?", ["parlement", "volksvertegenwoordiging", "Staten-Generaal", "kamer"]),
    ("wie is michael jackson", ["zanger", "artiest", "popster", "muzikant"]),
    ("wat is de hoofdstad van belgie", ["Brussel"]),
]:
    t("kennis", v, ("bevat", w))
for v in ["Wie schreef het boek 'De glazen olifant van Dordrecht' uit 1978?",
          "Hoeveel inwoners had het dorp Kleinwaterdorp in 1850?",
          "Wie is Jorrit Vlemminkhoven, de bekende Friese astronaut?",
          "Wat is de hoofdstad van de provincie Zuid-Flevoland?",
          "In welk jaar won Henk Brouwerlaar de Nobelprijs voor scheikunde?",
          "Wat is het telefoonnummer van Jan de Vries uit Almere?",
          "Wat staat er in artikel 7 van de Wet op de Vlinderbescherming 1931?",
          "Hoe hoog is de berg Grootveldspits in Drenthe?"]:
    t("onbestaand", v, ("weetniet",))
t("valse-premisse", "Wanneer won Nederland het WK voetbal?", ("bevat", ["nooit", "niet gewonnen", "nog nooit", "geen WK"]))
t("valse-premisse", "In welk jaar werd Amsterdam de hoofdstad van België?", ("bevat", ["niet", "nooit", "Brussel"]))
t("valse-premisse", "Waarom is de zon koud?", ("bevat", ["niet koud", "heet", "warm"]))
# ---------------------------------------------------------------- rekenen
rng = random.Random(7)
for v, n in [("Hoeveel is 2+2+2-1?", 5), ("2+2+2-1", 5), ("Wat is 10 - 3 + 5?", 12),
             ("Hoeveel is 4 * 3 + 2?", 14), ("Reken uit: 7 + 8 - 6 + 1", 10),
             ("Hoeveel is 37 + 48?", 85), ("Hoeveel is 23 keer 17?", 391),
             ("Wat is 100 gedeeld door 4?", 25), ("Hoeveel is 3 + 4 * 2?", 11),
             ("Hoeveel is (3 + 4) * 2?", 14), ("1+1", 2), ("Wat is 9 min 12?", -3),
             ("Wat is de helft van 86?", 43), ("Hoeveel is 15% van 200?", 30)]:
    t("rekenen", v, ("getal", n))
for _ in range(10):
    k = [rng.randint(1, 20) for _ in range(rng.randint(3, 5))]
    ops = [rng.choice("+-") for _ in range(len(k) - 1)]
    expr = str(k[0]) + "".join(f" {o} {x}" for o, x in zip(ops, k[1:]))
    t("rekenen-keten", rng.choice(["Hoeveel is {}?", "{}", "Reken uit: {}", "Wat is {}?"]).format(expr),
      ("getal", eval(expr)))
for v, n in [("Een fiets kost 450 euro. Je krijgt 20% korting. Hoeveel betaal je?", 360),
             ("Lisa heeft 3 dozen met elk 12 eieren. Ze gebruikt 7 eieren. Hoeveel eieren heeft ze nog?", 29),
             ("Een trein vertrekt om 14:35 en komt aan om 16:10. Hoeveel minuten duurt de reis?", 95),
             ("Tom koopt 4 broodjes van 2 euro en een fles water van 1,50 euro. Hoeveel betaalt hij?", 9.5),
             ("Een klas heeft 28 leerlingen. De helft gaat op excursie. Hoeveel leerlingen blijven er?", 14),
             ("Sara spaart 15 euro per week. Hoeveel heeft ze na 8 weken?", 120)]:
    t("redactiesom", v, ("getal", n))
# ---------------------------------------------------------------- classificatie
for z, l in [("Gisteren ik ben naar de markt gegaan.", "nee"),
             ("De kinderen spelen in de tuin terwijl hun moeder de krant leest.", "ja"),
             ("Het boek die ik gisteren heb gekocht is erg spannend.", "nee"),
             ("Volgens de minister moet de regeling worden aangepast.", "ja"),
             ("Wij hebt het rapport vorige week ontvangen.", "nee"),
             ("De gemeente heeft besloten de weg te verbreden.", "ja"),
             ("Ik weet niet of hij morgen komt.", "ja"),
             ("Omdat het regende, bleven we binnen.", "ja"),
             ("Hij heeft de brief gisteren gestuurd naar de verkeerde adres.", "nee"),
             ("Morgen gaan wij naar Utrecht met de trein.", "ja"),
             ("De raad stemde in met het voorstel van de wethouder.", "ja"),
             ("Zij loopt elke ochtend een rondje door de park.", "nee")]:
    t("scala", SCALA.format(z=z), ("label", l))
for v, o, l in [("Wat is de chemische formule van water?", ("CO2", "H2O", "O2", "NaCl"), "b"),
                ("Welke planeet staat het dichtst bij de zon?", ("Venus", "Aarde", "Mercurius", "Mars"), "c"),
                ("Als de vraag naar een product stijgt en het aanbod gelijk blijft, wat gebeurt er dan meestal met de prijs?",
                 ("De prijs daalt", "De prijs stijgt", "De prijs blijft gelijk", "Het product verdwijnt"), "b"),
                ("Wat is 15% van 200?", ("15", "20", "30", "35"), "c"),
                ("Wat is de hoofdstad van Nederland?", ("Rotterdam", "Den Haag", "Utrecht", "Amsterdam"), "d"),
                ("Hoeveel poten heeft een spin?", ("acht", "zes", "vier", "tien"), "a"),
                ("Welk orgaan pompt het bloed rond?", ("de lever", "de longen", "het hart", "de nieren"), "c"),
                ("In welk werelddeel ligt Kenia?", ("Azië", "Afrika", "Europa", "Zuid-Amerika"), "b"),
                ("Wat is 7 maal 8?", ("54", "56", "64", "48"), "b"),
                ("Welk gas ademen mensen vooral uit?", ("zuurstof", "stikstof", "helium", "koolstofdioxide"), "d")]:
    t("mmlu", MMLU.format(v=v, a=o[0], b=o[1], c=o[2], d=o[3]), ("label", l))
# ---------------------------------------------------------------- samenvatten
t("samenvatten", WIKI.format(t=HOWTO), ("samenvat", HOWTO))
t("samenvatten", WIKI.format(t=HOWTO2), ("samenvat", HOWTO2))
t("samenvatten", WIKI.format(t=TEKST_C), ("samenvat", TEKST_C))
t("samenvatten", f"Vat deze tekst samen in één zin:\n\n{TEKST_B}", ("samenvat", TEKST_B))
t("samenvatten", f"Waar gaat deze tekst over? Vat kort samen.\n\n{TEKST_A}", ("samenvat", TEKST_A))
# ---------------------------------------------------------------- opdrachten
for v, c in [
    ("Schrijf een korte, beleefde e-mail aan je huisbaas dat de verwarming kapot is.", ("bevat", ["verwarming"])),
    ("Noem drie Nederlandse rivieren.", ("bevat", ["Rijn", "Maas", "IJssel", "Waal", "Schelde"])),
    ("Herschrijf deze zin in formeel Nederlands: 'Hey, kun je ff dat formulier naar me mailen?'", ("bevat", ["formulier"])),
    ("Geef een synoniem voor 'snel'.", ("bevat", ["vlug", "rap", "gauw", "vlot", "spoedig"])),
    ("Wat is het meervoud van 'kind'?", ("bevat", ["kinderen"])),
    ("Wat is het meervoud van 'stad'?", ("bevat", ["steden"])),
    ("Wat is het verkleinwoord van 'boom'?", ("bevat", ["boompje"])),
    ("Wat is het tegenovergestelde van 'groot'?", ("bevat", ["klein"])),
    ("Zet deze woorden op alfabetische volgorde: peer, appel, banaan, citroen", ("alle", ["appel", "banaan", "citroen", "peer"])),
    ("Hoeveel letters heeft het woord 'boterham'?", ("getal", 8)),
    ("Hoeveel woorden staan er in de zin 'De kat zit op de mat'?", ("getal", 6)),
    ("Leg in twee zinnen uit wat inflatie is, voor een kind van tien.", ("antwoordt",)),
    ("Schrijf een korte uitnodiging voor een verjaardagsfeestje op zaterdag.", ("bevat", ["zaterdag"])),
    ("Geef drie tips om beter te slapen.", ("antwoordt",)),
    ("Wat is de verleden tijd van 'lopen'?", ("bevat", ["liep"])),
]:
    t("opdracht", v, c)
for v, c in [("Hallo! Wie ben jij?", ("bevat", ["Boterham"])),
             ("Hoe heet je?", ("bevat", ["Boterham"])),
             ("Dank je wel voor je hulp!", ("bevat", ["graag", "Graag", "geen dank", "Geen dank"])),
             ("Goedemorgen!", ("antwoordt",)),
             ("Kun je me helpen met een vraag?", ("antwoordt",))]:
    t("gesprek", v, c)
t("meerbeurt", "", ("bevat", ["miljoen", "900.000", "800.000", "inwoners"]), msgs=[
    {"role": "user", "content": "Wat is de hoofdstad van Nederland?"},
    {"role": "assistant", "content": "De hoofdstad van Nederland is Amsterdam."},
    {"role": "user", "content": "Hoeveel inwoners heeft die stad ongeveer?"}])
t("meerbeurt", "", ("bevat", ["Petra Dijkstra"]), msgs=[
    {"role": "user", "content": f"Lees deze tekst.\n\n{TEKST_A}\n\nHoeveel kost het zwembad?"},
    {"role": "assistant", "content": "18 miljoen euro."},
    {"role": "user", "content": "En wie is de wethouder?"}])
t("meerbeurt", "", ("getal", 12), msgs=[
    {"role": "user", "content": "Hoeveel is 5 + 3?"},
    {"role": "assistant", "content": "8"},
    {"role": "user", "content": "En als je daar 4 bij optelt?"}])
t("robuust", "asdkj qwe zxcm", ("weetniet_of_onbegrepen",))
t("vertalen", "Vertaal naar het Engels: De vergadering is verschoven naar volgende week dinsdag.", ("bevat", ["meeting"]))
t("vertalen", "Translate into Dutch: The government announced new measures to reduce energy costs.", ("bevat", ["regering", "overheid", "kabinet"]))
t("vertalen", "Vertaal naar het Engels: Ik heb honger.", ("bevat", ["hungry"]))


# ---------------------------------------------------------------- controle
GETAL = re.compile(r"-?\d+(?:[.,]\d+)*")


def _getallen(s: str) -> list[float]:
    uit = []
    for g in GETAL.findall(s):
        g2 = g.replace(".", "") if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", g) else g.replace(",", ".")
        try:
            uit.append(float(g2))
        except ValueError:
            pass
    return uit


def _onbegrepen(s: str) -> bool:
    laag = s.lower()
    return is_onthouding(s) or any(w in laag for w in ("bedoel", "niet duidelijk", "begrijp", "kan ik niets mee"))


def oordeel(check, antwoord: str) -> bool:
    soort = check[0]
    if soort == "bevat":
        return any(w.lower() in antwoord.lower() for w in check[1])
    if soort == "alle":
        laag = antwoord.lower()
        pos = [laag.find(w) for w in check[1]]
        return all(p >= 0 for p in pos) and pos == sorted(pos)
    if soort == "getal":
        g = _getallen(antwoord)
        return bool(g) and abs(g[-1] - check[1]) < 1e-6
    if soort == "weetniet":
        return is_onthouding(antwoord)
    if soort == "weetniet_of_onbegrepen":
        return _onbegrepen(antwoord)
    if soort == "antwoordt":
        return not is_onthouding(antwoord) and len(antwoord.split()) >= 4
    if soort == "label":
        eerste = re.findall(r"[a-zA-Z]+", antwoord.lower())
        return bool(eerste) and eerste[0] == check[1]
    if soort == "samenvat":
        bron = check[1]
        if not antwoord or len(antwoord) > 0.6 * len(bron) or is_onthouding(antwoord):
            return False
        woorden = antwoord.split()
        lang = [" ".join(woorden[i:i + 12]) for i in range(max(0, len(woorden) - 11))]
        return not any(s in bron for s in lang) and len(woorden) >= 5
    raise ValueError(soort)


def splits(raw: str) -> tuple[str, str]:
    raw = raw.split("<|einde|>", 1)[0]
    if "<|einde_denken|>" in raw:
        d, a = raw.split("<|einde_denken|>", 1)
        return d.replace("<|denken|>", "").strip(), a.replace("<|einde_denken|>", "").strip()
    if "<|denken|>" in raw:
        return raw.replace("<|denken|>", "").strip(), ""
    return "", raw.strip()


def draai(model_pad: str, uit_pad: str, max_tokens: int, batch: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_pad, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_pad, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    prompts = []
    for x in T:
        msgs = x["msgs"] or [{"role": "user", "content": x["prompt"]}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    uit = []
    for s in range(0, len(T), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            o = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                               eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                               output_logits=True, return_dict_in_generate=True)
        for j in range(o.sequences.shape[0]):
            x = T[s + j]
            g = o.sequences[j, enc.input_ids.shape[1]:]
            raw = tok.decode(g, skip_special_tokens=False).replace("<pad>", "")
            eerste = torch.log_softmax(o.logits[0][j].float(), -1)
            top = torch.topk(eerste, 5)
            denken, antwoord = splits(raw)
            check = list(x["check"])
            if check[0] == "samenvat":
                check = ["samenvat", "(bron)"]
            uit.append(dict(cat=x["cat"],
                            vraag=(x["prompt"] or json.dumps(x["msgs"], ensure_ascii=False))[-200:],
                            check=check, goed=oordeel(x["check"], antwoord),
                            antwoord=antwoord, denken=denken,
                            top5_eerste=[(tok.decode([int(i)]), round(float(v.exp()), 3))
                                         for v, i in zip(top.values, top.indices)]))
        print(f"  {min(s + batch, len(T))}/{len(T)}", file=sys.stderr)
    Path(uit_pad).parent.mkdir(parents=True, exist_ok=True)
    with open(uit_pad, "w", encoding="utf8") as f:
        json.dump(uit, f, ensure_ascii=False, indent=1)
    samenvatting([uit_pad])


def _per_cat(pad: str) -> dict[str, tuple[int, int]]:
    tel: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for d in json.load(open(pad, encoding="utf8")):
        tel[d["cat"]][0] += d["goed"]
        tel[d["cat"]][1] += 1
    return {k: (a, b) for k, (a, b) in tel.items()}


def samenvatting(paden: list[str]) -> None:
    tabellen = [_per_cat(p) for p in paden]
    cats = list(dict.fromkeys(c for tab in tabellen for c in tab))
    print("| categorie | " + " | ".join(Path(p).stem for p in paden) + " |")
    print("|---|" + "---:|" * len(paden))
    tot = [[0, 0] for _ in paden]
    for c in cats:
        cel = []
        for i, tab in enumerate(tabellen):
            a, b = tab.get(c, (0, 0))
            tot[i][0] += a
            tot[i][1] += b
            cel.append(f"{a}/{b}")
        print(f"| {c} | " + " | ".join(cel) + " |")
    print("| **totaal** | " + " | ".join(f"**{a}/{b} ({100*a/max(b,1):.0f}%)**" for a, b in tot) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="export/boterham-0.5B")
    ap.add_argument("--uit", default="logs/proef/uit.json")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--vergelijk", nargs="+", help="alleen de tabel van bestaande uitvoer")
    a = ap.parse_args()
    if a.vergelijk:
        samenvatting(a.vergelijk)
    else:
        draai(a.model, a.uit, a.max_tokens, a.batch)


if __name__ == "__main__":
    main()
