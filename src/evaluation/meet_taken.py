"""Meet wat het model daadwerkelijk doet op de drie taken, niet wat de loss zegt.

Waarom dit los van `evalueer.py` bestaat: de val-loss van de finetuning was
0,140 op extractief, wat prachtig oogt, terwijl het model op de eerste de beste
handgeschreven vraag "Ik weet dit niet." antwoordde. Loss meet of het goede
antwoord waarschijnlijk is als je het model het antwoord al voorzegt. Dat is
iets anders dan of het model het antwoord zelf produceert.

Hier wordt dus echt gegenereerd, met greedy decoding, op de val-split van de
instructiedata (dezelfde splitsing als finetune.py maakt, met dezelfde seed, dus
deze voorbeelden zijn nooit getraind). Per taak een eigen maatstaf:

  extractief    exact match en token-F1. F1 is wat SQuAD-achtige benchmarks
                gebruiken, want "12 maart 2019" tegenover "op 12 maart 2019"
                is geen fout antwoord. Daarnaast tellen we hoe vaak het model
                onterecht zwijgt: dat is de duurste fout die er is, want het
                antwoord stond er gewoon.

  onthouding    hoe vaak het model terecht zwijgt. Alleen dit getal is
                misleidend: een model dat altijd zwijgt scoort hier 100%.
                Lees het dus samen met "onterecht onthouden" hierboven.

  samenvatten   ROUGE-L. Exact match is hier zinloos: het model schreef
                "Afwijzing aanvraag WUBO-uitkering. Geen sprake van lichamelijk
                letsel" waar de rechtbank "Afwijzing bijstandsaanvraag. Geen
                verblijfsvergunning" schreef. Dat is een nette samenvatting in
                het juiste register en exact match rekent het 0.

Gebruik:

    python -m src.evaluation.meet_taken runs/boterham-lite-sft/beste.pt
    python -m src.evaluation.meet_taken runs/boterham-lite-sft/beste.pt --n 100
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from finetune import FinetuneConfig, laad_data, splits_op_groep  # noqa: E402
from src.model import BoterhamConfig, BoterhamForCausalLM  # noqa: E402
from src.prompt import (WEET_NIET, is_onthouding,  # noqa: E402
                        splits_denken)

ROOT = Path(__file__).resolve().parents[2]

# Referentiescores op EuroEval van een Nederlandstalig model van 26B parameters.
# SQuAD-nl en WikiLingua-nl zijn de twee taken waar de maatstaven hieronder een
# voorspeller van zijn; het zijn niet dezelfde getallen, want EuroEval draait op
# zijn eigen testsets.
REFERENTIE = {"SQuAD-nl": 51.00, "WikiLingua-nl": 61.00}

_LEEG = re.compile(r"[^\w\s]", re.UNICODE)
_LIDWOORD = re.compile(r"\b(de|het|een)\b")


# Een getal zoals het in een antwoord staat: met duizendtallen, decimalen,
# een minteken en eventueel een euroteken of procentteken ernaast.
_GETAL = re.compile(r"-?\d[\d.\s]*(?:,\d+)?|-?\d+(?:\.\d+)?")


def _laatste_getal(tekst: str) -> str | None:
    """Het laatste getal in een uitvoer, genormaliseerd.

    Voor de sommen is dat het antwoord: bij de helft staat het achter
    "Antwoord:" en bij de rest in een slotzin ("Dat is samen 1.240 euro."), dus
    er valt niets vasts uit te knippen. Wat er wél altijd geldt is dat het
    resultaat het laatste getal is; de tussenstappen komen ervoor.

    Punten en spaties gaan eruit en een komma wordt een punt, zodat "1.240,50"
    en "1240.5" hetzelfde getal zijn. Dat is geen cosmetiek: de generator
    schrijft Nederlandse notatie en een model dat "1240.5" antwoordt heeft de
    som goed.
    """
    treffers = _GETAL.findall(tekst.replace(" ", " "))
    if not treffers:
        return None
    ruw = treffers[-1].strip().replace(" ", "")
    # Staat er een komma, dan is dat de decimaalscheiding en zijn de punten
    # duizendtallen. Staat er geen komma, dan is een punt alleen een
    # duizendscheiding als er precies drie cijfers achter staan: "1.240" is
    # Nederlands voor 1240 en "1240.5" is Engels voor 1240,5, en dat verschil
    # kost hier een factor tien als je het verkeerd raadt.
    if "," in ruw:
        ruw = ruw.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", ruw):
        ruw = ruw.replace(".", "")
    try:
        getal = float(ruw)
    except ValueError:
        return None
    # Tien significante cijfers en niet zes: de sommen lopen tot tien miljard,
    # en met zes cijfers zouden 12.345.678 en 12.345.679 hetzelfde antwoord zijn.
    return f"{getal:.10g}"


def normaliseer(s: str) -> list[str]:
    """Kleine letters, leestekens en lidwoorden eruit. Zo telt "op 12 maart" en
    "12 maart" als hetzelfde antwoord, wat het ook is."""
    s = _LEEG.sub(" ", s.lower())
    s = _LIDWOORD.sub(" ", s)
    return s.split()


def f1(uit: str, goud: str) -> float:
    a, b = normaliseer(uit), normaliseer(goud)
    if not a or not b:
        return float(a == b)
    gedeeld = 0
    rest = list(b)
    for t in a:
        if t in rest:
            rest.remove(t)
            gedeeld += 1
    if not gedeeld:
        return 0.0
    precisie, herroep = gedeeld / len(a), gedeeld / len(b)
    return 2 * precisie * herroep / (precisie + herroep)


def rouge_l(uit: str, goud: str) -> float:
    """ROUGE-L: de langste gemeenschappelijke deelrij, als F1.

    Deelrij en niet deelreeks: de woorden moeten in dezelfde volgorde staan maar
    hoeven niet aaneengesloten te zijn. Daarmee beloont het een samenvatting die
    dezelfde punten in dezelfde volgorde noemt, ook met andere tussenwoorden.
    """
    a, b = normaliseer(uit), normaliseer(goud)
    if not a or not b:
        return 0.0
    # Rollende rij in plaats van de volle tabel: samenvattingen zijn lang genoeg
    # dat len(a) x len(b) aan ints er niet toe hoeft te doen.
    vorige = [0] * (len(b) + 1)
    for x in a:
        huidig = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            huidig[j] = vorige[j - 1] + 1 if x == y else max(vorige[j], huidig[j - 1])
        vorige = huidig
    lcs = vorige[-1]
    if not lcs:
        return 0.0
    precisie, herroep = lcs / len(a), lcs / len(b)
    return 2 * precisie * herroep / (precisie + herroep)


def onthoudt(s: str) -> bool:
    return s.strip().lower().startswith(WEET_NIET.lower()[:12])


@torch.no_grad()
def meet(checkpoint: str | Path, n_per_taak: int = 60, max_new_tokens: int = 192,
         tokenizer_pad: Path | None = None) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(str(tokenizer_pad or ROOT / "tokenizer" / "boterham.json"))

    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    if not ck.get("sft"):
        print("LET OP: dit checkpoint is niet gefinetuned. Verwacht onzin.\n")
    model = BoterhamForCausalLM(BoterhamConfig(**ck["model_config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    einde = ck.get("eos_token_id") or tok.token_to_id("<|einde|>")

    # Exact dezelfde splitsing als finetune.py, dus dit zijn voorbeelden die het
    # model nooit gezien heeft. Verandert de seed of val_frac daar, dan verandert
    # hij hier mee.
    cfg = FinetuneConfig()
    # `alles.jsonl.gz` en niet `instructie.jsonl.gz`. Dit las alleen het deel
    # met extractief, onthouding en samenvatten, dus zeven van de tien taken
    # werden nooit gemeten: som, meerkeuze, grammatica, wikifeit, openvraag,
    # geenkennis en onbegrepen. Precies de taken waar de laatste twee dagen aan
    # gewerkt is.
    data = laad_data(ROOT / "data" / "instructie" / "alles.jsonl.gz", tok, cfg.max_len)
    n_val = min(int(len(data) * cfg.val_frac), cfg.val_max)
    val_i, _ = splits_op_groep(data, n_val, np.random.default_rng(cfg.seed))
    val = data.deel(val_i)

    uit: dict = {}
    voorbeelden: dict = defaultdict(list)
    t0 = time.time()

    for taak_id, taak in enumerate(val.taaknamen):
        rijen = [i for i in range(len(val)) if val.taken[i] == taak_id][:n_per_taak]
        if not rijen:
            continue
        scores = defaultdict(float)
        for i in rijen:
            rij = val.rij(i)
            pl = int(val.promptlen[i])
            x = torch.tensor(rij[:pl].astype(np.int64)[None, :], device=device)
            # skip_special_tokens=False: <|denken|> wordt een speciaal token zodra
            # de tokenizer opnieuw is gebouwd, en dan gooit decode() hem er
            # standaard uit. Dan vindt splits_denken() niets en lijkt het model
            # nooit te denken, terwijl het dat wel doet.
            _, goud = splits_denken(
                tok.decode(rij[pl:].tolist(), skip_special_tokens=False).strip())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                gen = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.0,
                                     repetition_penalty=1.0, eos_token_id=einde)
            # De redenering telt niet mee in de score: die meet iets anders dan
            # de taak, en op een extractieve vraag zou elk woord uit de
            # gedachtegang de F1 verwateren. Hij wordt wel getoond, want zonder
            # de redenering is niet te zien of een goed antwoord geraden was.
            gedachte, antwoord = splits_denken(
                tok.decode(gen[0, pl:].tolist(), skip_special_tokens=False).strip())

            scores["n"] += 1
            scores["denkt"] += bool(gedachte)
            if gedachte:
                scores["denklengte"] += len(gedachte.split())
            scores["exact"] += antwoord == goud
            if taak == "samenvatten":
                scores["rouge_l"] += rouge_l(antwoord, goud)
                scores["lengte"] += len(antwoord.split())
                scores["lengte_goud"] += len(goud.split())
            elif taak == "onthouding":
                # Sinds 18-08-2026 is de helft van deze taak antwoordbaar: de
                # generator maakt bij elke onthouding het tweelingvoorbeeld
                # met dezelfde vraag en een context waar het antwoord wél in
                # staat. Zonder dat onderscheid meet "terecht gezwegen" een
                # model dat altijd zwijgt op 100%, en dat is geen meting.
                # Welke helft dit is, is aan het goede antwoord te zien.
                if is_onthouding(goud):
                    scores["n_stil"] += 1
                    scores["terecht_stil"] += onthoudt(antwoord)
                else:
                    scores["n_antwoord"] += 1
                    scores["f1"] += f1(antwoord, goud)
                    scores["onterecht_stil"] += onthoudt(antwoord)
            elif taak == "som":
                # Het antwoord staat in de helft van de gevallen achter
                # "Antwoord:" en in de rest in een slotzin, dus de hele uitvoer
                # vergelijken meet de formulering en niet het rekenen. De
                # laatste uitdrukking is wat telt.
                scores["goed"] += _laatste_getal(antwoord) is not None and                     _laatste_getal(antwoord) == _laatste_getal(goud)
                scores["f1"] += f1(antwoord, goud)
            else:
                scores["f1"] += f1(antwoord, goud)
                scores["onterecht_stil"] += onthoudt(antwoord)
            if len(voorbeelden[taak]) < 5:
                voorbeelden[taak].append({"goud": goud[:100], "uit": antwoord[:100],
                                          "denken": gedachte[:160]})

        n = scores.pop("n")
        # Elke helft zijn eigen noemer. Het aandeel terecht zwijgen zegt niets
        # als het over de antwoordbare helft mee wordt gemiddeld.
        n_stil = int(scores.pop("n_stil", 0))
        n_antwoord = int(scores.pop("n_antwoord", 0))
        deler = {"terecht_stil": n_stil or n,
                 "onterecht_stil": n_antwoord or n,
                 "f1": n_antwoord or n}
        uit[taak] = {k: round(v / max(deler.get(k, n), 1), 4)
                     for k, v in scores.items()} | {"n": int(n)}
        if n_stil:
            uit[taak] |= {"n_onbeantwoordbaar": n_stil,
                          "n_beantwoordbaar": n_antwoord}

    uit["_voorbeelden"] = dict(voorbeelden)
    uit["_seconden"] = round(time.time() - t0)
    uit["_checkpoint"] = str(checkpoint)
    uit["_stap"] = ck.get("stap", 0)
    return uit


def toon(r: dict) -> None:
    print(f"\n{'='*70}\nTAKEN  |  {Path(r['_checkpoint']).parent.name}  "
          f"stap {r['_stap']:,}\n{'='*70}")

    if "extractief" in r:
        e = r["extractief"]
        print(f"\nExtractief (leesbegrip, vergelijkbaar met SQuAD-nl, "
              f"referentie {REFERENTIE['SQuAD-nl']:.0f})")
        print(f"  token-F1            {100*e['f1']:>6.1f}   <- dit is het getal dat telt")
        print(f"  exact goed          {100*e['exact']:>6.1f}")
        print(f"  onterecht gezwegen  {100*e['onterecht_stil']:>6.1f}   (lager is beter, "
              f"het antwoord stond er gewoon)")
        print(f"  n = {e['n']}")

    if "onthouding" in r:
        o = r["onthouding"]
        print(f"\nOnthouding (het doel van dit project)")
        print(f"  terecht gezwegen    {100*o['terecht_stil']:>6.1f}   (hoger is beter)")
        if "n_beantwoordbaar" in o:
            print(f"  onterecht gezwegen  {100*o['onterecht_stil']:>6.1f}   "
                  f"(lager is beter, op de antwoordbare helft van dezelfde paren)")
            print(f"  token-F1 daarop     {100*o['f1']:>6.1f}")
            print(f"  n = {o['n']}  ({o['n_onbeantwoordbaar']} onbeantwoordbaar, "
                  f"{o['n_beantwoordbaar']} beantwoordbaar)")
        else:
            print(f"  n = {o['n']}")
        # De twee helften tegen elkaar. Een model dat altijd zwijgt haalt 100%
        # terecht en 100% onterecht; het verschil is de enige eerlijke lezing.
        # Sinds de paren bestaan komt dat verschil uit dezelfde vragen met
        # dezelfde instructievorm, en meet het dus echt het onderscheid en
        # niet het verschil tussen twee soorten voorbeelden.
        if "n_beantwoordbaar" in o:
            netto = o["terecht_stil"] - o["onterecht_stil"]
            bron = "binnen dezelfde paren"
        elif "extractief" in r:
            netto = o["terecht_stil"] - r["extractief"]["onterecht_stil"]
            bron = "tegen de extractieve set"
        else:
            netto = None
        if netto is not None:
            print(f"  netto onderscheid   {100*netto:>6.1f}   (terecht min onterecht, "
                  f"{bron}; 0 betekent willekeur)")

    if "samenvatten" in r:
        s = r["samenvatten"]
        print(f"\nSamenvatten (vergelijkbaar met WikiLingua-nl, "
              f"referentie {REFERENTIE['WikiLingua-nl']:.0f})")
        print(f"  ROUGE-L             {100*s['rouge_l']:>6.1f}   <- dit is het getal dat telt")
        print(f"  exact goed          {100*s['exact']:>6.1f}   (irrelevant, staat er "
              f"voor de volledigheid)")
        print(f"  lengte              {s['lengte']:.0f} woorden tegen {s['lengte_goud']:.0f} "
              f"in het origineel")
        print(f"  n = {s['n']}")

    if "som" in r:
        z = r["som"]
        print("\nSommen (verifieerbaar: het laatste getal moet kloppen)")
        print(f"  goed gerekend       {100*z['goed']:>6.1f}   <- dit is het getal dat telt")
        print(f"  exact gelijk        {100*z['exact']:>6.1f}   (inclusief de formulering)")
        print(f"  token-F1            {100*z['f1']:>6.1f}")
        print(f"  n = {z['n']}")

    # De overige taken hebben geen eigen maatstaf en staan hier met F1, zodat
    # ze in elk geval zichtbaar zijn. Zonder dit werden zeven van de tien taken
    # gemeten en niet getoond.
    rest = [t for t in sorted(r) if not t.startswith("_")
            and t not in {"extractief", "onthouding", "samenvatten", "som"}]
    if rest:
        print("\nOverige taken (token-F1 op het antwoord)")
        for taak in rest:
            d = r[taak]
            stil = d.get("onterecht_stil")
            extra = f"   onterecht gezwegen {100*stil:>5.1f}" if stil is not None else ""
            print(f"  {taak:<14}{100*d.get('f1', 0):>6.1f}   n = {d['n']}{extra}")

    # De redenering staat er expliciet bij en telt niet mee in de score. Dat is
    # de enige manier om te zien of een goed antwoord ook goed beredeneerd was:
    # een model dat het juiste getal gokt en een model dat het uitrekent hebben
    # dezelfde F1 en zijn niet hetzelfde model.
    gedacht = {t: s.get("denkt", 0) for t, s in r.items()
               if isinstance(s, dict) and "denkt" in s}
    if any(gedacht.values()):
        print("\nDenken (telt niet mee in de scores hierboven)")
        for taak, frac in gedacht.items():
            lengte = r[taak].get("denklengte", 0)
            print(f"  {taak:<18} {100*frac:>5.1f}% met redenering, "
                  f"gemiddeld {lengte:.0f} woorden")

    for taak, vs in r["_voorbeelden"].items():
        print(f"\n  [{taak}]")
        for v in vs[:3]:
            if v.get("denken"):
                print(f"    denkt: {v['denken']}")
            print(f"    goud: {v['goud']}")
            print(f"    uit : {v['uit']}")
    print(f"\n  {r['_seconden']}s")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Boterham meten op de drie taken")
    p.add_argument("checkpoint")
    p.add_argument("--n", type=int, default=60, help="voorbeelden per taak")
    p.add_argument("--tokens", type=int, default=96, help="max nieuwe tokens")
    a = p.parse_args()

    resultaat = meet(a.checkpoint, a.n, a.tokens)
    toon(resultaat)
    pad = Path(a.checkpoint).parent / "taken.json"
    pad.write_text(json.dumps(resultaat, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  opgeslagen: {pad}")
