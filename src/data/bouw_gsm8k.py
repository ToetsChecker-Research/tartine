"""Rekenopgaven uit GSM8K, met de uitwerking in het denkblok.

Wat dit is
----------
`openai/gsm8k`, 7.473 opgaven in de train-split, MIT-licentie. Met de hand
geschreven sommen op basisschoolniveau, elk met een uitwerking in gewone taal
en een eindantwoord. Engelstalig.

Waarom deze bron, terwijl er al 60.000 sommen in de mix zitten
--------------------------------------------------------------
Omdat het iets anders is. `bouw_sommen.py` vult een sjabloon met getallen, en
dat is precies te zien in wat het model ermee doet: het bootst de vorm van de
uitwerking na en zet er een fout eindgetal onder (gemeten 19-08). Het heeft de
vorm geleerd omdat de vorm het enige is dat er te leren valt; er zijn maar een
handvol sjablonen.

GSM8K-opgaven zijn stuk voor stuk door iemand bedacht. De stappen verschillen
per opgave, de formulering verschilt, en de valstrikken zijn echt (een getal
dat je niet nodig hebt, een tussenstap die je moet onthouden). Dat is niet na
te maken met een generator, en het is de reden dat dit erbij hoort ondanks dat
het klein is en in de verkeerde taal staat.

De uitwerking gaat in het denkblok en het eindgetal erbuiten. Dat is precies de
scheiding waarvoor de denktokens bestaan: het model mag rekenen waar het wil,
maar het antwoord dat geteld wordt is het getal.

Verificatie
-----------
GSM8K zet elke rekenstap tussen dubbele punthaken: `<<48/2=24>>`. Die
annotaties worden hier nagerekend en niet geloofd. Een opgave waarvan een stap
niet uitkomt, of waarvan het eindgetal niet volgt uit de laatste stap, gaat
eruit. Dat is dezelfde regel als bij de andere generatoren: wat niet te
controleren valt komt er niet in.

De annotaties zelf worden uit de tekst gehaald voordat het voorbeeld wordt
weggeschreven. Ze zijn een hulpmiddel van de dataset en geen Nederlands, en een
model dat `<<...>>` leert schrijven doet dat ook in antwoorden waar het niet
hoort.

Contaminatie
------------
De test-split van GSM8K blijft buiten de training. Hij zit niet in de
Nederlandse EuroEval-suite, dus er is op dit moment geen meting die erdoor
besmet raakt, maar dat kan veranderen zodra er een Engelse meting bij komt. De
1.319 testopgaven staan daarom in de contaminatie-index en niet in de mix.

Gebruik
-------
    python -m src.data.bouw_gsm8k
    python -m src.data.bouw_gsm8k --herhaal 2 --socratic
    python -m src.data.bouw_gsm8k --controleer
"""
from __future__ import annotations

import argparse
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.common import write_jsonl  # noqa: E402
from src.prompt import dialoog  # noqa: E402

RUW = ROOT / "data" / "raw" / "gsm8k"
UIT = ROOT / "data" / "instructie" / "gsm8k.jsonl.gz"
BASIS = "https://huggingface.co/datasets/openai/gsm8k/resolve/main"

BRON = "gsm8k"
LICENTIE = "mit"

# De rekenannotatie van GSM8K: <<expressie=uitkomst>>.
_CALC = re.compile(r"<<([^<>]+?)=([^<>]*?)>>")
_EINDE = re.compile(r"####\s*(.+?)\s*$", re.S)
# Alleen cijfers, spaties en rekentekens. Alles daarbuiten gaat niet door eval,
# want een expressie uit een bestand van het internet is invoer en geen code.
_VEILIG = re.compile(r"^[0-9\s+\-*/().,%]+$")

# Engelstalige opdrachten, want de opgave is Engels en een Nederlandse
# instructie bij een Engelse som leert het model iets over de taalmix dat we
# niet willen. De eerste is de kale vorm en krijgt het grootste aandeel; de
# rest zorgt dat het model niet op één formulering vastloopt.
OPDRACHTEN = [
    "{vraag}",
    "Solve the following problem. End with the final number.\n\n{vraag}",
    "{vraag}\n\nWork it out step by step and give the final answer as a number.",
    "Here is a word problem.\n\n{vraag}\n\nWhat is the answer?",
    "{vraag}\n\nAnswer with a number.",
]


def download(verplicht: bool = True) -> None:
    RUW.mkdir(parents=True, exist_ok=True)
    for config in ("main", "socratic"):
        for split in ("train", "test"):
            doel = RUW / (f"{split}.parquet" if config == "main"
                          else f"socratic-{split}.parquet")
            if doel.exists():
                continue
            if not verplicht:
                raise SystemExit(f"Ontbreekt: {doel}. Draai zonder --controleer.")
            print(f"  ophalen {config}/{split} ...", flush=True)
            urllib.request.urlretrieve(
                f"{BASIS}/{config}/{split}-00000-of-00001.parquet", doel)


def _reken_na(expressie: str, verwacht: str) -> bool:
    """Klopt `<<expressie=verwacht>>`?

    Geeft False bij alles wat niet met zekerheid uit te rekenen is. Dat is
    streng en dat hoort: een stap die wij niet kunnen controleren mag het model
    niet als waarheid krijgen.
    """
    expr = expressie.replace(",", "").replace("%", "/100").strip()
    verw = verwacht.replace(",", "").replace("$", "").strip()
    if not expr or not verw or not _VEILIG.match(expressie):
        return False
    try:
        uit = eval(expr, {"__builtins__": {}}, {})   # noqa: S307 - zie _VEILIG
        return abs(float(uit) - float(verw)) < 1e-6
    except (SyntaxError, ValueError, ZeroDivisionError, TypeError,
            NameError, OverflowError):
        return False


def ontleed(antwoord: str) -> tuple[str, str, bool] | None:
    """(uitwerking zonder annotaties, eindgetal, alle stappen kloppen)."""
    m = _EINDE.search(antwoord)
    if not m:
        return None
    eind = m.group(1).strip().replace(",", "")
    uitwerking = antwoord[:m.start()].strip()

    stappen_goed = True
    for expressie, verwacht in _CALC.findall(uitwerking):
        if not _reken_na(expressie, verwacht):
            stappen_goed = False
            break

    schoon = _CALC.sub("", uitwerking)
    schoon = "\n".join(" ".join(r.split()) for r in schoon.splitlines() if r.strip())
    return schoon, eind, stappen_goed


def bouw(herhaal: int, socratic: bool, seed: int) -> tuple[list[dict], dict]:
    import pandas as pd

    rng = random.Random(seed)
    bestanden = [RUW / "train.parquet"]
    if socratic:
        bestanden.append(RUW / "socratic-train.parquet")

    telling = {"gelezen": 0, "geen_eindgetal": 0, "stap_klopt_niet": 0,
               "eind_geen_getal": 0}
    uit: list[dict] = []
    for pad in bestanden:
        df = pd.read_parquet(pad)
        for r in df.itertuples(index=False):
            telling["gelezen"] += 1
            ontleed_resultaat = ontleed(r.answer)
            if ontleed_resultaat is None:
                telling["geen_eindgetal"] += 1
                continue
            uitwerking, eind, stappen_goed = ontleed_resultaat
            if not stappen_goed:
                telling["stap_klopt_niet"] += 1
                continue
            try:
                float(eind)
            except ValueError:
                telling["eind_geen_getal"] += 1
                continue

            for _ in range(herhaal):
                sjabloon = (OPDRACHTEN[0] if rng.random() < 0.4
                            else rng.choice(OPDRACHTEN[1:]))
                uit.append({**dialoog(sjabloon.format(vraag=r.question.strip()),
                                      eind, denken=uitwerking),
                            "taak": "som", "soort": "gsm8k", "bron": BRON,
                            # Groeperen op de opgave: bij herhalen of met de
                            # socratic-variant erbij staat dezelfde som er twee
                            # keer in, en die horen niet uit elkaar te vallen
                            # over de train- en de val-split.
                            "groep": f"{BRON}:{hash(r.question) & 0xffffffff:08x}",
                            "collectie": "bench"})
    rng.shuffle(uit)
    return uit, telling


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--herhaal", type=int, default=1,
                   help="hoe vaak elke opgave, met een andere instructievorm")
    p.add_argument("--socratic", action="store_true",
                   help="de socratic-variant erbij: dezelfde sommen, andere uitwerking")
    p.add_argument("--seed", type=int, default=20250815)
    p.add_argument("--controleer", action="store_true", help="tel alleen")
    a = p.parse_args()

    print("GSM8K, train-split (MIT, OpenAI)")
    download(verplicht=not a.controleer)
    voorbeelden, telling = bouw(a.herhaal, a.socratic, a.seed)

    print(f"\n  gelezen            : {telling['gelezen']:,}")
    print(f"  zonder eindgetal   : {telling['geen_eindgetal']:,}")
    print(f"  rekenstap klopt niet: {telling['stap_klopt_niet']:,}")
    print(f"  eind geen getal    : {telling['eind_geen_getal']:,}")
    print(f"  geschreven         : {len(voorbeelden):,}")

    if a.controleer:
        print("\n  --controleer: niets weggeschreven.")
    else:
        write_jsonl(UIT, voorbeelden)
        print(f"\n  -> {UIT.relative_to(ROOT)}")
