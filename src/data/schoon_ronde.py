"""Laatste schoonmaak van een finetunemix, vlak voor het trainen.

De generatoren maken elk hun eigen deel, en pas in de mix is te zien wat er
over de delen heen misgaat. Nagemeten op `ronde2.jsonl.gz` (21-10-2026,
336.102 voorbeelden):

| probleem | omvang | gevolg zonder ingreep |
|---|---:|---|
| exact hetzelfde voorbeeld meer dan eens | 16.990 | sjabloontaken (som, opdracht, gesprek) wegen tot tien keer mee |
| één prompt met veel antwoorden | 23.534 | "Noem drie rivieren" met tientallen antwoorden; het model leert de vraag, niet de taak |
| vertaalpaar met andere getallen dan de bron | 263 | "Artikel 27" vertaald als "Article 28": een uitlijnfout in EUR-Lex |
| vraag uit de ijkset of de proefbatterij | 131 voorbeelden | de meting meet geheugen in plaats van vermogen |

Wat hier gebeurt, in deze volgorde, en per stap geteld per taak:

1. Exacte dubbelen eruit (zelfde prompt en zelfde antwoord).
2. Per prompt hooguit `MAX_PER_PROMPT` verschillende antwoorden. Een paar
   varianten zijn nuttig (er is niet één goede begroeting), tientallen niet.
3. Vertaalparen met een lengteverhouding buiten 0,4 tot 2,5, of met andere
   getallen dan de bron, eruit.
4. Alles wat op de ijkset of de proefbatterij lijkt eruit: dezelfde
   gebruikersvraag, of tien woorden op een rij uit een ijksettekst.

    python -m src.data.schoon_ronde data/instructie/ronde2.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MAX_PER_PROMPT = 3
VERHOUDING = (0.4, 2.5)
SHINGLE = 10
STAAT = ROOT / "data" / "state"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip(" .?!")


def gebruikersvraag(prompt: str) -> str:
    """De laatste gebruikersbeurt, zonder rolmarkeringen."""
    deel = prompt.rsplit("<|gebruiker|>", 1)[-1]
    return deel.split("<|boterham|>", 1)[0].strip()


def _woorden(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _shingles(s: str) -> set[int]:
    w = _woorden(s)
    return {hash(" ".join(w[i:i + SHINGLE])) for i in range(len(w) - SHINGLE + 1)}


def weerlijst() -> tuple[set[str], set[int]]:
    """(genormaliseerde vragen, shingles van teksten) die niet in training mogen."""
    from src.evaluation import ijkset
    vragen = {_norm(x["prompt"]) for x in ijkset.ITEMS}
    shingles: set[int] = set()
    for tekst in ijkset.TEKSTEN:
        shingles |= _shingles(tekst)
    proefpad = ROOT / "scripts" / "proef_taken.py"
    spec = importlib.util.spec_from_file_location("proef_taken", proefpad)
    proef = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proef)
    for x in proef.T:
        if x["prompt"]:
            vragen.add(_norm(x["prompt"]))
        for m in x["msgs"] or []:
            if m["role"] == "user":
                vragen.add(_norm(m["content"]))
    for tekst in (proef.TEKST_A, proef.TEKST_B, proef.TEKST_C, proef.HOWTO, proef.HOWTO2):
        shingles |= _shingles(tekst)
    return vragen, shingles


def _vertaalbron(vraag: str) -> str:
    """De te vertalen tekst: het langste blok dat geen opdracht is."""
    blokken = [b.strip() for b in vraag.split("\n\n") if b.strip()]
    opdracht = re.compile(r"vertaal|translat|dutch|engels|english|nederlands|hoe zeg je", re.I)
    kandidaten = [b for b in blokken if not (opdracht.search(b) and len(b) < 80)]
    return max(kandidaten or blokken, key=len)


def schoon(voorbeelden: list[dict]) -> tuple[list[dict], dict]:
    vragen, shingles = weerlijst()
    weg: dict[str, Counter] = defaultdict(Counter)
    gezien: set[tuple[str, str]] = set()
    per_prompt: Counter = Counter()
    uit = []
    for v in voorbeelden:
        taak = v.get("taak", "?")
        sleutel = (v["prompt"], v["antwoord"])
        if sleutel in gezien:
            weg["dubbel"][taak] += 1
            continue
        gezien.add(sleutel)
        if per_prompt[v["prompt"]] >= MAX_PER_PROMPT:
            weg["te_veel_varianten"][taak] += 1
            continue
        vraag = gebruikersvraag(v["prompt"])
        if taak == "vertalen":
            bron = _vertaalbron(vraag)
            doel = v["antwoord"].replace("<|einde|>", "").strip()
            r = len(doel) / max(len(bron), 1)
            if len(bron) >= 20 and not VERHOUDING[0] <= r <= VERHOUDING[1]:
                weg["vertaling_scheef"][taak] += 1
                continue
            # Een vertaling heeft dezelfde getallen als de bron. EUR-Lex lijnt
            # soms het verkeerde artikel uit ("Artikel 27" naast "Article 28"),
            # en dat valt alleen aan de getallen op, niet aan de lengte. Een
            # datum die anders geschreven is gaat hier ook uit; dat kost een
            # handvol goede paren en is het waard.
            if set(re.findall(r"\d+", bron)) != set(re.findall(r"\d+", doel)):
                weg["vertaling_getallen"][taak] += 1
                continue
        if _norm(vraag) in vragen or (shingles and not shingles.isdisjoint(_shingles(vraag))):
            weg["ijkset_of_proef"][taak] += 1
            continue
        per_prompt[v["prompt"]] += 1
        uit.append(v)
    rapport = {
        "in": len(voorbeelden), "uit": len(uit),
        "weg": {stap: dict(t.most_common()) for stap, t in weg.items()},
        "weg_totaal": {stap: sum(t.values()) for stap, t in weg.items()},
        "per_taak_uit": dict(Counter(v.get("taak", "?") for v in uit).most_common()),
        "instellingen": {"max_per_prompt": MAX_PER_PROMPT, "verhouding": VERHOUDING,
                         "shingle": SHINGLE},
    }
    return uit, rapport


def main() -> None:
    ap = argparse.ArgumentParser(description="Finetunemix ontdubbelen en de meetsets weren")
    ap.add_argument("bron", type=Path)
    ap.add_argument("--uit", type=Path, help="standaard <bron>-schoon.jsonl.gz")
    a = ap.parse_args()
    uit_pad = a.uit or a.bron.with_name(a.bron.name.replace(".jsonl.gz", "-schoon.jsonl.gz"))
    with gzip.open(a.bron, "rt", encoding="utf-8") as f:
        voorbeelden = [json.loads(r) for r in f]
    schone, rapport = schoon(voorbeelden)
    with gzip.open(uit_pad, "wt", encoding="utf-8") as f:
        for v in schone:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    rapport["bron"], rapport["doel"] = a.bron.name, uit_pad.name
    STAAT.mkdir(parents=True, exist_ok=True)
    (STAAT / f"schoon_{a.bron.name.split('.')[0]}.json").write_text(
        json.dumps(rapport, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {rapport['in']:,} in, {rapport['uit']:,} uit ({uit_pad.name})")
    for stap, n in rapport["weg_totaal"].items():
        print(f"    {stap:<20}{n:>8,}  " + ", ".join(
            f"{t} {k:,}" for t, k in list(rapport["weg"][stap].items())[:5]))


if __name__ == "__main__":
    main()
