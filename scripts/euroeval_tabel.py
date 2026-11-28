"""Leest `euroeval_benchmark_results.jsonl` en zet er een tabel van.

Bestaansreden: het bestand dat EuroEval schrijft is één JSON-regel per
combinatie van model en dataset, met de scores drie niveaus diep in
`evaluation_results[].score_details.score`. Dat is prima om te bewaren en
onleesbaar om twee checkpoints mee te vergelijken, en vergelijken is precies
wat er na elke finetuning gebeurt.

Elke gerapporteerde score hoort uit een commando te komen dat in de repo staat.
Dit is dat commando:

    python scripts/euroeval_tabel.py
    python scripts/euroeval_tabel.py --model boterham-sft-v3
    python scripts/euroeval_tabel.py --bestand euroeval_benchmark_results.jsonl

Staat een model twee keer met dezelfde dataset in het bestand, dan telt de
laatste meting; de oudere wordt genoemd zodat het niet stilletjes gebeurt.

Let op bij het lezen: MCC loopt van -100 tot 100 met 0 als gokniveau, de rest
van 0 tot 100. Een MCC vlak onder nul is dus geen ramp maar ruis rond gokken,
en accuracy van 25% op een vraag met vier keuzes is hetzelfde nieuws.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# De maat die per taak vooropstaat, in de volgorde waarop we rapporteren. De
# tweede maat gaat mee omdat hij bij drie van de vier taken het getal is dat
# uitlegt wat de eerste doet: MCC zonder accuracy verbergt of het model gokt of
# niets bruikbaars teruggeeft.
TAKEN = [
    ("mmlu-nl", ["test_mcc", "test_accuracy"]),
    ("scala-nl", ["test_mcc", "test_macro_f1"]),
    ("squad-nl", ["test_f1", "test_em"]),
    # De maatnamen van EuroEval 18 voor samenvatten zijn `test_chr_f3pp` en
    # `test_chr_f4pp`, niet `test_chrf3++`. Dat scheelt: met de verkeerde naam
    # vindt deze tabel niets en drukt hij een lege regel af zonder te klagen,
    # en dan lijkt een gemeten taak ongemeten.
    ("wiki-lingua-nl", ["test_chr_f3pp", "test_chr_f4pp"]),
    # De drie taken die TNO ook meet (GPTNL-DEL-4002, figuur 21), sinds
    # 07-11-2026 erbij. CoNLL-nl: TNO rapporteert micro-F1 zonder MISC.
    ("dbrd", ["test_mcc", "test_macro_f1"]),
    ("conll-nl", ["test_micro_f1_no_misc", "test_micro_f1"]),
    ("hellaswag-nl", ["test_mcc", "test_accuracy"]),
]


def lees(pad: Path) -> dict:
    """model -> dataset -> {maat: (score, ondergrens, bovengrens, mislukt)}."""
    per_model: dict[str, dict[str, dict]] = defaultdict(dict)
    tijden: dict[tuple[str, str], str] = {}
    dubbel: list[str] = []

    for regel in pad.read_text(encoding="utf-8").splitlines():
        if not regel.strip():
            continue
        d = json.loads(regel)
        model = d["model_info"]["name"]
        dataset = d["eval_library"]["additional_details"]["dataset"]
        moment = d["evaluation_timestamp"]

        eerder = tijden.get((model, dataset))
        if eerder is not None:
            dubbel.append(f"{model} / {dataset}: {eerder} overschreven door {moment}")
            if eerder > moment:      # ouder dan wat er al staat, dus overslaan
                continue
        tijden[(model, dataset)] = moment

        maten = {}
        for res in d["evaluation_results"]:
            s = res["score_details"]
            ci = s.get("uncertainty", {}).get("confidence_interval", {})
            maten[res["evaluation_name"]] = (
                s["score"], ci.get("lower"), ci.get("upper"),
                float(s.get("details", {}).get("num_failed_instances", 0)),
            )
        per_model[model][dataset] = {"maten": maten, "moment": moment}

    return {"per_model": dict(per_model), "dubbel": dubbel}


def toon(per_model: dict, alleen: str | None) -> None:
    modellen = [m for m in per_model if alleen is None or alleen in m]
    if not modellen:
        print("Geen model gevonden" + (f" met '{alleen}'." if alleen else "."))
        return

    for model in sorted(modellen):
        print(f"\n{model}")
        print(f"{'taak':<16}{'maat':<16}{'score':>9}{'95%-interval':>22}{'mislukt':>10}")
        print("-" * 73)
        for dataset, maten in TAKEN:
            gemeten = per_model[model].get(dataset)
            if gemeten is None:
                print(f"{dataset:<16}{'-':<16}{'niet gemeten':>9}")
                continue
            ontbreekt = [m for m in maten if m not in gemeten["maten"]]
            if ontbreekt:
                # Een maat die niet gevonden wordt is bijna altijd een naam die
                # in EuroEval anders heet, en dat hoort te schreeuwen in plaats
                # van een lege regel af te drukken.
                print(f"{dataset:<16}{'LET OP':<16}"
                      f"{'onbekende maat: ' + ', '.join(ontbreekt):>9}"
                      f"   gemeten: {', '.join(gemeten['maten'])}")
            for maat in maten:
                waarde = gemeten["maten"].get(maat)
                if waarde is None:
                    continue
                score, laag, hoog, mislukt = waarde
                interval = f"[{laag:.2f}, {hoog:.2f}]" if laag is not None else ""
                naam = maat.removeprefix("test_")
                print(f"{dataset:<16}{naam:<16}{score:>9.2f}{interval:>22}"
                      f"{mislukt:>10.0f}")
        momenten = sorted(v["moment"] for v in per_model[model].values())
        print(f"gemeten {momenten[0][:16]} tot {momenten[-1][:16]} (UTC)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--bestand", default=str(ROOT / "euroeval_benchmark_results.jsonl"))
    p.add_argument("--model", default=None, help="filter op (deel van) de modelnaam")
    a = p.parse_args()

    pad = Path(a.bestand)
    if not pad.exists():
        raise SystemExit(f"Niet gevonden: {pad}")

    gelezen = lees(pad)
    toon(gelezen["per_model"], a.model)
    for regel in gelezen["dubbel"]:
        print(f"\nLet op, dubbele meting: {regel}")
