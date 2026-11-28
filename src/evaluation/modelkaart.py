"""De modelkaart bij een geexporteerd model, uit de cijfers van de run zelf.

Waarom dit een script is en geen bestand dat je met de hand bijwerkt: elke
regel hieronder is een getal dat ergens anders al staat, in `config.json`, in
`log.csv` of in `meta.json`. Met de hand overtypen betekent dat de kaart na de
tweede run niet meer klopt, en een modelkaart die niet klopt is erger dan geen
kaart, want er wordt op vertrouwd.

De YAML-kop is niet versiering. `datasets:` is wat de dataset en het model op
de Hub aan elkaar knoopt: het model verschijnt daardoor onder "Models trained
on this dataset" bij het corpus, en het corpus staat als bron op de modelpagina.
Dat werkt alleen als beide repo's openbaar zijn.

    python -m src.evaluation.modelkaart --uit export/boterham-0.5B
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

WORTEL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORTEL))

DATASET_REPO = "ToetsChecker-Research/beleg"


def _laatste_regel(pad: Path) -> dict[str, str]:
    """De laatste datarij van een log.csv, als dict. Leeg als er niets staat."""
    if not pad.exists():
        return {}
    with pad.open(encoding="utf-8", newline="") as f:
        rijen = list(csv.DictReader(f))
    return rijen[-1] if rijen else {}


def _json(pad: Path) -> dict:
    return json.loads(pad.read_text(encoding="utf-8")) if pad.exists() else {}


def _getal(d: dict, sleutel: str) -> float | None:
    try:
        w = float(d[sleutel])
    except (KeyError, TypeError, ValueError):
        return None
    return None if w != w else w  # nan eruit


def _mix_aandelen(budget: int) -> tuple[float, float] | None:
    """Het Nederlandse en Engelse aandeel dat bij dit budget getrokken is."""
    try:
        from src.data import mix
        per = _json(WORTEL / "data" / "bin" / "meta.json").get("tokens_per_bron")
        if not per or not budget:
            return None
        g = mix.begrensd(per, int(budget))
        en = sum(w for b, w in g.items() if b in mix.ENGELSE_VERDELING)
        return 1.0 - en, en
    except Exception:
        return None


def bouw(pretrain: Path, sft: Path, naam: str) -> str:
    pre_cfg, pre_log = _json(pretrain / "config.json"), _laatste_regel(pretrain / "log.csv")
    sft_cfg, sft_log = _json(sft / "config.json"), _laatste_regel(sft / "log.csv")
    meta = _json(WORTEL / "data" / "bin" / "meta.json")

    tokens = int(float(pre_log.get("tokens", 0) or 0))
    val_pre, val_sft = _getal(pre_log, "val_loss"), _getal(sft_log, "val_loss")
    tps = _getal(pre_log, "tokens_per_sec")
    aandelen = _mix_aandelen(tokens)

    kop = [
        "---",
        "language:",
        "  - nl",
        "  - en",
        "license: apache-2.0",
        "datasets:",
        f"  - {DATASET_REPO}",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "  - nederlands",
        "  - dutch",
        "  - pretrained",
        "---",
        "",
    ]

    r = [f"# {naam}", "",
         "Een Nederlandstalig taalmodel, getraind op uitsluitend rechtmatig",
         "verkregen materiaal: publiek domein en permissief gelicentieerde",
         "bronnen. Geen geschraapt web, geen destillatie uit een ander model.",
         "",
         "De dataset waarop het draait staat los gepubliceerd als",
         f"[`{DATASET_REPO}`](https://huggingface.co/datasets/{DATASET_REPO}),",
         "met per document de herkomst, de licentie en de ophaaldatum. Dat",
         "corpus is het eigenlijke product; een model veroudert binnen een jaar",
         "en een goed gedocumenteerde dataset niet.",
         "", "## Wat het is", ""]

    tabel = [("parameters", "488,3M (447,4M zonder embeddings)"),
             ("architectuur", "decoder-only, GQA, RoPE, SwiGLU, RMSNorm, QK-norm"),
             ("contextlengte", f"{pre_cfg.get('seq_len', 2048)} tokens"),
             ("vocabulaire", f"{meta.get('vocab_size', 32002):,} BPE, byte-level")]
    if tokens:
        tabel.append(("gezien tijdens pretraining", f"{tokens/1e9:.2f}B tokens"))
    if aandelen:
        tabel.append(("taalverdeling",
                      f"Nederlands {100*aandelen[0]:.1f}%, Engels {100*aandelen[1]:.1f}%"))
    if val_pre is not None:
        tabel.append(("val-loss na pretraining", f"{val_pre:.4f}"))
    if val_sft is not None:
        tabel.append(("val-loss na finetuning", f"{val_sft:.4f}"))

    r += ["| | |", "|---|---|"]
    r += [f"| {k} | {v} |" for k, v in tabel]

    r += ["", "## Hoe het getraind is", ""]
    if pre_cfg:
        per_stap = (pre_cfg.get("micro_batch", 0) * pre_cfg.get("grad_accum", 0)
                    * pre_cfg.get("seq_len", 0) * pre_cfg.get("wereldgrootte", 1))
        r += [f"Pretraining: {pre_cfg.get('max_steps', 0):,} stappen van "
              f"{per_stap:,} tokens, lr {pre_cfg.get('lr')}, schema "
              f"`{pre_cfg.get('schema')}` met {100*pre_cfg.get('decay_frac', 0):.0f}% afbouw, "
              f"AdamW, bf16.",
              ""]
    if tps:
        r += [f"Gedraaid op een enkele H100, gemeten {tps:,.0f} tokens per seconde.", ""]
    if sft_cfg:
        r += [f"Daarna gefinetuned op instructiedata die uit datzelfde corpus is "
              f"afgeleid, {sft_cfg.get('epochs', '?')} epochs, met het verlies alleen "
              f"op het antwoord.", ""]

    r += ["Alle taken in de instructiedata zijn afgeleid uit echte documenten en",
          "achteraf gecontroleerd: een extractief antwoord moet letterlijk in de",
          "context staan, een onthoudingsvoorbeeld moet aantoonbaar niet in de",
          "context staan, en een samenvatting moet korter zijn dan de bron. Wat",
          "niet te controleren viel is niet meegegaan.",
          "", "## Wat het niet kan", "",
          "Dit is een model van een halve miljard parameters, getraind op een",
          "budget in miljarden tokens waar vergelijkbare modellen er biljoenen",
          "zien. Verwacht geen brede wereldkennis en geen betrouwbare feiten over",
          "personen, datums of getallen zonder context erbij. Het is gebouwd om",
          "te werken met een document in de prompt, niet om uit het hoofd te",
          "antwoorden.",
          "",
          "Losse conversatie en creatief schrijven zitten nauwelijks in de",
          "trainingsdata, want daar bestaat geen rechtmatige Nederlandstalige",
          "bron van omvang voor. Dat is een bewuste keuze en geen omissie.",
          "", "## Licentie en herkomst", "",
          "Het model staat onder Apache 2.0. De onderliggende teksten zijn",
          "publiek domein (artikel 11 Auteurswet voor overheidspublicaties en",
          "rechtspraak) of permissief gelicentieerd (CC BY, CC BY-SA, CC0).",
          "Per document staat de herkomst in de datasheet bij de dataset.",
          ""]
    return "\n".join(kop + r)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uit", type=Path, default=WORTEL / "export" / "boterham-0.5B")
    p.add_argument("--pretrain", type=Path, default=WORTEL / "runs" / "boterham-0.5B")
    p.add_argument("--sft", type=Path, default=WORTEL / "runs" / "sft-0.5B")
    p.add_argument("--naam", default="boterham-0.5B")
    a = p.parse_args()

    a.uit.mkdir(parents=True, exist_ok=True)
    doel = a.uit / "README.md"
    doel.write_text(bouw(a.pretrain, a.sft, a.naam), encoding="utf-8")
    print(f"modelkaart geschreven: {doel} ({doel.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
