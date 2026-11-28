"""Laat in een oogopslag zien waar alles staat.

    python status.py            eenmalig
    python status.py --volg     ververst elke 10 seconden

Toont per onderdeel of het draait, hoe ver het is en hoe lang het nog duurt.
Alles wordt afgeleid uit bestanden op schijf, dus je kunt dit draaien zonder
iets te verstoren, ook vanuit een tweede terminal terwijl er runs bezig zijn.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data" / "corpus"
SCHOON = ROOT / "data" / "schoon"
STATE = ROOT / "data" / "state"
BIN = ROOT / "data" / "bin"
RUNS = ROOT / "runs"

# Hoeveel er per bron te halen valt, zodat een percentage betekenis heeft.
TE_HALEN = {
    "wikipedia": 698_791, "rechtspraak": 600_000, "handelingen": 62_001,
    "kamerdebatten": 1_458,   # Eindpublicaties bij opendata.tweedekamer.nl
    "kamervragen": 91_273, "kamervragen_open": 67_669, "kamerstukken": 341_368,
    "staatsblad": 49_623, "staatscourant": 851_480, "wetten": 7_267_175,
}


def _mb(p: Path) -> float:
    try:
        return p.stat().st_size / 1e6
    except OSError:
        return 0.0


def _duur(s: float) -> str:
    if s < 60:
        return f"{s:.0f}s"
    if s < 3600:
        return f"{s/60:.0f}m"
    if s < 86400:
        return f"{s/3600:.1f}u"
    return f"{s/86400:.1f}d"


def _kop(t: str) -> None:
    print(f"\n\033[1m{t}\033[0m" if sys.stdout.isatty() else f"\n{t}")
    print("-" * 70)


# --------------------------------------------------------------------------

def processen() -> list[str]:
    """Draaiende python-processen van dit project, met hun commando."""
    try:
        uit = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" "
             "| Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True, timeout=25).stdout
    except Exception:
        return []
    regels = []
    for r in uit.splitlines():
        r = r.strip()
        if not r or "status.py" in r:
            continue
        for merk in ("fetch_koop", "fetch_rechtspraak", "fetch_wikimedia",
                     "bouw_corpus", "werker_shard", "tokenize_corpus",
                     "build_tokenizer", "train.py", "haal_alles_op",
                     "bouw_onthouding", "bouw_instructie"):
            if merk in r:
                regels.append(merk)
                break
    return regels


def toon_processen() -> None:
    _kop("DRAAIENDE PROCESSEN")
    p = processen()
    if not p:
        print("  niets actief")
        return
    from collections import Counter
    for naam, n in Counter(p).most_common():
        print(f"  {naam:<22} {n:>3}x")


def toon_ophalen() -> None:
    _kop("DATA OPHALEN")
    ledgers = sorted(STATE.glob("*.ids"))
    if not ledgers:
        print("  nog niets opgehaald")
        return
    print(f"  {'bron':<20}{'binnen':>10}{'doel':>12}{'':>4}{'bestand':>10}{'laatst':>10}")
    for lg in ledgers:
        bron = lg.stem.replace("koop_", "")
        try:
            n = sum(1 for _ in lg.open(encoding="utf-8"))
        except OSError:
            n = 0
        doel = TE_HALEN.get(bron, 0)
        pct = f"{100*n/doel:5.1f}%" if doel else "     "
        bestand = CORPUS / f"{bron}.jsonl.gz"
        # De fetchers schrijven pas na elke 500 documenten weg. Bij een bron die
        # door throttling op een document per seconde loopt zit daar dus ruim
        # acht minuten tussen, en dan is "twee minuten niets geschreven" geen
        # teken van stilstand. Vandaar een ruime drempel.
        laatst = max((bestand.stat().st_mtime if bestand.exists() else 0),
                     lg.stat().st_mtime)
        oud = time.time() - laatst
        merk = "actief" if oud < 900 else _duur(oud) + " stil"
        print(f"  {bron:<20}{n:>10,}{doel:>12,}{pct:>8}{_mb(bestand):>9.0f}M{merk:>10}")


def toon_tempo() -> None:
    """Het tempo dat per bron is teruggevonden, en hoe vaak er geweigerd werd.

    Zonder dit is niet te zien of een bron langzaam is omdat de server knijpt of
    omdat er iets aan onze kant vastzit. Dat onderscheid kostte een avond.
    """
    pad = STATE / "tempo.json"
    if not pad.exists():
        return
    try:
        d = json.loads(pad.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    if not d:
        return
    _kop("GELEERD TEMPO PER BRON")
    print(f"  {'bron':<24}{'verzoeken/s':>13}{'gelukt':>12}{'geweigerd':>12}{'':>3}{'bijgewerkt':>18}")
    for bron, v in sorted(d.items()):
        print(f"  {bron:<24}{v.get('rps', 0):>13.1f}{v.get('gelukt', 0):>12,}"
              f"{v.get('geweigerd', 0):>12,}{'':>3}{v.get('bijgewerkt', '?'):>18}")


def toon_corpusbouw() -> None:
    delen = sorted(STATE.glob("delen/deel-*.json"))
    if not delen:
        return
    _kop("CORPUS BOUWEN")
    klaar = totaal = 0
    for f in delen:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        klaar += bool(d.get("klaar"))
        totaal += d.get("uit", 0)
    ruw = sum(1 for _ in CORPUS.glob("*.jsonl.gz"))
    print(f"  {len(delen)} werkers, {klaar} klaar")
    print(f"  {totaal:,} documenten verwerkt uit {ruw} bronbestanden")
    log = STATE / "build2.log"
    if not log.exists():
        log = STATE / "build.log"
    if log.exists():
        print(f"  laatste regel: {_laatste_regel(log)}")


def _laatste_regel(pad: Path, n: int = 1) -> str:
    try:
        tekst = pad.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return "?"
    regels = [r.strip() for r in tekst.replace("\r", "\n").split("\n") if r.strip()]
    return regels[-n] if regels else "(leeg)"


def toon_corpus() -> None:
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        return
    _kop("SCHOON CORPUS")
    rapport = STATE / "corpus_rapport.json"
    print(f"  {len(shards)} shards, {sum(_mb(s) for s in shards):,.0f} MB")
    if rapport.exists():
        r = json.loads(rapport.read_text(encoding="utf-8"))
        print(f"  {r['documenten']:,} documenten | ~{r['geschatte_tokens']/1e6:,.0f}M tokens")
        d = r.get("decontaminatie", {})
        if d.get("actief"):
            print(f"  decontaminatie: {d['verwijderd']:,} besmet verwijderd "
                  f"({100*d['verwijderd']/max(d['gecontroleerd'],1):.3f}%)")
        for bron, c in sorted(r["bronnen"].items(),
                              key=lambda x: -x[1].get("definitief", 0)):
            print(f"      {bron:<16}{c.get('definitief',0):>9,} docs"
                  f"{int(c.get('tekens',0)/3.6/1e6):>8,}M tokens")


def toon_bins() -> None:
    meta = BIN / "meta.json"
    if not meta.exists():
        return
    _kop("TOKENSTROMEN")
    m = json.loads(meta.read_text(encoding="utf-8"))

    # Zijn de bins ouder dan het corpus? Dan train je op verouderde data terwijl
    # er nieuwe klaarstaat. Dat is stil en duur: je merkt het pas als je je
    # afvraagt waarom het model niets van je nieuwste bron weet.
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if shards and meta.stat().st_mtime < max(s.stat().st_mtime for s in shards):
        print("  \033[33mVEROUDERD\033[0m: het corpus is nieuwer dan deze bins."
              if sys.stdout.isatty() else
              "  VEROUDERD: het corpus is nieuwer dan deze bins.")
        print("     draai opnieuw:  python src/build_tokenizer.py"
              "  &&  python -m src.data.tokenize_corpus")

    print(f"  train {m['train_tokens']:,} tokens | val {m['val_tokens']:,} | "
          f"vocab {m['vocab_size']:,}")
    for bron, n in sorted(m.get("tokens_per_bron", {}).items(), key=lambda x: -x[1]):
        aandeel = m.get("mengverhouding", {}).get(bron)
        extra = f"  -> {100*aandeel:.0f}% in de mix" if aandeel else ""
        print(f"      {bron:<16}{n:>14,}{extra}")


def toon_training() -> None:
    runs = [d for d in RUNS.glob("*") if (d / "log.csv").exists()] if RUNS.exists() else []
    if not runs:
        return
    _kop("TRAINING")
    import csv
    for d in sorted(runs, key=lambda x: -x.stat().st_mtime):
        with (d / "log.csv").open(encoding="utf-8") as f:
            rijen = list(csv.DictReader(f))
        if not rijen:
            continue
        r = rijen[-1]
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8")) \
            if (d / "config.json").exists() else {}
        # finetune.py logt geen max_steps in config.json en geen tokenteller: het
        # aantal stappen volgt daar uit epochs maal batches, en de kolom heet
        # 'epoch'. Alles hieronder valt dus terug op wat er wel in staat.
        stap = int(r["stap"])
        maxstap = cfg.get("max_steps") or 0
        tps = float(r["tokens_per_sec"] or 0)
        per_stap = (cfg.get("micro_batch", 4) * cfg.get("seq_len", 1024)
                    if "micro_batch" in cfg else cfg.get("micro_tokens", 2048))
        per_stap *= cfg.get("grad_accum", 32)
        resterend = (maxstap - stap) * per_stap / tps if tps and maxstap else 0
        oud = time.time() - (d / "log.csv").stat().st_mtime
        print(f"  {d.name}{'  (finetuning)' if cfg.get('epochs') else ''}")
        gezien = (f"{int(r['tokens'])/1e6:,.0f}M tokens gezien" if r.get("tokens")
                  else f"epoch {r.get('epoch', '?')} van {cfg.get('epochs', '?')}")
        if maxstap:
            print(f"      stap {stap:,}/{maxstap:,}  "
                  f"({100*stap/maxstap:.1f}%)  {gezien}")
        else:
            print(f"      stap {stap:,}  {gezien}")
        print(f"      loss {r['train_loss']}  val {r['val_loss']}  "
              f"{tps:,.0f} tok/s  {r['vram_gb']} GB")
        print(f"      nog ~{_duur(resterend)}   "
              f"{'ACTIEF' if oud < 120 else f'{_duur(oud)} stil'}")


def toon_schijf() -> None:
    _kop("SCHIJFRUIMTE")
    for naam, pad in [("ruwe bronnen", CORPUS), ("schoon corpus", SCHOON),
                      ("tokenstromen", BIN), ("werkbestanden", STATE),
                      ("checkpoints", RUNS)]:
        if not pad.exists():
            continue
        n = sum(f.stat().st_size for f in pad.rglob("*") if f.is_file()) / 1e9
        print(f"  {naam:<18}{n:>8.2f} GB")


def alles() -> None:
    print("=" * 70)
    print(f"BOTERHAM   {time.strftime('%H:%M:%S')}")
    print("=" * 70)
    toon_processen()
    toon_ophalen()
    toon_tempo()
    toon_corpusbouw()
    toon_corpus()
    toon_bins()
    toon_training()
    toon_schijf()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Status van alle Boterham-processen")
    p.add_argument("--volg", action="store_true", help="ververs elke 10 seconden")
    p.add_argument("--interval", type=int, default=10)
    a = p.parse_args()
    if a.volg:
        try:
            while True:
                os.system("cls" if os.name == "nt" else "clear")
                alles()
                print(f"\n(ververst elke {a.interval}s, Ctrl+C om te stoppen)")
                time.sleep(a.interval)
        except KeyboardInterrupt:
            pass
    else:
        alles()
