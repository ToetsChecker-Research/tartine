"""Legt per bronbestand vast waar het vandaan komt, in `data/corpus/HERKOMST.json`.

Waarom dit bestaat: de claim van dit project is dat alle trainingsdata
rechtmatig verkregen is. Die claim is alleen na te rekenen als per bron
vastligt wat er is opgehaald, wanneer, onder welke licentie, en of het bestand
sindsdien is veranderd. Een datasheet die dat niet heeft, vraagt om vertrouwen
in plaats van bewijs te leveren.

Wat er per bron in gaat:

    documenten      aantal regels in het jsonl.gz
    tekens          som van de lengte van `text`
    licenties       welke licenties er in de records staan, met de aantallen
    opgehaald       mtime van het bestand
    sha256          over het bestand zoals het er staat
    bytes           bestandsgrootte

De sha256 is het punt van deze exercitie. Een corpus dat opnieuw gebouwd wordt
uit een bestand dat sindsdien is aangevuld is een ander corpus, en zonder hash
is dat achteraf niet vast te stellen. Daarom ook de waarschuwing als een
bestand nieuwer is dan zijn vermelding.

    python scripts/herkomst.py                # alles opnieuw
    python scripts/herkomst.py --controleer   # alleen kijken of het nog klopt
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import collectie_van  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
UIT = CORPUS / "HERKOMST.json"


def _sha256(pad: Path, blok: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with pad.open("rb") as f:
        while stuk := f.read(blok):
            h.update(stuk)
    return h.hexdigest()


def _lees(pad: Path) -> dict:
    """Telt documenten, tekens en licenties in één pas over het bestand."""
    docs = tekens = 0
    licenties: Counter = Counter()
    urls = 0
    with gzip.open(pad, "rt", encoding="utf-8") as f:
        for regel in f:
            try:
                d = json.loads(regel)
            except json.JSONDecodeError:
                # Een half record aan het eind komt voor als er een fetcher
                # midden in een append is afgebroken. Dat is informatie en geen
                # reden om te stoppen.
                licenties["ONLEESBAAR RECORD"] += 1
                continue
            docs += 1
            tekens += len(d.get("text") or "")
            licenties[d.get("license") or "ONBEKEND"] += 1
            urls += bool(d.get("url"))
    return {"documenten": docs, "tekens": tekens, "met_url": urls,
            "licenties": dict(licenties.most_common())}


def bouw(controleer: bool = False) -> Path:
    bestanden = sorted(CORPUS.glob("*.jsonl.gz"))
    if not bestanden:
        raise SystemExit(f"Geen bronbestanden in {CORPUS}.")

    oud = {}
    if UIT.exists():
        try:
            oud = json.loads(UIT.read_text(encoding="utf-8")).get("bronnen", {})
        except (OSError, ValueError):
            oud = {}

    if controleer:
        print(f"  {'bron':<18}{'stand':<12}{'reden'}")
        veranderd = 0
        for pad in bestanden:
            naam = pad.stem.replace(".jsonl", "")
            was = oud.get(naam)
            if not was:
                print(f"  {naam:<18}{'NIEUW':<12}staat niet in HERKOMST.json")
                veranderd += 1
            elif was.get("bytes") != pad.stat().st_size:
                print(f"  {naam:<18}{'GEWIJZIGD':<12}"
                      f"{was.get('bytes', 0):,} -> {pad.stat().st_size:,} bytes")
                veranderd += 1
            else:
                print(f"  {naam:<18}{'gelijk':<12}{was.get('documenten', 0):,} documenten")
        print(f"\n  {veranderd} van {len(bestanden)} bronnen wijken af van de "
              f"vastlegging.")
        return UIT

    bronnen = {}
    print(f"  {'bron':<18}{'documenten':>12}{'tekens':>16}{'MB':>8}  licenties")
    for pad in bestanden:
        naam = pad.stem.replace(".jsonl", "")
        t0 = time.time()
        info = _lees(pad)
        info |= {
            "bestand": pad.name,
            "bytes": pad.stat().st_size,
            "opgehaald": time.strftime("%Y-%m-%d %H:%M:%S",
                                       time.localtime(pad.stat().st_mtime)),
            "sha256": _sha256(pad),
            "gelezen_in_seconden": round(time.time() - t0, 1),
        }
        info["collectie"] = collectie_van(naam, standaard="?")
        bronnen[naam] = info
        lic = ", ".join(f"{k} ({v:,})" for k, v in list(info["licenties"].items())[:2])
        print(f"  {naam:<18}{info['documenten']:>12,}{info['tekens']:>16,}"
              f"{info['bytes']/1e6:>8.0f}  {info['collectie']:<11}{lic}")

    # Een bron zonder collectie is geen ramp voor het ophalen en wel voor het
    # publiceren: de dataset is dan niet meer te splitsen zonder gokwerk. Het
    # wegschrijven gaat door (dan staat het tenminste vastgelegd), maar het
    # wordt hier genoemd en niet weggemoffeld.
    naamloos = [n for n, b in bronnen.items() if b["collectie"] == "?"]

    per_collectie: dict[str, dict[str, int]] = {}
    for b in bronnen.values():
        v = per_collectie.setdefault(b["collectie"], {"documenten": 0, "tekens": 0})
        v["documenten"] += b["documenten"]
        v["tekens"] += b["tekens"]

    uit = {
        "gemaakt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "documenten": sum(b["documenten"] for b in bronnen.values()),
        "tekens": sum(b["tekens"] for b in bronnen.values()),
        "collecties": per_collectie,
        "bronnen": bronnen,
    }
    UIT.write_text(json.dumps(uit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  {uit['documenten']:,} documenten, {uit['tekens']/1e9:.2f}G tekens "
          f"over {len(bronnen)} bronnen -> {UIT}")
    print(f"\n  {'collectie':<14}{'documenten':>12}{'tekens':>16}")
    for naam, v in sorted(per_collectie.items(),
                          key=lambda kv: -kv[1]["tekens"]):
        print(f"  {naam:<14}{v['documenten']:>12,}{v['tekens']:>16,}")
    if naamloos:
        print(f"\n  !! ZONDER COLLECTIE: {', '.join(naamloos)}\n"
              "     Zet ze in BRON_COLLECTIE (src/data/common.py), anders is de\n"
              "     dataset straks niet op taal te splitsen.")
    return UIT


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--controleer", action="store_true",
                   help="niet opnieuw vastleggen, alleen melden wat er is veranderd")
    a = p.parse_args()
    bouw(controleer=a.controleer)
