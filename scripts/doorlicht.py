"""Doorlichting: zoekt de rommel in het corpus die de filters niet kennen.

Waarom dit bestaat
------------------
`bouw_corpus.py` rapporteert hoeveel documenten er per filter sneuvelden. Dat
zegt hoe vaak de filters raak schoten en niets over wat er langs is gekomen. De
kopregels die in 69,5% van de Wikipedia-documenten bleven staan zijn precies dat
verschil: geen filter keek ernaar, dus geen teller klaagde.

Deze doorlichting kijkt de andere kant op. Per bron een steekproef, en dan zes
signalen die elk op een bekende soort rommel wijzen:

  kopregel      dezelfde eerste regel in veel documenten van dezelfde bron
  sjabloonregel een regel die in meer dan 5% van de documenten voorkomt
  ocr           losse letters met spaties ertussen ("g e m e e n t e")
  pii           e-mailadres, telefoonnummer of IBAN die de redactie miste
  herhaling     hetzelfde blok tekst twee keer in één document
  kaal          bijna alleen cijfers, leestekens of hoofdletters

Elk signaal is een verhouding met een steekproefomvang, en geen oordeel. Een
sjabloonregel in het Staatsblad ("Wij Willem-Alexander, bij de gratie Gods")
hoort erbij; dezelfde regel in Wikipedia is een fout. De uitkomst is dus een
lijst om naar te kijken, en de plek om iets aan te doen is `src/data/clean.py`.

Gebruik
-------
    python scripts/doorlicht.py                        # data/schoon
    python scripts/doorlicht.py --map data/schoon-vorig-25-08 --per-bron 5000
    python scripts/doorlicht.py --bron wikipedia --toon 20
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.common import read_jsonl  # noqa: E402

SCHOON = ROOT / "data" / "schoon"

# Losse letters met spaties ertussen, minstens vijf achter elkaar. Dat is de
# handtekening van letterherkenning op gesperde druk, en het is in gewone tekst
# vrijwel onmogelijk.
OCR = re.compile(r"(?:\b\w \b){5,}")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}")
# Een Nederlands telefoonnummer heeft er precies tien. Zonder die eis meldde
# deze doorlichting op 05-09-2026 een lek van 15,5% bij rijksoverheid, en dat
# bleek de datum "04-12-2025" te zijn. Een controle die zelf vals alarm geeft is
# erger dan geen controle, want dan gaat er tijd naar een fout die er niet is.
TELEFOON = re.compile(r"\b0[1-9][\d\s-]{7,12}\b")
DATUM = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b")
IBAN = re.compile(r"\bNL\d{2}[A-Z]{4}\d{10}\b")
# Placeholders van de eigen redactie tellen niet als lek; die horen er te staan.
PLACEHOLDER = re.compile(r"\[[A-Z]{2,12}\]")


def _echte_treffer(patroon: re.Pattern, naam: str, tekst: str) -> str | None:
    """De eerste treffer die geen datum en geen dossiernummer is.

    Alleen bij telefoonnummers is er iets te wegen. Een e-mailadres en een IBAN
    hebben genoeg vorm om zichzelf te bewijzen; een reeks cijfers heeft dat niet
    en lijkt in een vonnis op een zaaknummer.
    """
    for m in patroon.finditer(tekst):
        ruw = m.group()
        if naam != "telefoon":
            return ruw
        if DATUM.fullmatch(ruw.strip()):
            continue
        if len(re.sub(r"\D", "", ruw)) != 10:
            continue
        return ruw
    return None


def kaal(tekst: str) -> bool:
    if not tekst:
        return True
    letters = sum(c.isalpha() for c in tekst)
    return letters / len(tekst) < 0.5


def herhaald_blok(tekst: str, blok: int = 200) -> bool:
    """Staat er een stuk van 200 tekens twee keer in?"""
    if len(tekst) < 3 * blok:
        return False
    gezien = set()
    for i in range(0, len(tekst) - blok, blok // 2):
        stuk = tekst[i:i + blok]
        if stuk in gezien:
            return True
        gezien.add(stuk)
    return False


def doorlicht(bron_map: Path, per_bron: int, alleen: str | None) -> dict:
    bestanden = sorted(bron_map.glob("*.jsonl.gz"))
    if not bestanden:
        raise SystemExit(f"Geen shards in {bron_map}.")

    tel: dict[str, Counter] = defaultdict(Counter)
    eerste: dict[str, Counter] = defaultdict(Counter)
    regels: dict[str, Counter] = defaultdict(Counter)
    voorbeeld: dict[tuple[str, str], str] = {}

    for pad in bestanden:
        for doc in read_jsonl(pad):
            bron = (doc.get("source") or "?").split(":")[0]
            if alleen and bron != alleen:
                continue
            if tel[bron]["n"] >= per_bron:
                continue
            tekst = doc.get("text") or ""
            t = tel[bron]
            t["n"] += 1
            lijnen = [r.strip() for r in tekst.split("\n") if r.strip()]
            if lijnen:
                eerste[bron][lijnen[0][:120]] += 1
                # Alleen regels van enige lengte: "1." en "Artikel" zeggen niets.
                for r in set(lijnen):
                    if 25 <= len(r) <= 200:
                        regels[bron][r[:200]] += 1
            if OCR.search(tekst[:20_000]):
                t["ocr"] += 1
                voorbeeld.setdefault((bron, "ocr"), OCR.search(tekst[:20_000]).group()[:90])
            schoon = PLACEHOLDER.sub(" ", tekst[:20_000])
            for naam, patroon in (("email", EMAIL), ("telefoon", TELEFOON),
                                  ("iban", IBAN)):
                m = _echte_treffer(patroon, naam, schoon)
                if m:
                    t["pii"] += 1
                    voorbeeld.setdefault((bron, "pii"), f"{naam}: {m[:40]}")
                    break
            if herhaald_blok(tekst[:60_000]):
                t["herhaling"] += 1
            if kaal(tekst[:5_000]):
                t["kaal"] += 1
                voorbeeld.setdefault((bron, "kaal"), tekst[:90].replace("\n", " "))

    uit = {}
    for bron, t in tel.items():
        n = t["n"]
        kop, kop_n = (eerste[bron].most_common(1) or [("", 0)])[0]
        sjabloon = [(r, c) for r, c in regels[bron].most_common(8) if c > 0.05 * n]
        uit[bron] = {
            "n": n,
            "ocr": t["ocr"] / n, "pii": t["pii"] / n,
            "herhaling": t["herhaling"] / n, "kaal": t["kaal"] / n,
            "kopregel": kop_n / n, "kopregel_tekst": kop,
            "sjabloon": [(r, c / n) for r, c in sjabloon],
            "voorbeelden": {k[1]: v for k, v in voorbeeld.items() if k[0] == bron},
        }
    return uit


def toon(uit: dict, toon_n: int) -> None:
    print(f"\n{'bron':22s} {'n':>7s} {'ocr':>7s} {'pii':>7s} {'herhaal':>8s} "
          f"{'kaal':>7s} {'kopregel':>9s}")
    for bron, r in sorted(uit.items(), key=lambda kv: -kv[1]["n"]):
        print(f"{bron:22s} {r['n']:>7d} {r['ocr']:>6.1%} {r['pii']:>6.1%} "
              f"{r['herhaling']:>7.1%} {r['kaal']:>6.1%} {r['kopregel']:>8.1%}")

    print("\nWaar je naar moet kijken, per bron:")
    for bron, r in sorted(uit.items(), key=lambda kv: -kv[1]["n"]):
        regels = []
        if r["kopregel"] > 0.10 and r["kopregel_tekst"]:
            regels.append(f"  kopregel in {r['kopregel']:.0%}: "
                          f"{r['kopregel_tekst'][:90]!r}")
        for tekst, deel in r["sjabloon"][:toon_n]:
            regels.append(f"  regel in {deel:.0%}: {tekst[:90]!r}")
        for soort, vb in r["voorbeelden"].items():
            if r[soort] > 0.02:
                regels.append(f"  {soort} ({r[soort]:.1%}), bijvoorbeeld: {vb!r}")
        if regels:
            print(f"\n{bron}  (n={r['n']})")
            print("\n".join(regels))


def main() -> None:
    p = argparse.ArgumentParser(description="Zoek rommel die de filters missen")
    p.add_argument("--map", type=Path, default=SCHOON)
    p.add_argument("--per-bron", type=int, default=3000,
                   help="hoeveel documenten per bron in de steekproef")
    p.add_argument("--bron", default=None, help="alleen deze bron")
    p.add_argument("--toon", type=int, default=5,
                   help="hoeveel sjabloonregels per bron")
    a = p.parse_args()
    bron_map = a.map if a.map.is_absolute() else ROOT / a.map
    toon(doorlicht(bron_map, a.per_bron, a.bron), a.toon)


if __name__ == "__main__":
    main()
