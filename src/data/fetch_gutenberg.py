"""Haalt de Nederlandstalige boeken van Project Gutenberg op.

Alles op Gutenberg is publiek domein in de Verenigde Staten, en voor de
Nederlandse titels geldt dat hier net zo goed: het zijn werken waarvan de
auteur ruim zeventig jaar dood is. De licentiekop van Gutenberg zelf beperkt
alleen het gebruik van de merknaam, niet van de tekst.

Twee dingen die deze fetcher goed doet en een naïeve scraper niet:

  1. De catalogus eerst. Gutenberg publiceert een CSV met alle titels en hun
     taal. Daarmee halen we alleen de ruim duizend Nederlandse boeken op in
     plaats van de website af te struinen.

  2. De koppen eraf. Elk bestand begint met een licentieblok van Gutenberg zelf
     en eindigt ermee, samen goed voor een paar duizend woorden Engels per boek.
     Ongefilterd zou dat de meest herhaalde tekst in het hele corpus worden en
     zou het model hem uit zijn hoofd leren.

Gutenberg vraagt expliciet om niet te hameren op hun servers. We houden daarom
een rustig tempo aan en slaan over wat we al hebben.
"""

from __future__ import annotations

import csv
import io
import re
import sys
import time
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, STATE_DIR, Document, Progress, write_jsonl  # noqa: E402
from src.data.clean import normalize  # noqa: E402

BRON = "gutenberg"
LICENTIE = "publiek-domein"
CATALOGUS = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv.zip"
# De mirror levert de kale tekst zonder de omweg via de website.
TEKST = "https://www.gutenberg.org/ebooks/{id}.txt.utf-8"

# Het licentieblok van Gutenberg. De formulering verschilt per jaar, dus we
# knippen op de markering die er in alle varianten in staat.
_START = re.compile(r"\*\*\*\s*START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*?\*\*\*",
                    re.IGNORECASE | re.DOTALL)
_EIND = re.compile(r"\*\*\*\s*END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*",
                   re.IGNORECASE | re.DOTALL)
# Wat er soms nog na de startmarkering staat.
_PRODUCED = re.compile(r"^\s*(?:Produced by|E-?text prepared by|Transcribed from).*$",
                       re.IGNORECASE | re.MULTILINE)


def catalogus(sessie: requests.Session, taal: str = "nl") -> list[dict]:
    """De titels in één taal uit de officiële catalogus.

    Engels is een andere orde van grootte dan Nederlands: ruim zestigduizend
    titels tegen ruim duizend. Dat is met dit tempo dagen werk, dus gebruik
    `--doel` en laat het op de achtergrond lopen. Het is hervatbaar: wat al
    binnen is staat in `data/state/gutenberg*.ids` en wordt overgeslagen.
    """
    print("  catalogus ophalen...")
    r = sessie.get(CATALOGUS, timeout=120)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        naam = z.namelist()[0]
        rijen = list(csv.DictReader(io.StringIO(z.read(naam).decode("utf-8", "replace"))))
    uit = [r for r in rijen
           if r.get("Language", "").strip() == taal and r.get("Type") == "Text"]
    print(f"  {len(uit):,} titels in {taal!r} van {len(rijen):,} in de catalogus")
    return uit


def _kaal(tekst: str) -> str:
    """Haalt het licentieblok van Gutenberg weg."""
    m = _START.search(tekst)
    if m:
        tekst = tekst[m.end():]
    tekst = _EIND.split(tekst)[0]
    tekst = _PRODUCED.sub("", tekst)
    return tekst.strip()


def haal_op(doel: int | None = None, min_tekens: int = 2000,
            pauze: float = 1.5, taal: str = "nl") -> Path:
    """Haalt de boeken in één taal op.

    `taal="en"` schrijft naar de bron `gutenberg_en`, en dat is een andere
    collectie. Waarom Engels hier de moeite is: dit corpus kent geen verhalend
    proza. Alles wat erin zit is juridisch, parlementair, encyclopedisch of
    uitleggend, en een roman is geen van die vier. Dat register is in het
    Nederlands schaars (de DBNL-route ligt stil) en in het Engels ligt het
    gratis klaar.
    """
    bron = BRON if taal == "nl" else f"{BRON}_{taal}"
    sessie = requests.Session()
    sessie.headers["User-Agent"] = "boterham-corpus/1.0 (onderzoek; nl-taalmodel)"

    # In data/corpus/historisch en niet in data/corpus zelf: publiek domein
    # betekent hier ook pre-1955, en alles in data/corpus gaat mee in de
    # tokenizer. Zie src/data/fetch_dbnl.py voor de meting die daar aan ten
    # grondslag ligt. Meet deze bron met clean.archaisme_score() voordat je hem
    # een gewicht geeft in mix.py.
    uit_pad = CORPUS_DIR / "historisch" / f"{bron}.jsonl.gz"
    uit_pad.parent.mkdir(parents=True, exist_ok=True)
    gedaan_pad = STATE_DIR / f"{bron}.ids"
    gedaan = set()
    if gedaan_pad.exists():
        gedaan = set(gedaan_pad.read_text(encoding="utf-8").split())
    else:
        # Alleen als er nog niets gedaan is beginnen we met een leeg bestand;
        # anders vullen we aan.
        if uit_pad.exists():
            uit_pad.unlink()

    titels = catalogus(sessie, taal)
    if doel:
        titels = titels[:doel]

    naam_taal = {"nl": "Nederlands", "en": "Engels"}.get(taal, taal)
    print(f"\n[{bron}] Project Gutenberg, {naam_taal} (publiek domein)")
    prog = Progress(bron, total=len(titels))
    buffer: list[Document] = []
    gehouden = overgeslagen = mislukt = 0

    for rij in titels:
        boek_id = rij["Text#"].strip()
        prog.update(1)
        if boek_id in gedaan:
            overgeslagen += 1
            continue
        try:
            r = sessie.get(TEKST.format(id=boek_id), timeout=90)
            if r.status_code != 200:
                mislukt += 1
                continue
            r.encoding = "utf-8"
            tekst = normalize(_kaal(r.text), strip_html=False)
        except requests.RequestException:
            mislukt += 1
            continue
        finally:
            time.sleep(pauze)

        gedaan.add(boek_id)
        if len(tekst) < min_tekens:
            overgeslagen += 1
            continue

        titel = (rij.get("Title") or "").replace("\r\n", " ").strip()
        buffer.append(Document(
            id=f"pg{boek_id}", source=bron, license=LICENTIE,
            url=f"https://www.gutenberg.org/ebooks/{boek_id}",
            text=f"{titel}\n\n{tekst}" if titel else tekst,
            date=(rij.get("Issued") or "").strip(),
            meta={"titel": titel, "auteur": (rij.get("Authors") or "").strip()}))
        gehouden += 1

        if len(buffer) >= 25:
            write_jsonl(uit_pad, buffer, append=True)
            buffer.clear()
            gedaan_pad.write_text("\n".join(sorted(gedaan)), encoding="utf-8")

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    gedaan_pad.write_text("\n".join(sorted(gedaan)), encoding="utf-8")
    prog.done()
    print(f"  gehouden    : {gehouden:,}")
    print(f"  overgeslagen: {overgeslagen:,} (al binnen of te kort), {mislukt:,} mislukt")
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    from src.wakker import blijf_wakker

    blijf_wakker("boterham-download")
    p = argparse.ArgumentParser(description="Project Gutenberg (publiek domein)")
    p.add_argument("--doel", type=int, default=None, help="max titels")
    p.add_argument("--pauze", type=float, default=1.5, help="seconden tussen verzoeken")
    p.add_argument("--taal", default="nl",
                   help="taalcode uit de catalogus; 'en' schrijft gutenberg_en")
    a = p.parse_args()
    haal_op(doel=a.doel, pauze=a.pauze, taal=a.taal)
