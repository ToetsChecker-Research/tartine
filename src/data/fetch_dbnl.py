"""Zet de DBNL-export van publieke-domeinteksten om in ons corpusformaat.

DBNL levert TEI-XML in een zip. Wij lezen de XML-variant en niet de txt-variant,
om drie redenen: de structuur staat erin (alinea's, dichtregels, koppen), de
metadata staat erin (titel, jaar, titelcode), en het voorwerk, de noten en de
paginanummers zijn eruit te knippen in plaats van te moeten raden. Platte tekst
levert die drie dingen niet en je krijgt paginacijfers midden in een zin.

De export die wij gebruiken is door DBNL zelf al gefilterd op publiek domein,
dus per titel op sterfjaar filteren hoeft hier niet meer. Wat er wel gebeurt is
elke titel vastleggen met zijn titelcode en bron-URL, zodat de herkomst
controleerbaar blijft.

Let op bij het gebruik van deze bron. Dit is Nederlands van voor de
spellingherziening van 1947, met "Hoort vrienden een geval" en "zyn Vrouw". Een
flink deel is bovendien poëzie, met een zinsbouw die nergens in een moderne
benchmark voorkomt. De bron krijgt daarom zijn eigen tag en een laag gewicht in
src/data/mix.py, en per document leggen we vast of het proza of poëzie is zodat
je die twee later los kunt wegen.

Gebruik:

    python -m src.data.fetch_dbnl                       # zoekt in Downloads
    python -m src.data.fetch_dbnl --zip pad/naar/xml_pd.zip
"""

from __future__ import annotations

import re
import sys
import zipfile
from html.entities import name2codepoint
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, Document, Progress, write_jsonl  # noqa: E402
from src.data.clean import normalize  # noqa: E402

LICENTIE = "publiek-domein"
BRON = "dbnl"

# Bewust níet in data/corpus zelf. Alles wat daar staat gaat door bouw_corpus.py
# en daarmee ook door build_tokenizer.py, en die verdeelt zijn materiaal
# evenwichtig over de bronnen. DBNL zou dan een volwaardig aandeel van het
# vocabulaire van 32.000 krijgen voor woorden als "waeter" en "zyne". Gemeten op
# 17-08-2026: mediane archaïsmescore 31,7 tegen ongeveer 1,5 voor Wikipedia.
# Zie mix.UITGESLOTEN voor het volledige besluit.
UIT_MAP = "historisch"

# Wat er niet in de lopende tekst hoort. Noten zijn commentaar van de editie,
# figure en xptr zijn plaatjes, pb is een paginanummer uit de scan, en interpGrp
# is DBNL's eigen indexering.
_WEG = {"note", "figure", "xptr", "pb", "interpGrp", "interp", "gap", "fw",
        "teiHeader", "front", "back", "titlepage", "docAuthor", "docTitle"}

# Losse resten die na het strippen kunnen overblijven.
_PAGINA = re.compile(r"\[?\bp\.?\s*\d{1,4}\]?\s*$", re.MULTILINE)
_TAG = re.compile(r"<[^>]+>")


def _tekst_van(node) -> str:
    """Loopt door de boom en houdt alleen wat gelezen wordt.

    Alinea's (p) worden alinea's, dichtregels (l) worden regels, en een
    strofe (lg) krijgt een witregel erna. Zo blijft het verschil tussen proza
    en poëzie bewaard in de opmaak zelf, wat voor een taalmodel het verschil is
    tussen leren dichten en leren stotteren.
    """
    stukken: list[str] = []

    def loop(el, in_regel=False):
        tag = el.tag.split("}")[-1]
        if tag in _WEG:
            return
        if tag == "l":
            regel = "".join(el.itertext()).strip()
            if regel:
                stukken.append(regel + "\n")
            return
        if tag == "p":
            alinea = " ".join("".join(el.itertext()).split())
            if alinea:
                stukken.append("\n" + alinea + "\n")
            return
        if el.text and el.text.strip():
            stukken.append(el.text)
        for kind in el:
            loop(kind, in_regel)
            if kind.tail and kind.tail.strip():
                stukken.append(kind.tail)
        if tag == "lg":
            stukken.append("\n")

    loop(node)
    return "".join(stukken)


_XML_EIGEN = {"amp", "lt", "gt", "quot", "apos"}
_ENTITEIT = re.compile(r"&([a-zA-Z][a-zA-Z0-9]{1,31});")


def _entiteiten(tekst: str) -> str:
    """Vervangt HTML-entiteiten door hun teken.

    De DTD staat op dbnl.org en die halen we niet op, dus alles wat daarin
    gedefinieerd is (&nbsp; voorop) is voor de parser een onbekende entiteit en
    laat hem struikelen. Dat kostte 3.320 van de 3.655 titels bij de eerste
    poging. De vijf entiteiten die XML zelf kent blijven staan; de rest wordt
    het teken zelf, en wat we niet kennen verdwijnt.
    """
    def vervang(m: re.Match) -> str:
        naam = m.group(1)
        if naam in _XML_EIGEN:
            return m.group(0)
        punt = name2codepoint.get(naam)
        return chr(punt) if punt else ""
    return _ENTITEIT.sub(vervang, tekst)


def _uit_xml(rauw: bytes) -> tuple[str, str, str, int, int] | None:
    """(titelcode, titel, tekst, aantal_dichtregels, aantal_alineas)."""
    tekst_bytes = rauw.decode("utf-8", "replace")
    # De DOCTYPE verwijst naar een externe DTD op dbnl.org. Weghalen, en daarna
    # de entiteiten die erin gedefinieerd stonden zelf oplossen.
    tekst_bytes = re.sub(r"<!DOCTYPE.*?>", "", tekst_bytes, count=1, flags=re.DOTALL)
    tekst_bytes = _entiteiten(tekst_bytes)

    try:
        wortel = ET.fromstring(tekst_bytes)
    except ET.ParseError:
        return None

    def vind(pad: str) -> str:
        el = wortel.find(pad)
        return "".join(el.itertext()).strip() if el is not None else ""

    titel = vind(".//titleStmt/title") or ""
    titelcode = ""
    for idno in wortel.iter("idno"):
        if idno.get("type") == "titelcode":
            titelcode = (idno.text or "").strip()
            break

    body = wortel.find(".//body")
    if body is None:
        return None

    regels = sum(1 for _ in body.iter("l"))
    alineas = sum(1 for _ in body.iter("p"))
    tekst = _tekst_van(body)
    tekst = _PAGINA.sub("", tekst)
    tekst = normalize(tekst, strip_html=True)
    return titelcode, titel, tekst, regels, alineas


def haal_op(zip_pad: Path, min_tekens: int = 800) -> Path:
    if not zip_pad.exists():
        raise SystemExit(f"Geen {zip_pad}. Download de DBNL-export (xml, publiek domein).")

    uit_pad = CORPUS_DIR / UIT_MAP / f"{BRON}.jsonl.gz"
    uit_pad.parent.mkdir(parents=True, exist_ok=True)
    if uit_pad.exists():
        uit_pad.unlink()

    z = zipfile.ZipFile(zip_pad)
    namen = [n for n in z.namelist() if n.lower().endswith(".xml")]
    print(f"\n[{BRON}] DBNL, publiek domein ({len(namen):,} titels in {zip_pad.name})")

    prog = Progress(BRON, total=len(namen))
    buffer: list[Document] = []
    gehouden = kort = stuk = 0
    poezie = 0

    for naam in namen:
        prog.update(1)
        ontleed = _uit_xml(z.read(naam))
        if ontleed is None:
            stuk += 1
            continue
        titelcode, titel, tekst, regels, alineas = ontleed
        if len(tekst) < min_tekens:
            kort += 1
            continue

        # Meer dichtregels dan alinea's: dan is dit een dichtbundel of een lied.
        soort = "poezie" if regels > max(alineas, 1) * 2 else "proza"
        poezie += soort == "poezie"
        code = titelcode or Path(naam).stem

        buffer.append(Document(
            id=code, source=BRON, license=LICENTIE,
            url=f"https://www.dbnl.org/tekst/{code}/",
            text=f"{titel}\n\n{tekst}" if titel else tekst,
            meta={"titel": titel, "soort": soort, "titelcode": code}))
        gehouden += 1

        if len(buffer) >= 500:
            write_jsonl(uit_pad, buffer, append=True)
            buffer.clear()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    prog.done()
    print(f"  gehouden    : {gehouden:,}  (waarvan {poezie:,} poëzie, "
          f"{gehouden - poezie:,} proza)")
    print(f"  overgeslagen: {kort:,} te kort, {stuk:,} onleesbaar")
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="DBNL-export inlezen (publiek domein)")
    p.add_argument("--zip", default=str(Path.home() / "Downloads" / "xml_pd.zip"))
    p.add_argument("--min-tekens", type=int, default=800)
    a = p.parse_args()
    haal_op(Path(a.zip), a.min_tekens)
