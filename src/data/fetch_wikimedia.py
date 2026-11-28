"""Haalt Nederlandse Wikimedia-projecten op.

Alle Wikimedia-tekst staat onder CC BY-SA 4.0: vrij te hergebruiken, ook voor
het trainen van een model, mits je de bron noemt. Dat doen we in het
licentieveld van elk document en in het corpusrapport.

Wat er anders is dan in de eerste versie:

  De oude download_dutch_data.py pakte de eerste 20.000 artikelen. Nederlandse
  Wikipedia heeft er ruim 2,1 miljoen. Er lag dus 99% van de bron ongebruikt,
  en de eerste 20.000 in dumpvolgorde zijn bovendien geen willekeurige greep.

  Verder: doorverwijspagina's, lijstartikelen en jaartalstubs eruit. Die zijn
  een groot deel van elke Wikipedia, bestaan vrijwel uit losse namen zonder
  zinsbouw, en leren een model niets over Nederlands.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, Document, Progress, write_jsonl  # noqa: E402
from src.data.clean import (herstel_afbreking, is_doorverwijspagina,  # noqa: E402
                            normalize, strip_wikitext)
from src.wakker import blijf_wakker  # noqa: E402

PROJECTEN = {
    "wikipedia":  dict(repo="wikimedia/wikipedia",  config="20231101.nl",
                       beschrijving="Nederlandse Wikipedia"),
    "wikisource": dict(repo="wikimedia/wikisource", config="20231201.nl",
                       beschrijving="Wikisource: bronteksten, veelal publiek domein"),
}
LICENTIE = "cc-by-sa-4.0"

# Titels die vrijwel nooit lopende tekst opleveren.
_TITEL_UIT = re.compile(
    r"^(?:Lijst van |Overzicht van |Categorie:|Sjabloon:|Portaal:|Help:|"
    r"Wikipedia:|Bestand:|MediaWiki:|Module:)|"
    r"\((?:doorverwijspagina|achternaam|voornaam)\)$", re.IGNORECASE)
# Jaartal- en datumartikelen: "1893", "12 maart", "Jaren 60".
_TITEL_DATUM = re.compile(r"^(?:\d{1,4}(?:\s*v\.?\s*Chr\.?)?|"
                          r"\d{1,2}\s+\w+|Jaren\s+\d+)$", re.IGNORECASE)

# Secties die alleen verwijzingen bevatten. Alles vanaf hier knippen we af.
_STAART = re.compile(
    r"\n\s*(?:Zie ook|Externe links?|Externe link|Bronnen,? noten en/of referenties|"
    r"Referenties|Noten|Literatuur|Voetnoten|Bibliografie|Verwijzingen)\s*\n",
    re.IGNORECASE)


def _bruikbaar(titel: str, tekst: str, min_tekens: int) -> bool:
    if _TITEL_UIT.search(titel) or _TITEL_DATUM.match(titel.strip()):
        return False
    if len(tekst) < min_tekens:
        return False
    # Doorverwijspagina's herken je aan veel korte regels en weinig punten.
    regels = [r for r in tekst.split("\n") if r.strip()]
    if len(regels) > 8 and sum(1 for r in regels if len(r) < 90) / len(regels) > 0.85:
        return False
    # De regel hierboven vraagt meer dan acht regels, en "Torn" heeft er drie:
    # één per album. Dat is nog steeds een wegwijzer en geen artikel, en het
    # ontbrak eraan. Zie clean.is_doorverwijspagina.
    if is_doorverwijspagina(tekst, titel):
        return False
    return True


def haal_op(project: str = "wikipedia", doel: int | None = None,
            min_tekens: int = 500) -> Path:
    from datasets import load_dataset

    spec = PROJECTEN[project]
    print(f"\n[{project}] {spec['beschrijving']} (CC BY-SA 4.0)")
    print(f"  doel        : {'alles' if doel is None else f'{doel:,}'}")

    # Streaming: de volledige NL-Wikipedia is enkele GB en hoeft niet in RAM.
    ds = load_dataset(spec["repo"], spec["config"], split="train", streaming=True)

    uit_pad = CORPUS_DIR / f"{project}.jsonl.gz"
    if uit_pad.exists():
        uit_pad.unlink()

    prog = Progress(project, total=doel)
    buffer: list[Document] = []
    gehouden = overgeslagen = 0

    for item in ds:
        titel = (item.get("title") or "").strip()
        tekst = normalize(item.get("text") or "", strip_html=True)
        # De HF-dump is niet zo schoon als de naam belooft: er staat nog
        # wikitabelsyntaxis in (`{|`, `|}`, `! style=`) en er zijn links die
        # niet zijn omgezet. Gemeten op de eerste 200.000 artikelen: 2,6% heeft
        # een losse `|}`. Hier weghalen in plaats van in de schoonmaakpijplijn,
        # zodat wie deze bron los gebruikt hem ook schoon krijgt.
        tekst = herstel_afbreking(strip_wikitext(tekst))
        tekst = _STAART.split(tekst, maxsplit=1)[0].strip()

        if not _bruikbaar(titel, tekst, min_tekens):
            overgeslagen += 1
            continue

        buffer.append(Document(
            id=str(item.get("id") or titel), source=project, license=LICENTIE,
            url=item.get("url", ""), text=f"{titel}\n\n{tekst}" if titel else tekst))
        gehouden += 1
        prog.update(1, len(tekst))

        if len(buffer) >= 2000:
            write_jsonl(uit_pad, buffer, append=True)
            buffer.clear()
        if doel and gehouden >= doel:
            break

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    prog.done()
    print(f"  gehouden    : {gehouden:,}")
    print(f"  overgeslagen: {overgeslagen:,} (lijsten, doorverwijzingen, stubs)")
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse

    # Een download van uren is weg als de laptop ondertussen gaat slapen.
    blijf_wakker("boterham-download")
    p = argparse.ArgumentParser(description="Wikimedia NL ophalen (CC BY-SA 4.0)")
    p.add_argument("projecten", nargs="*", default=["wikipedia"],
                   help=f"keuze: {' '.join(PROJECTEN)} of 'alles'")
    p.add_argument("--doel", type=int, default=None, help="max documenten (leeg = alles)")
    a = p.parse_args()
    namen = list(PROJECTEN) if "alles" in a.projecten else a.projecten
    for n in namen:
        haal_op(n, doel=a.doel)
