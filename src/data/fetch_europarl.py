"""De Nederlandse kolom van het Europarl-corpus.

Wat het is: de woordelijke verslagen van het Europees Parlement van 1996 tot
2011, uitgelijnd per zin tussen 21 talen. Wij nemen alleen de Nederlandse
kolom; de vertaalparen zijn hier niet nodig en zouden alleen ruimte kosten.

Waarom het erbij hoort. Gesproken Nederlands is in dit corpus het schaarse
goed, en dit is er ongeveer 50 miljoen woorden van, in een register dat we
verder alleen uit de Handelingen kennen. Het is bovendien een ánder register:
een Europarlementariër spreekt formeler dan een Kamerlid en over andere
onderwerpen.

Wat je erbij moet weten, en wat daarom in de datasheet hoort. Een flink deel
van deze tekst is vertaald: een spreker in het Frans staat hier in het
Nederlands, vertaald door de vertaaldienst van het Parlement. Dat is nette
vertaling door mensen en geen machinevertaling, maar het is geen origineel
Nederlands, en vertaald proza heeft een eigen ritme ("translationese"). Voor
taalbegrip is het bruikbaar; voor een model dat natuurlijk Nederlands moet
schríjven telt het minder zwaar dan de Handelingen. Het gewicht in de mix hoort
dat te weerspiegelen.

Licentie: de Europarl-uitgave staat vrij ter beschikking voor onderzoek en de
onderliggende teksten zijn documenten van een Europese instelling, waarop
besluit 2011/833/EU van toepassing is: hergebruik toegestaan, ook commercieel,
met bronvermelding.
"""

from __future__ import annotations

import argparse
import re
import sys
import tarfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import normalize                        # noqa: E402
from src.data.common import (CORPUS_DIR, Document, Progress,  # noqa: E402
                             write_jsonl)

URL = "https://www.statmt.org/europarl/v7/nl-en.tgz"
LICENTIE = "eu-reuse"

# De sprekersregels staan als XML-achtige tags in de tekst. Ze dragen wie er
# spreekt en dat is precies de structuur die we bij de Handelingen juist
# willen; hier zijn ze alleen niet ingevuld ("<SPEAKER ID=3 NAME="Poettering">").
_TAG = re.compile(r"<[^>]{0,200}>")
_LEEG = re.compile(r"\n{3,}")

# Regels die alleen procedure zijn. Ze herhalen zich duizenden keren en leren
# een model niets behalve de formule.
_RUIS = re.compile(
    r"^(?:\(De vergadering wordt|\(Het Parlement|\(Applaus|\(Gelach|"
    r"De notulen van|Het woord is aan|Aan de orde is)", re.IGNORECASE)


def download(doel: Path) -> Path:
    doel.parent.mkdir(parents=True, exist_ok=True)
    kop = {"User-Agent": "boterham-dataset/1.0 (open Nederlands taalmodel)"}
    if doel.exists():
        r = requests.head(URL, headers=kop, timeout=60, allow_redirects=True)
        if doel.stat().st_size == int(r.headers.get("Content-Length", 0)):
            print(f"  archief staat er al ({doel.stat().st_size/1e6:.0f} MB)")
            return doel
    print(f"  ophalen: {URL}")
    with requests.get(URL, headers=kop, stream=True, timeout=300) as r:
        r.raise_for_status()
        totaal = int(r.headers.get("Content-Length", 0))
        binnen = 0
        with open(doel, "wb") as f:
            for blok in r.iter_content(chunk_size=1 << 20):
                f.write(blok)
                binnen += len(blok)
                print(f"\r    {binnen/1e6:,.0f} / {totaal/1e6:,.0f} MB",
                      end="", flush=True)
    print()
    return doel


def _sessies(archief: Path, per_document: int = 4000, taal: str = "nl"):
    """(nummer, tekst) uit de gekozen kolom, in brokken.

    De v7-uitgave is niet per zitting opgesplitst zoals de oudere: het archief
    bevat twee platte bestanden, `europarl-v7.nl-en.en` en `.nl`, met één zin
    per regel en de twee talen op dezelfde regelnummers. Wij nemen alleen de
    Nederlandse en plakken opeenvolgende zinnen aan elkaar tot een document van
    ongeveer `per_document` tekens.

    Dat aan elkaar plakken mag, want de regels staan in de volgorde van het
    debat en vormen dus lopende tekst. Wat het níet is, is een zitting: de
    grens ligt op een tekenaantal en niet op een agendapunt. Voor pretraining
    maakt dat niet uit; voor wie er later vraag-antwoordparen uit wil halen wel,
    en daarom staat het hier.

    `taal` kiest de kolom: "nl" of "en". Ze staan in hetzelfde archief en op
    dezelfde regelnummers, dus de Engelse kant kost geen extra download. Het is
    wel een andere collectie, en dus een andere bron: zie `haal_op`.
    """
    with tarfile.open(archief, "r:gz") as tar:
        for lid in tar:
            if not lid.isfile() or not lid.name.endswith(f".{taal}"):
                continue
            f = tar.extractfile(lid)
            if f is None:
                continue
            nummer = 0
            buffer: list[str] = []
            lengte = 0
            for regel in f:
                zin = regel.decode("utf-8", errors="replace").strip()
                if not zin:
                    continue
                buffer.append(zin)
                lengte += len(zin) + 1
                if lengte >= per_document:
                    nummer += 1
                    yield f"{Path(lid.name).stem}-{nummer:06d}", "\n".join(buffer)
                    buffer, lengte = [], 0
            if buffer:
                nummer += 1
                yield f"{Path(lid.name).stem}-{nummer:06d}", "\n".join(buffer)


def _schoon(tekst: str) -> str:
    regels = []
    for regel in _TAG.sub("", tekst).splitlines():
        regel = " ".join(regel.split())
        if not regel or _RUIS.match(regel):
            continue
        regels.append(regel)
    return _LEEG.sub("\n\n", normalize("\n\n".join(regels), strip_html=True))


def haal_op(doel: int | None = None, min_tekens: int = 800,
            ruw_dir: Path | None = None, taal: str = "nl") -> Path:
    """Schrijft één kolom van het tweetalige archief naar het corpus.

    `taal="en"` levert dezelfde debatten in het Engels. Dat is geen aparte
    download en geen aparte licentie, maar wel een aparte bron (`europarl_en`)
    en daarmee een aparte collectie (`engels`), zodat de dataset erop te
    splitsen is. De taal zit in de bronnaam en niet in een los veld: dan is één
    blik op `data/corpus/` genoeg om te zien wat er ligt.

    Let op wat dit Engels wel en niet is. Het is echt Engels uit het Europees
    Parlement, dus het register is parlementair en het onderwerp Europees
    beleid. Als tegenwicht tegen de eenzijdigheid van het Nederlandse deel
    voegt het dus weinig toe, want dat is ook parlementair. Wat het wel doet is
    een tweede taal binnenbrengen op tekst die per zin is uitgelijnd met de
    Nederlandse, en dat is wat een vertaaltaak nodig heeft.
    """
    if taal not in ("nl", "en"):
        raise ValueError(f"taal moet 'nl' of 'en' zijn, niet {taal!r}")
    bron = "europarl" if taal == "nl" else "europarl_en"
    kolom = "Nederlandse" if taal == "nl" else "Engelse"
    kop = ("Europees Parlement, verslag" if taal == "nl"
           else "European Parliament, proceedings")

    ruw_dir = ruw_dir or (CORPUS_DIR.parent / "raw" / "europarl")
    print(f"\n[{bron}] Europees Parlement, {kolom} kolom (2011/833/EU)")
    archief = download(ruw_dir / "nl-en.tgz")

    uit_pad = CORPUS_DIR / f"{bron}.jsonl.gz"
    if uit_pad.exists():
        uit_pad.unlink()

    prog = Progress(bron, total=doel)
    buffer: list[Document] = []
    gehouden = overgeslagen = 0
    for naam, ruw in _sessies(archief, taal=taal):
        tekst = _schoon(ruw)
        if len(tekst) < min_tekens:
            overgeslagen += 1
            continue
        # Geen Path().stem op deze naam: die eindigt op "-000123" en dat ziet
        # pathlib als een extensie, dus elk document zou "europarl-v7" gaan
        # heten. Eén id voor honderdduizend documenten breekt de ontdubbeling
        # en de ledger allebei, en het valt pas op als er niets meer binnenkomt.
        buffer.append(Document(
            id=f"{bron}:{naam}", source=bron,
            license=LICENTIE, url="https://www.statmt.org/europarl/",
            text=f"{kop}\n\n{tekst}"))
        gehouden += 1
        prog.update(1, len(tekst))
        if len(buffer) >= 200:
            write_jsonl(uit_pad, buffer, append=uit_pad.exists())
            buffer.clear()
        if doel and gehouden >= doel:
            break
    if buffer:
        write_jsonl(uit_pad, buffer, append=uit_pad.exists())
    prog.done()
    print(f"  {gehouden:,} zittingen gehouden, {overgeslagen:,} te kort -> {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--doel", type=int, default=None)
    p.add_argument("--min-tekens", type=int, default=800)
    p.add_argument("--taal", default="nl", choices=("nl", "en"),
                   help="welke kolom van nl-en.tgz; 'en' schrijft europarl_en")
    a = p.parse_args()
    haal_op(a.doel, a.min_tekens, taal=a.taal)
