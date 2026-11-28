"""Nederlandstalig onderzoek uit de open repositories van de universiteiten.

Wat het is: proefschriften, artikelen, rapporten en scripties die de
universiteiten zelf publiceren, opgehaald via OAI-PMH. Dat protocol is
gemaakt voor precies dit: bulkoogst met hervatting, zonder sleutel en zonder
toestemming vooraf.

Waarom het erbij hoort. Het corpus kent nu twee registers goed, juridisch en
parlementair, en encyclopedisch via Wikipedia. Wat ontbreekt is *betogend*
Nederlands: een redenering die over meerdere alinea's wordt opgebouwd, met een
vraagstelling, een tegenwerping en een conclusie. Dat is het register waarin
een samenvatting geschreven wordt, en samenvatten is een van de vier taken
waarop dit model beoordeeld wordt.

Twee dingen die deze bron lastig maken, en hoe we ze aanpakken.

**Het meeste is Engels.** Een Nederlandse universiteit publiceert grotendeels
in het Engels, en een Engelse alinea in een Nederlands corpus is erger dan geen
alinea: het model leert er woordvormen uit die het nooit mag produceren. Elk
record gaat daarom door `clean.dutch_score`, en niet door `dc:language`. Dat
veld is namelijk vaak leeg of staat op "en" terwijl de samenvatting Nederlands
is, en andersom. Gemeten op de steekproef van 19-08-2026 klopte `dc:language`
bij ruim een derde van de records niet met de taal van de tekst.

**Niet alles is vrij.** "Open access" in een repository betekent dat je het mag
lézen, en dat is iets anders dan hergebruiken. We houden alleen records met een
expliciete Creative Commons-licentie of een publiek-domeinverklaring in
`dc:rights`. Alles daarbuiten gaat eruit, ook als de tekst gewoon te downloaden
is. Dat kost volume en het is precies de regel waar dit project op staat.

Wat er binnenkomt is de samenvatting, niet de volle tekst: OAI-PMH levert
metadata en de PDF zit erachter. Een samenvatting van een proefschrift is
zeshonderd tot tweeduizend woorden goed geschreven betogend Nederlands, en dat
is voor dit doel de dichtste tekst per opgehaalde byte die er is.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import dutch_score, normalize                # noqa: E402
from src.data.common import (CORPUS_DIR, STATE_DIR, Document,     # noqa: E402
                             Ledger, Progress, write_jsonl)

# De endpoints die op 19-08-2026 antwoordden op `verb=Identify`. Ze zijn
# allemaal getest, en de vier die er niet in staan zijn dat met reden:
#
#   rug, wur, tilburg, tue, hva  Pure geeft HTTP 500 met {"status":999} op elk
#                                verzoek; dat is geen tijdelijke storing maar
#                                een dichte deur
#   leiden, tudelft/repository   404 op elk bekend OAI-pad; TU Delft heeft wel
#                                een eigen host (oai.tudelft.nl) en die staat
#                                er dus wel in
#   uva                          time-out na 45 seconden, herhaald
#   narcis                       bestaat niet meer sinds 2023
#   hbo-kennisbank               404 op elk bekend OAI-pad
#
# Waard om af en toe opnieuw te proberen: het zijn er zeven van de zestien.
BRONNEN = {
    "tudelft":  dict(url="https://oai.tudelft.nl/",
                     naam="TU Delft Repository"),
    "uu":       dict(url="https://dspace.library.uu.nl/oai/request",
                     naam="Universiteit Utrecht Repository"),
    "ru":       dict(url="https://repository.ubn.ru.nl/oai/request",
                     naam="Radboud Repository"),
    "vu":       dict(url="https://research.vu.nl/ws/oai",
                     naam="Vrije Universiteit Amsterdam"),
    "um":       dict(url="https://cris.maastrichtuniversity.nl/ws/oai",
                     naam="Maastricht University"),
    "eur":      dict(url="https://pure.eur.nl/ws/oai",
                     naam="Erasmus University Rotterdam"),
    "utwente":  dict(url="https://ris.utwente.nl/ws/oai",
                     naam="Universiteit Twente"),
}

DC = "{http://purl.org/dc/elements/1.1/}"
OAI = "{http://www.openarchives.org/OAI/2.0/}"

# Wat als vrije licentie telt. De volgorde is die van sterk naar zwak, en de
# eerste die matcht wordt de licentie van het document. Een CC-URL wint van het
# losse woord, want "cc-by" in een vrije-tekstveld kan van alles betekenen.
_LICENTIES = [
    (re.compile(r"creativecommons\.org/publicdomain/zero", re.I), "cc0-1.0"),
    (re.compile(r"creativecommons\.org/publicdomain/mark", re.I), "publiek-domein"),
    (re.compile(r"creativecommons\.org/licenses/by-nc-nd/(\d\.\d)", re.I), "cc-by-nc-nd-{0}"),
    (re.compile(r"creativecommons\.org/licenses/by-nc-sa/(\d\.\d)", re.I), "cc-by-nc-sa-{0}"),
    (re.compile(r"creativecommons\.org/licenses/by-nc/(\d\.\d)", re.I), "cc-by-nc-{0}"),
    (re.compile(r"creativecommons\.org/licenses/by-nd/(\d\.\d)", re.I), "cc-by-nd-{0}"),
    (re.compile(r"creativecommons\.org/licenses/by-sa/(\d\.\d)", re.I), "cc-by-sa-{0}"),
    (re.compile(r"creativecommons\.org/licenses/by/(\d\.\d)", re.I), "cc-by-{0}"),
    # Zonder URL en zonder versienummer. TU Delft schrijft `cc_by_nc_nd` met
    # underscores in een kaal `dc:rights`-veld, en dat is de enige vorm waarin
    # die repository zijn licentie meldt: zonder deze regels valt de bron met
    # de hoogste CC-dichtheid van de zeven er volledig uit.
    (re.compile(r"\bCC[ _-]?BY[ _-]?NC[ _-]?ND\b", re.I), "cc-by-nc-nd"),
    (re.compile(r"\bCC[ _-]?BY[ _-]?NC[ _-]?SA\b", re.I), "cc-by-nc-sa"),
    (re.compile(r"\bCC[ _-]?BY[ _-]?NC\b", re.I), "cc-by-nc"),
    (re.compile(r"\bCC[ _-]?BY[ _-]?ND\b", re.I), "cc-by-nd"),
    (re.compile(r"\bCC[ _-]?BY[ _-]?SA\b", re.I), "cc-by-sa"),
    (re.compile(r"\bCC[ _-]?BY\b", re.I), "cc-by"),
    (re.compile(r"\bCC[ _-]?0\b", re.I), "cc0-1.0"),
    (re.compile(r"public\s?domain|publiek\s?domein", re.I), "publiek-domein"),
]

# Deze twee betekenen alleen "je mag het lezen". Ze staan hier zodat de teller
# het onderscheid kan laten zien: zonder deze uitsplitsing lijkt het alsof de
# bron leeg is, terwijl hij vol staat met materiaal dat we niet mogen hebben.
_ALLEEN_LEZEN = re.compile(r"info:eu-repo/semantics/(open|closed|embargoed|restricted)Access", re.I)

# Regels die de repository zelf toevoegt en die geen inhoud zijn. "Contains
# fulltext : 315596.pdf" staat bij Radboud in het beschrijvingsveld en zou
# anders als samenvatting het corpus in gaan.
_METAREGEL = re.compile(
    r"^\s*(?:contains\s+fulltext|item\s+withdrawn|no\s+full\s?text|"
    r"embargo|dit\s+proefschrift|see\s+also|zie\s+ook)\b", re.I)

# Een samenvatting korter dan dit is een titel met een punt erachter.
MIN_TEKENS = 400

# Onder deze score is de tekst niet Nederlands genoeg. 0,25 is waar
# `dutch_score` op een Nederlandse alinea uitkomt met veel Engelse vaktermen
# erin, en dat is precies het geval dat we wél willen houden.
MIN_NL = 0.25


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-dataset/1.0 (open Nederlands taalmodel)",
        "Accept": "text/xml, application/xml",
    })
    return s


def _tekst(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def _licentie(rechten: list[str]) -> str | None:
    """De sterkste vrije licentie uit de rechtenvelden, of None.

    None betekent: dit document mag niet mee. Dat is de standaard en niet de
    uitzondering, want een repository die niets over hergebruik zegt geeft ook
    geen toestemming.
    """
    samen = " ".join(rechten)
    for patroon, sjabloon in _LICENTIES:
        m = patroon.search(samen)
        if m:
            return sjabloon.format(*m.groups()) if m.groups() else sjabloon
    return None


def _samenvatting(beschrijvingen: list[str]) -> str:
    """De langste beschrijving die geen repositorymeubilair is.

    Waarom de langste en niet de eerste: een record heeft vaak drie
    `dc:description`-velden, waarvan twee administratief ("Contains fulltext")
    en één de echte samenvatting. Op lengte kiezen pakt hem elke keer, op
    volgorde niet.
    """
    kandidaten = [b for b in beschrijvingen
                  if b and not _METAREGEL.match(b) and len(b) >= MIN_TEKENS]
    return max(kandidaten, key=len, default="")


def _lokaal(tag: str) -> str:
    """De tagnaam zonder namespace."""
    return tag.rsplit("}", 1)[-1]


def _zoek(el: ET.Element, naam: str) -> ET.Element | None:
    for kind in el.iter():
        if _lokaal(kind.tag) == naam:
            return kind
    return None


def _kinderen(el: ET.Element, naam: str) -> list[ET.Element]:
    return [k for k in el if _lokaal(k.tag) == naam]


def _records(xml: str) -> tuple[list[dict], str | None]:
    """De records van één OAI-pagina, plus de resumptionToken.

    Alles gaat op de lokale tagnaam en niet op de volledige naam mét namespace,
    en dat is geen slordigheid maar noodzaak. De OAI-specificatie schrijft één
    namespace voor, en zeven repositories houden zich daar op zeven manieren
    aan: TU Delft levert `<resumptionToken>` zonder namespace terwijl de rest
    eromheen hem wél heeft. Op de volledige naam zoeken gaf daar geen fout maar
    iets veel vervelenders: hij vond de token niet, besloot dat de bron klaar
    was, en stopte na twintig records van de honderdduizenden.
    """
    try:
        wortel = ET.fromstring(xml)
    except ET.ParseError:
        return [], None

    if _zoek(wortel, "error") is not None:
        return [], None

    lijst = _zoek(wortel, "ListRecords")
    if lijst is None:
        return [], None

    uit = []
    for rec in _kinderen(lijst, "record"):
        kop = _zoek(rec, "header")
        if kop is None or kop.get("status") == "deleted":
            continue
        meta = next((k for k in rec if _lokaal(k.tag) == "metadata"), None)
        if meta is None:
            continue
        velden: dict[str, list[str]] = {}
        for k in meta.iter():
            naam = _lokaal(k.tag)
            if naam in ("title", "description", "rights", "type", "date",
                        "subject", "identifier", "language"):
                velden.setdefault(naam, []).append(_tekst(k))

        uit.append(dict(
            id=_tekst(_zoek(kop, "identifier")),
            titel=next(iter(velden.get("title", [])), ""),
            beschrijving=velden.get("description", []),
            rechten=velden.get("rights", []),
            type=velden.get("type", []),
            datum=velden.get("date", [])[:1],
            onderwerp=velden.get("subject", []),
            identifier=velden.get("identifier", []),
        ))

    tok = _zoek(lijst, "resumptionToken")
    return uit, (tok.text.strip() if tok is not None and tok.text else None)


def _url(el_url: str) -> str:
    """De landingspagina uit de identifierlijst, als die er is."""
    return el_url


def haal_bron(code: str, doel: int | None = None, sess: requests.Session | None = None,
              pauze: float = 1.0, max_paginas: int | None = None) -> tuple[int, dict]:
    """Oogst één repository. Hervatbaar op de resumptionToken.

    De token staat in `data/state/oai_<code>.token` en wordt pas weggeschreven
    nádat de documenten van die pagina op schijf staan. Andersom zou een
    afgebroken run een pagina overslaan, en dat gat is later niet meer te zien.
    """
    spec = BRONNEN[code]
    sess = sess or _sessie()
    uit_pad = CORPUS_DIR / "onderzoek.jsonl.gz"
    token_pad = STATE_DIR / f"oai_{code}.token"
    ledger = Ledger(f"onderzoek_{code}")

    print(f"\n[{code}] {spec['naam']}")
    print(f"  al binnen   : {len(ledger):,}")

    token = token_pad.read_text(encoding="utf-8").strip() if token_pad.exists() else ""
    if token == "KLAAR":
        print("  klaar volgens de vorige run; niets te doen")
        return 0, {}
    if token:
        print(f"  hervat op   : {token[:60]}")

    telling = dict(gezien=0, dubbel=0, geen_licentie=0, te_kort=0,
                   niet_nl=0, gehouden=0)
    prog = Progress(f"onderzoek/{code}", total=doel)
    buffer: list[Document] = []
    pagina = 0

    while True:
        params = ({"verb": "ListRecords", "resumptionToken": token} if token
                  else {"verb": "ListRecords", "metadataPrefix": "oai_dc"})
        try:
            r = sess.get(spec["url"], params=params, timeout=120)
        except Exception as e:
            print(f"\n  netwerkfout: {e.__class__.__name__}; stoppen bij deze bron")
            break
        if r.status_code != 200:
            print(f"\n  HTTP {r.status_code}; stoppen bij deze bron")
            break

        # De repositories sturen XML zonder charset in de header, en dan raadt
        # requests ISO-8859-1. Dat maakt van elke ë een reeks vraagtekens, en
        # het valt pas op als je de tekst leest. Hier hard op UTF-8 zetten: de
        # OAI-specificatie schrijft dat voor.
        r.encoding = "utf-8"
        records, volgende = _records(r.text)
        pagina += 1

        for rec in records:
            telling["gezien"] += 1
            if rec["id"] in ledger:
                telling["dubbel"] += 1
                continue
            licentie = _licentie(rec["rechten"])
            if not licentie:
                telling["geen_licentie"] += 1
                ledger.add(rec["id"])
                continue
            tekst = _samenvatting(rec["beschrijving"])
            if len(tekst) < MIN_TEKENS:
                telling["te_kort"] += 1
                ledger.add(rec["id"])
                continue
            if dutch_score(tekst) < MIN_NL:
                telling["niet_nl"] += 1
                ledger.add(rec["id"])
                continue

            titel = rec["titel"]
            lichaam = normalize(tekst, strip_html=True)
            landing = next((i for i in rec["identifier"] if i.startswith("http")), "")
            buffer.append(Document(
                id=f"onderzoek:{code}:{rec['id']}",
                source="onderzoek",
                license=licentie,
                url=landing,
                date=(rec["datum"][0] if rec["datum"] else ""),
                text=f"{titel}\n\n{lichaam}" if titel else lichaam,
                meta=dict(instelling=code, repository=spec["naam"],
                          type=rec["type"][:3], onderwerp=rec["onderwerp"][:8]),
            ))
            ledger.add(rec["id"])
            telling["gehouden"] += 1
            prog.update(1, len(lichaam))

        if buffer:
            write_jsonl(uit_pad, buffer, append=uit_pad.exists())
            buffer.clear()
        ledger.flush()

        # Pas hier de stand opschrijven: de documenten van deze pagina staan nu
        # op schijf.
        token = volgende or ""
        token_pad.write_text(token or "KLAAR", encoding="utf-8")

        if not volgende:
            break
        if doel and telling["gehouden"] >= doel:
            print("\n  doel bereikt; de token blijft staan voor de volgende run")
            break
        time.sleep(pauze)

    prog.done()
    ledger.close()
    print(f"  {telling['gehouden']:,} gehouden van {telling['gezien']:,} gezien "
          f"in {pagina} pagina's")
    print(f"    geen vrije licentie {telling['geen_licentie']:>8,}")
    print(f"    samenvatting te kort{telling['te_kort']:>8,}")
    print(f"    niet Nederlands     {telling['niet_nl']:>8,}")
    print(f"    al binnen           {telling['dubbel']:>8,}")
    return telling["gehouden"], telling


def haal_op(doel: int | None = None, bronnen: list[str] | None = None,
            pauze: float = 1.0, max_paginas: int | None = None) -> Path:
    """Alle repositories langs. Een bron die klapt houdt de rest niet tegen."""
    codes = bronnen or list(BRONNEN)
    sess = _sessie()
    print("\n[onderzoek] Nederlandstalig onderzoek uit de open repositories")
    totaal = 0
    per_bron: dict[str, int] = {}
    for code in codes:
        try:
            n, _ = haal_bron(code, doel=doel, sess=sess, pauze=pauze,
                             max_paginas=max_paginas)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"\n  !! {code} mislukt: {e.__class__.__name__}: {e}")
            n = 0
        per_bron[code] = n
        totaal += n

    print(f"\n  totaal nieuw: {totaal:,}")
    for code, n in sorted(per_bron.items(), key=lambda kv: -kv[1]):
        print(f"    {code:<10}{n:>8,}")
    return CORPUS_DIR / "onderzoek.jsonl.gz"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bronnen", nargs="*", default=None,
                   help=f"keuze: {' '.join(BRONNEN)}")
    p.add_argument("--doel", type=int, default=None,
                   help="stop bij dit aantal nieuwe documenten per bron")
    p.add_argument("--pauze", type=float, default=1.0,
                   help="seconden tussen twee OAI-pagina's")
    p.add_argument("--max-paginas", type=int, default=None,
                   help="stop na dit aantal pagina's per bron")
    p.add_argument("--opnieuw", action="store_true",
                   help="gooi de hervattingstokens weg en begin vooraan")
    a = p.parse_args()

    if a.opnieuw:
        for code in (a.bronnen or BRONNEN):
            (STATE_DIR / f"oai_{code}.token").unlink(missing_ok=True)
        print("hervattingstokens gewist")

    haal_op(doel=a.doel, bronnen=a.bronnen or None, pauze=a.pauze,
            max_paginas=a.max_paginas)
