"""De Wikimedia-projecten, rechtstreeks uit de officiële XML-dumps.

Alles komt van dumps.wikimedia.org en niets van een tussenpartij. Dat is een
besluit met twee redenen. De eerste is praktisch: van `wikimedia/wikinews`,
`wikimedia/wikibooks` en `wikimedia/wikiversity` bestaat op HuggingFace geen
repository (gecontroleerd 18-08-2026, alle drie 404), dus voor die projecten is
er geen keuze. De tweede weegt zwaarder: een dataset die iemand anders heeft
samengesteld is een momentopname waarvan je niet kunt zien wat er onderweg mee
gebeurd is, en dit project baseert zijn hele claim op herkomst. De dump van
vandaag ophalen kost bij Wikipedia twee gigabyte en verder niets.

`fetch_wikimedia.py` doet hetzelfde via HuggingFace en is daarmee vervangen.
Hij blijft staan tot de eerstvolgende corpusbouw bewijst dat deze route
hetzelfde of beter oplevert.

Wat elk project toevoegt, en waarom het de moeite is:

  wikinews   modern nieuwsproza in het Nederlands, CC BY 2.5. Nieuwsregister
             is schaars in dit corpus: alles wat we hebben is parlementair,
             juridisch of encyclopedisch.
  wikibooks  leerboeken en handleidingen, inclusief het kookboek. Uitleggend
             proza met een tweede persoon erin ("neem een pan, voeg toe"), en
             dat register staat verder nergens.
  wikiquote  citaten met bronvermelding. Staat niet in de standaardselectie:
             van de 1.723 pagina's blijven er na het schoonmaken 34 over, want
             een citatenpagina is een lijst en geen lopende tekst.
  wikisource bronteksten, veelal publiek domein.
  wikipedia  de encyclopedie zelf: 2 GB dump, ruim twee miljoen pagina's.
  wiktionary het woordenboek, met de verbuigingstabellen waar
             bouw_grammatica.py op draait.
  species    taxonomiepagina's. Staat hier omdat het gevraagd is; het is
             vrijwel uitsluitend sjabloon en soortnamen, dus het staat niet in
             de standaardselectie. Met --projecten species haal je het op.

Nederlandstalige Wikiversity bestaat niet: dumps.wikimedia.org geeft 404 voor
nlwikiversity, en nl.wikiversity.org bestaat niet als eigen wiki. Wat er wel is
is `betawikiversity`, en dat is het meertalige proefproject: 7 MB waarvan het
Nederlandse deel een handvol pagina's is. Niet de moeite, en daarom staat het
er niet in.

De licentie verschilt per project en dat is geen detail: Wikinews is CC BY 2.5
en de rest CC BY-SA. Ze staan hieronder per project vast en gaan mee in elk
document.
"""

from __future__ import annotations

import argparse
import bz2
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import (herstel_afbreking, is_doorverwijspagina,  # noqa: E402
                            normalize, strip_wikitext)
from src.data.common import (CORPUS_DIR, STATE_DIR, Document,  # noqa: E402
                             Progress, write_jsonl)

PROJECTEN = {
    # Wikipedia komt hier binnen via de officiële dump en niet meer via
    # HuggingFace. Reden: de dataset die daar staat is een momentopname van
    # 20231101 die iemand anders heeft samengesteld, en we kunnen niet zien wat
    # er onderweg mee gebeurd is. Zelf ophalen kost een download van twee
    # gigabyte en levert de dump van vandaag op, met de herkomst in eigen hand.
    "wikipedia":  dict(dump="nlwiki", licentie="cc-by-sa-4.0",
                       beschrijving="Wikipedia: encyclopedie"),
    # Wiktionary staat hier bewust NIET in. `fetch_wiktionary.py` haalt
    # dezelfde bron op maar ontleedt de lemma's tot verbuigingstabellen, en
    # `bouw_grammatica.py` en `bouw_meerkeuze.py` draaien daarop: zij lezen
    # `meta.verbuigingen` en `meta.woordsoorten`. Deze fetcher schrijft platte
    # tekst zonder meta, dus hem hier opnemen betekende dat de dump het
    # bestaande bestand overschreef en die twee generatoren stil zonder
    # woordenboek kwamen te staan. Dat is op 19-08-2026 precies gebeurd.
    "wikinews":   dict(dump="nlwikinews", licentie="cc-by-2.5",
                       beschrijving="Wikinews: nieuwsberichten"),
    "wikibooks":  dict(dump="nlwikibooks", licentie="cc-by-sa-4.0",
                       beschrijving="Wikibooks: leerboeken en het kookboek"),
    "wikiquote":  dict(dump="nlwikiquote", licentie="cc-by-sa-4.0",
                       beschrijving="Wikiquote: citaten met bron"),
    "wikisource": dict(dump="nlwikisource", licentie="cc-by-sa-4.0",
                       beschrijving="Wikisource: bronteksten"),
    "species":    dict(dump="specieswiki", licentie="cc-by-sa-4.0",
                       beschrijving="Wikispecies: taxonomie"),

    # --- Engels ------------------------------------------------------------
    #
    # Dezelfde dumps, dezelfde licentie, dezelfde ontleding. Ze staan hier
    # apart omdat ze in een andere collectie vallen (zie BRON_COLLECTIE in
    # common.py) en omdat ze niet in `alles` zitten: wie ze wil moet ze noemen.
    #
    # Waarom ze er zijn: het corpus is Nederlands en dat blijft het doel, maar
    # de vraag of een tweede taal het model helpt is niet op gevoel te
    # beantwoorden. Die proef vraagt Engels van dezelfde soort als het
    # Nederlands dat we al hebben, en encyclopedisch proza is de enige categorie
    # waarvan we precies dat kunnen leveren.
    #
    # Let op de maat van enwiki. De dump is ruim twintig gigabyte gecomprimeerd
    # tegen twee voor nlwiki, en het ontleden schaalt mee: reken op een halve
    # dag in plaats van een uur. Begin met enwikibooks of enwikinews als je de
    # pijplijn wilt uitproberen, en zet enwiki pas aan als er tijd en schijf
    # voor is.
    "wikipedia_en":  dict(dump="enwiki", licentie="cc-by-sa-4.0",
                          beschrijving="Wikipedia EN: encyclopedie (grote dump)"),
    "wikibooks_en":  dict(dump="enwikibooks", licentie="cc-by-sa-4.0",
                          beschrijving="Wikibooks EN: leerboeken"),
    "wikinews_en":   dict(dump="enwikinews", licentie="cc-by-2.5",
                          beschrijving="Wikinews EN: nieuwsberichten"),
    "wikisource_en": dict(dump="enwikisource", licentie="cc-by-sa-4.0",
                          beschrijving="Wikisource EN: bronteksten"),
}

# Wat `alles` betekent: de Nederlandse projecten. De Engelse staan er niet in,
# want een corpusbouw die er per ongeluk een andere taal bij pakt is een fout
# die je pas maanden later in de mix terugziet.
STANDAARD = [n for n in PROJECTEN if not n.endswith("_en")]

# Alles wat geen artikel is. De dump bevat overleg, sjablonen, categorieën en
# gebruikerspagina's in dezelfde stroom; die hebben ns != 0 en gaan er zo uit.
_HOOFDNAAMRUIMTE = "0"

# Titels die in deze projecten wel in ns 0 staan maar geen lopende tekst zijn.
_TITEL_UIT = re.compile(
    r"^(?:Lijst van |Overzicht van |Index|Hoofdpagina|Portaal|Sjabloon|"
    r"Categorie|Help|MediaWiki|Module)", re.IGNORECASE)

# Wikisource zet de eigenlijke tekst vaak in een paginasjabloon met alleen
# verwijzingen erin. Wat er dan overblijft is een handvol woorden.
_MIN_TEKENS = {"wikipedia": 500, "wiktionary": 120, "wikinews": 300,
               "wikibooks": 400, "wikiquote": 200, "wikisource": 600,
               "species": 200}

_STAART = re.compile(
    r"\n\s*(?:Zie ook|Bronnen?|Externe links?|Referenties|Noten|Categorie:)\s*\n",
    re.IGNORECASE)

_KOP = re.compile(r"^={2,}\s*(.+?)\s*={2,}$", re.MULTILINE)


_LINKSJABLOON = re.compile(
    r"\{\{\s*(?:w|c|wikipedia|wp)\s*\|\s*([^{}|\n]*?)\s*(?:\|\s*([^{}|\n]*?)\s*)?\}\}",
    re.IGNORECASE)
_DATUMSJABLOON = re.compile(r"\{\{\s*datum\s*\|\s*([^{}|\n]+?)\s*\}\}", re.IGNORECASE)


def _strip_sjablonen(tekst: str, maximum: int = 40) -> str:
    """Haalt `{{...}}` weg, inclusief geneste sjablonen.

    `clean.strip_wikitext` doet dit niet: het krijgt normaal de HuggingFace-dump
    van Wikipedia binnen en daar zijn de sjablonen al uitgewerkt. Een ruwe dump
    staat er vol mee, en ze zijn niet met één reguliere expressie weg te halen
    omdat ze in elkaar zitten ({{Datum|{{PAGENAME}}}}). Gemeten op nlwikinews:
    zonder deze stap bleef 7% van de artikelen over, met deze stap 78%, en de
    rest die overblijft is echte tekst en geen sjabloonrestant.

    Wat er tussen de accolades stond gaat helemaal weg en wordt dus niet
    vervangen door de parameters. Bij een datumsjabloon zou dat de datum
    opleveren, maar bij een navigatiebalk een rij paginanamen, en dat tweede
    komt veel vaker voor.
    """
    # Uitzondering: sjablonen die zichtbare tekst in de zin zetten. In nlwikinews
    # is een link naar Wikipedia `{{w|Yves Leterme}}` (17.146 keer in 5.797
    # artikelen, geteld 14-09-2026) en naar Commons `{{c|Edsilia Rombley}}`
    # (4.396 keer). Die in zijn geheel weghalen liet "De  heeft volgens
    # exitpolls de deelstaatverkiezingen in  gewonnen" achter, en 74% van de
    # wikinews-artikelen had zulke gaten. Het label is het laatste veld.
    tekst = _LINKSJABLOON.sub(lambda m: m.group(2) or m.group(1), tekst)
    tekst = _DATUMSJABLOON.sub(lambda m: m.group(1), tekst)
    for _ in range(maximum):
        nieuw = re.sub(r"\{\{[^{}]*\}\}", "", tekst)
        if nieuw == tekst:
            break
        tekst = nieuw
    # Wat er dan nog staat is een sjabloon dat nooit gesloten wordt.
    tekst = re.sub(r"\{\{[^\n]*", "", tekst)
    # Vet en cursief. `clean.strip_wikitext` laat ze staan omdat het normaal de
    # HuggingFace-uitgave krijgt en die is al opgemaakt; in een ruwe dump staat
    # de eerste zin van vrijwel elk artikel als '''Onderwerp'''. Zo zou het
    # model leren dat een naam tussen drie apostrofs hoort.
    tekst = re.sub(r"'{2,}", "", tekst)
    return re.sub(r"\n{3,}", "\n\n", tekst)


def _url(project: str, titel: str) -> str:
    if project == "species":
        return f"https://species.wikimedia.org/wiki/{titel.replace(' ', '_')}"
    # De Engelse projecten kregen hier "https://nl.wikinews_en.org/..." en dat
    # adres bestaat niet. De taal hoort in het subdomein, niet in de naam.
    taal, naam = ("en", project[:-3]) if project.endswith("_en") else ("nl", project)
    return f"https://{taal}.{naam}.org/wiki/{titel.replace(' ', '_')}"


def download(dump: str, doel: Path) -> Path:
    """Haalt de dump op, en hervat een halve download in plaats van opnieuw te beginnen.

    Dat hervatten is geen luxe. De Wikipedia-dump is twee gigabyte en een
    laptop die dichtgaat kapt de verbinding af; zonder Range-verzoek begint de
    volgende poging weer bij nul en kom je er nooit doorheen. Alle dumps van
    dumps.wikimedia.org melden `Accept-Ranges: bytes`, dus dit kan gewoon.

    De controle op de lengte blijft: een bestand dat toevallig even groot is
    maar van een oudere dump komt zou anders als compleet gelden.
    """
    doel.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://dumps.wikimedia.org/{dump}/latest/{dump}-latest-pages-articles.xml.bz2"
    kop = {"User-Agent": "boterham-dataset/1.0 (open Nederlands taalmodel)"}

    r = requests.head(url, headers=kop, timeout=60, allow_redirects=True)
    verwacht = int(r.headers.get("Content-Length", 0))
    al_binnen = doel.stat().st_size if doel.exists() else 0

    if verwacht and al_binnen == verwacht:
        print(f"  dump staat er al ({al_binnen/1e6:,.0f} MB)")
        return doel
    if al_binnen > verwacht > 0:
        print(f"  bestand is groter dan de dump; opnieuw ophalen")
        al_binnen = 0

    vraag = dict(kop)
    if al_binnen:
        vraag["Range"] = f"bytes={al_binnen}-"
        print(f"  hervatten vanaf {al_binnen/1e6:,.0f} van {verwacht/1e6:,.0f} MB")
    else:
        print(f"  ophalen: {url} ({verwacht/1e6:,.0f} MB)")

    with requests.get(url, headers=vraag, stream=True, timeout=300) as r:
        r.raise_for_status()
        # 206 betekent dat de server het Range-verzoek honoreert; bij 200
        # stuurt hij toch alles en moet het bestand overschreven worden.
        stand = "ab" if r.status_code == 206 else "wb"
        binnen = al_binnen if r.status_code == 206 else 0
        with open(doel, stand) as f:
            for blok in r.iter_content(chunk_size=1 << 20):
                f.write(blok)
                binnen += len(blok)
                if verwacht:
                    print(f"\r    {binnen/1e6:,.0f} / {verwacht/1e6:,.0f} MB "
                          f"({100*binnen/verwacht:.0f}%)", end="", flush=True)
    print()
    if verwacht and doel.stat().st_size != verwacht:
        raise SystemExit(
            f"\n  {doel.name} is {doel.stat().st_size:,} bytes en zou "
            f"{verwacht:,} moeten zijn. Draai dit commando opnieuw; hij hervat.")
    return doel


def paginas(pad: Path):
    """(titel, wikitekst) per artikel in de hoofdnaamruimte.

    `iterparse` met `clear()`, want de dump is een enkel XML-document van
    honderden megabytes en de boom in het geheugen opbouwen is niet nodig: we
    lezen elke pagina één keer en gooien hem weg.
    """
    with bz2.open(pad, "rb") as f:
        titel = ns = tekst = None
        for gebeurtenis, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "title":
                titel = el.text
            elif tag == "ns":
                ns = el.text
            elif tag == "text":
                tekst = el.text
            elif tag == "page":
                if ns == _HOOFDNAAMRUIMTE and titel and tekst:
                    yield titel, tekst
                titel = ns = tekst = None
                el.clear()


# Jaartal- en datumartikelen ("1893", "12 maart", "Jaren 60"). Ze bestaan uit
# opsommingen van gebeurtenissen en leveren geen lopende tekst op. Dezelfde
# regel als in fetch_wikimedia.py, want het is dezelfde bron.
_TITEL_DATUM = re.compile(r"^(?:\d{1,4}(?:\s*v\.?\s*Chr\.?)?|"
                          r"\d{1,2}\s+\w+|Jaren\s+\d+)$", re.IGNORECASE)


def _schoon(project: str, titel: str, wikitekst: str) -> str | None:
    if _TITEL_UIT.match(titel.strip()) or ":" in titel.split(" ")[0]:
        return None
    if project == "wikipedia" and _TITEL_DATUM.match(titel.strip()):
        return None
    tekst = _strip_sjablonen(normalize(wikitekst, strip_html=True))
    # Koppen worden een eigen regel in plaats van "== Kop ==": de opmaak zegt
    # het model niets en de kop zelf wel.
    tekst = _KOP.sub(lambda m: f"\n{m.group(1)}\n", tekst)
    tekst = herstel_afbreking(strip_wikitext(tekst))
    tekst = _STAART.split(tekst, maxsplit=1)[0].strip()
    if len(tekst) < _MIN_TEKENS.get(project, 300):
        return None
    if is_doorverwijspagina(tekst, titel):
        return None
    # Wat na het strippen nog vol accolades of pipes staat is een sjabloon dat
    # we niet kennen, en dat levert geen leesbare zin op.
    if (tekst.count("{") + tekst.count("|")) > len(tekst) / 200:
        return None
    return f"{titel}\n\n{tekst}"


def haal_op(project: str, doel: int | None = None,
            ruw_dir: Path | None = None, alleen_downloaden: bool = False,
            hervat: bool = True) -> Path:
    spec = PROJECTEN[project]
    ruw_dir = ruw_dir or (CORPUS_DIR.parent / "raw" / "dumps")
    print(f"\n[{project}] {spec['beschrijving']} ({spec['licentie']})")

    pad = download(spec["dump"], ruw_dir / f"{spec['dump']}.xml.bz2")
    if alleen_downloaden:
        # Het netwerk is het deel dat een open verbinding nodig heeft; ontleden
        # kan altijd nog en kost geen internet. Bij een laptop die zo dichtgaat
        # is het dus de moeite om die twee te scheiden.
        print(f"  alleen gedownload: {pad}")
        return pad
    uit_pad = CORPUS_DIR / f"{project}.jsonl.gz"
    stand_pad = STATE_DIR / f"dump_{project}.json"

    # Hervatten op paginanummer. De dump wordt altijd in dezelfde volgorde
    # gelezen, dus "sla de eerste N pagina's over" komt precies uit op waar we
    # gebleven waren. Dat is nodig omdat het ontleden van nlwiki ruim een uur
    # duurt en een laptop die dichtgaat het proces afkapt; zonder deze stand
    # begint dat uur daarna opnieuw.
    #
    # De teller staat op *bekeken* pagina's en niet op gehouden documenten,
    # want alleen dan telt hij mee met wat er overgeslagen is.
    bekeken = 0
    if hervat and stand_pad.exists() and uit_pad.exists():
        stand = json.loads(stand_pad.read_text(encoding="utf-8"))
        if stand.get("dump") == spec["dump"]:
            bekeken = int(stand.get("bekeken", 0))
            print(f"  hervatten: de eerste {bekeken:,} pagina's staan er al")
    if not bekeken and uit_pad.exists():
        uit_pad.unlink()

    prog = Progress(project, total=doel)
    buffer: list[Document] = []
    gehouden = overgeslagen = 0
    gezien = 0
    for titel, wikitekst in paginas(pad):
        gezien += 1
        if gezien <= bekeken:
            continue
        tekst = _schoon(project, titel, wikitekst)
        if tekst is None:
            overgeslagen += 1
            continue
        buffer.append(Document(id=f"{project}:{titel}", source=project,
                               license=spec["licentie"], url=_url(project, titel),
                               text=tekst))
        gehouden += 1
        prog.update(1, len(tekst))
        if len(buffer) >= 2000:
            write_jsonl(uit_pad, buffer, append=uit_pad.exists())
            buffer.clear()
            # De stand pas wegschrijven nádat de documenten op schijf staan.
            # Andersom zou een afgebroken run pagina's overslaan die er nooit
            # in gekomen zijn, en dat gat merk je nooit meer.
            stand_pad.write_text(json.dumps(
                {"dump": spec["dump"], "bekeken": gezien, "gehouden": gehouden}),
                encoding="utf-8")
        if doel and gehouden >= doel:
            break
    if buffer:
        write_jsonl(uit_pad, buffer, append=uit_pad.exists())
    stand_pad.write_text(json.dumps(
        {"dump": spec["dump"], "bekeken": gezien, "gehouden": gehouden,
         "klaar": True}), encoding="utf-8")
    prog.done()
    print(f"  {gehouden:,} gehouden, {overgeslagen:,} overgeslagen -> {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("projecten", nargs="*",
                   default=["wikinews", "wikibooks"],
                   
                   help=f"keuze: {' '.join(PROJECTEN)} of 'alles' "
                        f"(= {' '.join(STANDAARD)}, dus zonder de Engelse)")
    p.add_argument("--doel", type=int, default=None)
    p.add_argument("--alleen-downloaden", action="store_true",
                   help="haal de dumps op maar ontleed ze nog niet")
    p.add_argument("--opnieuw", action="store_true",
                   help="begin het ontleden opnieuw in plaats van te hervatten")
    a = p.parse_args()
    namen = list(STANDAARD) if "alles" in a.projecten else a.projecten
    for naam in namen:
        if naam not in PROJECTEN:
            raise SystemExit(f"Onbekend project {naam!r}. Keuze: {list(PROJECTEN)}")
        haal_op(naam, a.doel, alleen_downloaden=a.alleen_downloaden,
                hervat=not a.opnieuw)
