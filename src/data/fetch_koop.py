"""Haalt Nederlandse overheidspublicaties op via de SRU-dienst van KOOP.

Waarom deze bron het hart van het corpus is:

  Deze teksten zijn vrij te hergebruiken, maar op twee verschillende gronden,
  en dat onderscheid hoort in het datasheet te staan.

  Artikel 11 Auteurswet zegt dat er geen auteursrecht rust op wetten,
  besluiten, verordeningen en rechterlijke uitspraken, uitgegeven door de
  openbare macht. Dat dekt het Basiswettenbestand en het Staatsblad.

  Een debatverslag of een memorie van toelichting is geen van die vier. Die
  vallen onder artikel 15b: werk dat door of vanwege de openbare macht openbaar
  is gemaakt mag verder worden verveelvoudigd, tenzij het auteursrecht
  uitdrukkelijk is voorbehouden. Ruimer in bereik, maar met een uitzondering
  die artikel 11 niet kent, en alleen geldig waar de openbare macht zelf maker
  of rechtverkrijgende is.

  Let daarom op bijlagen bij Kamerstukken: een extern onderzoeksrapport of een
  ingezonden stuk kan auteursrecht van derden dragen.

  De grondslag per collectie staat in `BRON_LICENTIE` in common.py. Het
  materiaal ligt gratis en volledig open op repository.overheid.nl.

  Beschikbaar (stand van deze repo):
    6.6M  officiele publicaties totaal
    341k  Kamerstukken   - nota's, memories van toelichting, rapporten
     62k  Handelingen    - woordelijke verslagen van Kamerdebatten
      -   Staatsblad, Staatscourant, Tractatenblad, gemeenteblad
      -   BWB            - het volledige Basiswettenbestand

  Handelingen zijn bijzonder waardevol: woordelijk uitgeschreven, natuurlijk
  gesproken Nederlands met interrupties, argumentatie en onderbrekingen.
  Dat soort taal zit nauwelijks in Wikipedia en is precies wat een model nodig
  heeft om vloeiend Nederlands te leren in plaats van encyclopedisch.
"""

from __future__ import annotations

import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (BRON_LICENTIE, CORPUS_DIR, Document,  # noqa: E402
                             Ledger, Progress, Throttle, haal_met_geduld,
                             start_waakhond, tempo_bewaren, schrijf_en_boek,
                             write_jsonl)
from src.data.clean import normalize  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

SRU = "https://repository.overheid.nl/sru"
NS = {
    "sru": "http://docs.oasis-open.org/ns/search-ws/sruResponse",
    "gzd": "http://standaarden.overheid.nl/sru",
    "dcterms": "http://purl.org/dc/terms/",
}

# De verzamelingen die we ophalen. `query` is CQL zoals KOOP het verwacht.
COLLECTIES = {
    "handelingen": dict(
        query="(c.product-area==officielepublicaties and dt.type==Handeling)",
        beschrijving="Woordelijke verslagen van Kamerdebatten"),
    "kamerstukken": dict(
        query="(c.product-area==officielepublicaties and dt.type==Kamerstuk)",
        beschrijving="Nota's, memories van toelichting, rapporten"),
    # De rijkste bron voor vraag-antwoordgedrag die publiek domein is. Elk
    # document is een Kamerlid dat iets vraagt en een minister die antwoordt,
    # in gewoon Nederlands, over elk denkbaar onderwerp. Precies de vorm die een
    # model moet leren om te antwoorden in plaats van door te ratelen, en de
    # onderwerpsbreedte die encyclopedische tekst niet geeft.
    "kamervragen": dict(
        query='(c.product-area==officielepublicaties and '
              'w.publicatienaam=="Kamervragen (Aanhangsel)")',
        beschrijving="Kamervragen met de antwoorden van de regering"),
    "kamervragen_open": dict(
        query='(c.product-area==officielepublicaties and '
              'w.publicatienaam=="Kamervragen zonder antwoord")',
        beschrijving="Kamervragen zonder antwoord"),
    "staatscourant": dict(
        query="(c.product-area==officielepublicaties and w.publicatienaam==Staatscourant)",
        beschrijving="Officiele mededelingen en regelingen"),
    "staatsblad": dict(
        query="(c.product-area==officielepublicaties and w.publicatienaam==Staatsblad)",
        beschrijving="Gepubliceerde wetten en besluiten"),
    "tractatenblad": dict(
        query="(c.product-area==officielepublicaties and w.publicatienaam==Tractatenblad)",
        beschrijving="Verdragen"),
    # Het Basiswettenbestand zit niet in repository.overheid.nl/sru maar in een
    # eigen zoekdienst met SRU 1.2 en een eigen recordformaat. Tot 14-09-2026
    # stond hier `cql.allRecords=1` met `x-connection=BWB` tegen de gewone
    # dienst, en die negeert die parameter: `wetten.jsonl.gz` bevatte 61.774
    # willekeurige officiële publicaties, waarvan 45.892 gemeentebladen en geen
    # enkele wet. Dat bestand heet nu `koop_gemengd.jsonl.gz`.
    #
    # `geldigheidsdatum` op vandaag geeft elke regeling één keer, in de versie
    # die nu geldt (22.238 op 14-09-2026). Zonder die voorwaarde komt elke
    # historische toestand apart mee (148.242), en dat is vooral herhaling.
    "wetten": dict(
        sru="https://zoekservice.overheid.nl/sru/Search", versie="1.2",
        query="overheidbwb.geldigheidsdatum=={vandaag}", extra="&x-connection=BWB",
        beschrijving="Basiswettenbestand: alle geldende Nederlandse regelgeving"),

    # --- De decentrale bladen -----------------------------------------------
    #
    # Dit is verreweg de grootste voorraad die dit project nog niet heeft
    # aangeraakt, en hij stond er niet in omdat de landelijke collecties in een
    # andere product-area zitten. Gemeenten, provincies, waterschappen en
    # gemeenschappelijke regelingen publiceren hier hun verordeningen,
    # besluiten, vergunningen en bekendmakingen. Samen zijn dat miljoenen
    # documenten per jaar, en de reeks loopt vanaf 2014 (gemeenteblad en
    # provinciaal blad) respectievelijk 2015 (waterschapsblad).
    #
    # Het register is niet hetzelfde als dat van de Handelingen, en dat is
    # precies de winst: dit is bestuurlijk Nederlands over concrete, lokale
    # onderwerpen (een uitrit, een subsidie, een kapvergunning) in plaats van
    # landelijk beleidsproza. Wat je erbij moet weten voordat je gewicht geeft:
    # een flink deel is sjabloon. Duizenden vergunningen verschillen alleen in
    # de straatnaam. De ontdubbeling in `bouw_corpus` vangt de letterlijke
    # herhaling, maar bijna-dubbelen op MinHash kosten hier meer tijd dan bij
    # welke andere bron ook. Meet dat vóór je de mix aanpast.
    #
    # De aantallen zijn gemeten op 20-08-2026 met `--tel` en staan erbij omdat
    # ze de volgorde bepalen waarin je ze aanzet. Niet gestart: eerst het
    # corpus opnieuw bouwen met wat er ligt.
    #
    # Let op het indexveld: `w.publicatienaam`, niet `dt.type`. Met `dt.type`
    # geeft de SRU-dienst nul records terug zonder een diagnostic, dus het lijkt
    # op een lege collectie in plaats van op een verkeerde vraag. En niet op
    # `c.product-area==lokalebekendmakingen`: dat bestaat wel en levert 6.201
    # records, terwijl deze vier onder `officielepublicaties` zitten.
    "gemeenteblad": dict(
        query="(c.product-area==officielepublicaties and "
              "w.publicatienaam==Gemeenteblad)",
        beschrijving="Gemeentelijke verordeningen en bekendmakingen (4,6M)"),
    "waterschapsblad": dict(
        query="(c.product-area==officielepublicaties and "
              "w.publicatienaam==Waterschapsblad)",
        beschrijving="Keuren, leggers en besluiten van waterschappen (210k)"),
    "provinciaalblad": dict(
        query="(c.product-area==officielepublicaties and "
              'w.publicatienaam=="Provinciaal blad")',
        beschrijving="Provinciale verordeningen en besluiten (148k)"),
    "bladgr": dict(
        query="(c.product-area==officielepublicaties and "
              'w.publicatienaam=="Blad gemeenschappelijke regeling")',
        beschrijving="Besluiten van gemeenschappelijke regelingen (17k)"),
}

# Valt terug op art. 15b: dat is de ruimere grondslag, dus een collectie die
# hier per ongeluk niet in BRON_LICENTIE staat krijgt niet stilzwijgend de
# sterkere claim van art. 11.
STANDAARD_LICENTIE = "pd-art15b-aw"

# Niet elk Handelingen-document is een debat. Ruim de helft bestaat uit
# procedurele sjablonen: stemmingslijsten, "Regeling van werkzaamheden",
# ingekomen stukken, openingen en sluitingen. Die herhalen dezelfde formules
# eindeloos en leren een model niets, terwijl ze wel de helft van je
# downloadtijd en je tokenbudget opeten.
#
# KOOP zet het documenttype in <subrubriek>, dus we kunnen het weggooien
# voordat we het ophalen in plaats van achteraf met heuristieken.
SUBRUBRIEK_UIT = {
    "stemmingen", "stemming", "mededelingen", "regeling van werkzaamheden",
    "lijst van ingekomen stukken", "stukkenlijst", "besluitenlijst", "opening",
    "sluiting", "aanbieding", "beediging", "beëdiging", "noten", "overig",
    "ingekomen stukken",
}

# Boilerplate die in vrijwel elke overheidspublicatie staat en niets toevoegt.
_KOP_RUIS = re.compile(
    r"^\s*(?:Tweede|Eerste)\s+Kamer(?:\s+der\s+Staten-Generaal)?\s*,?\s*"
    r"(?:vergaderjaar\s+\d{4}[-–]\d{4}\s*,?\s*)?(?:\d+\s*,?\s*)*(?:nr\.\s*\d+)?\s*$",
    re.IGNORECASE | re.MULTILINE)
_PAGINA = re.compile(r"^\s*(?:blz\.|pagina|Pagina)\s*\d+\s*$", re.MULTILINE)
_SDU = re.compile(r"^\s*(?:sdu\s+uitgevers?|'s-Gravenhage|ISSN\s*[\d-]+).*$",
                  re.IGNORECASE | re.MULTILINE)


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-corpus/1.0 (open Nederlands taalmodel; publiek domein-data)",
        "Accept-Encoding": "gzip, deflate",
    })
    a = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=2)
    s.mount("https://", a)
    return s


def _dienst(spec: dict) -> tuple[str, str, str, str]:
    """(sru-adres, versie, query, extra) voor een collectie."""
    query = spec["query"].replace("{vandaag}", time.strftime("%Y-%m-%d"))
    return (spec.get("sru", SRU), spec.get("versie", "2.0"), query,
            spec.get("extra", ""))


def tel(sess: requests.Session, query: str, extra: str = "",
        sru: str = SRU, versie: str = "2.0") -> int:
    url = (f"{sru}?operation=searchRetrieve&version={versie}&maximumRecords=1"
           f"&query={quote(query)}{extra}")
    r = sess.get(url, timeout=60)
    # SRU 2.0 zet een voorvoegsel voor de tag, de BWB-dienst (1.2) niet.
    m = re.search(r"<(?:sru:)?numberOfRecords>(\d+)", r.text)
    return int(m.group(1)) if m else 0


def _records(sess: requests.Session, query: str, extra: str, start: int, aantal: int,
             throttle=None, sru: str = SRU, versie: str = "2.0"):
    """Een SRU-pagina ophalen en (id, titel, datum, xml-url) teruggeven."""
    url = (f"{sru}?operation=searchRetrieve&version={versie}"
           f"&startRecord={start}&maximumRecords={aantal}&query={quote(query)}{extra}")
    if throttle is not None:
        # Korter en met minder pogingen dan bij documenten: een lijstpagina is
        # klein (gemeten 0,5s voor 50 records) en een die niet binnen een minuut
        # komt, komt niet. Vijf pogingen van twee minuten betekende tien minuten
        # stilstand per positie, en dat is precies hoe deze fetcher vastliep.
        r = haal_met_geduld(sess, url, throttle, pogingen=3, timeout=60)
        if r is None:
            return [], -1          # -1 = tijdelijk mislukt, niet "collectie op"
    else:
        r = sess.get(url, timeout=120)
        r.raise_for_status()
    root = ET.fromstring(r.content)

    uit = []
    ruw = 0
    for rec in root.iter():
        if not rec.tag.endswith("}record"):
            continue
        ruw += 1
        ident = titel = datum = xml_url = subrubriek = ""
        for el in rec.iter():
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "identifier" and not ident:
                ident = (el.text or "").strip()
            elif tag == "title" and not titel:
                titel = (el.text or "").strip()
            elif tag in ("issued", "date", "available") and not datum:
                datum = (el.text or "").strip()
            elif tag == "subrubriek" and not subrubriek:
                subrubriek = (el.text or "").strip()
            elif tag == "itemUrl" and el.get("manifestation") == "xml":
                xml_url = (el.text or "").strip()
            elif tag == "locatie_toestand" and not xml_url:
                # Het BWB-formaat: de xml van de geldende toestand.
                xml_url = (el.text or "").strip()
        if xml_url and subrubriek.lower() not in SUBRUBRIEK_UIT:
            uit.append((ident or xml_url, titel, datum, xml_url))
    # `ruw` apart teruggeven: een pagina kan best 200 records bevatten die
    # allemaal door het subrubriek-filter vallen. Dat betekent "sla over", niet
    # "einde van de collectie". Zonder dit onderscheid stopt de hele run bij de
    # eerste pagina die toevallig alleen stemmingslijsten bevat.
    return uit, ruw


def _spreker_label(wie) -> str:
    """"Mevrouw Noorman-den Uyl (PvdA):" uit een <wie>-element.

    De Handelingen zetten de sprekersaanduiding niet als tekst in de XML maar
    als drie losse velden:

        <wie><aanspr>Mevrouw</aanspr><naam>Kant</naam><partij>SP</partij></wie>

    De haakjes en de dubbele punt bestaan alleen in de opgemaakte versie. Een
    boomwandeling die alle tekstknopen aan elkaar plakt levert daarom
    "Mevrouw Kant SP Voorzitter! Vertrouwen is mooi" op, en dat is geen
    Nederlandse zin. Op 19-08-2026 gemeten: 515 van de 1.500 bekeken
    debatdocumenten begonnen een beurt zo, en handelingen plus kamerdebatten
    zijn samen de grootste bron na Wikipedia.

    Waarom dat erger is dan het eruit ziet: het model leert hier een zinsvorm
    uit waarin een eigennaam en een partijafkorting zonder leesteken tegen de
    volgende hoofdzin aan staan. Dat is precies het patroon dat een
    grammaticacontrole later fout moet rekenen.
    """
    veld = {}
    for kind in wie:
        naam = kind.tag.rsplit("}", 1)[-1].lower()
        if kind.text and kind.text.strip():
            veld[naam] = " ".join(kind.text.split())
    naam = veld.get("naam", "")
    if not naam:
        return ""
    kop = " ".join(x for x in (veld.get("aanspr", ""), naam) if x)
    if veld.get("partij"):
        kop += f" ({veld['partij']})"
    if veld.get("functie"):
        kop += f", {veld['functie']}"
    return kop + ":"


def _tekst_uit_xml(data: bytes) -> str:
    """Alle tekstknopen samenvoegen, alinea's respecterend."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return ""

    delen: list[str] = []

    def loop(el):
        tag = el.tag.rsplit("}", 1)[-1].lower()
        # Metadatablokken bevatten geen proza maar wel veel tekst.
        if tag in ("meta", "metadata", "owmskern", "owmsmantel", "tpmeta"):
            return
        # De BWB-toestand draagt bij elk artikel een blok publicatie- en
        # inwerkingtredingsgegevens ("1810 285 21-04-1810 21-05-1810"), plus
        # redactionele wijzigingslogs. Allemaal getallen zonder zin.
        if tag in ("meta-data", "brondata", "jcis", "jci", "bwb-inputbestand",
                   "bwb-wijzigingen", "redactionele-correcties", "redactie"):
            return
        # De sprekersaanduiding krijgt zijn leestekens terug in plaats van
        # veld voor veld te worden uitgestort. Zie _spreker_label.
        if tag == "wie":
            label = _spreker_label(el)
            if label:
                delen.append(label)
            delen.append("\n\n")
            return
        # <voorz> is de voorzitter en heeft geen <wie>: die staat er in de
        # opgemaakte versie als "De voorzitter:" boven.
        if tag == "voorz":
            delen.append("\n\n")
            delen.append("De voorzitter:")
            delen.append("\n\n")
        if el.text and el.text.strip():
            delen.append(el.text.strip())
        for kind in el:
            loop(kind)
            if kind.tail and kind.tail.strip():
                delen.append(kind.tail.strip())
        # Blokelementen krijgen een alinea-einde zodat structuur overleeft.
        if tag in ("al", "p", "para", "titel", "kop", "lid", "artikel",
                   "spreker", "tekst", "item", "li", "divisie"):
            delen.append("\n\n")

    loop(root)
    tekst = " ".join(d for d in delen if d)
    tekst = re.sub(r"\s*\n\n\s*", "\n\n", tekst)
    tekst = _KOP_RUIS.sub("", tekst)
    tekst = _PAGINA.sub("", tekst)
    tekst = _SDU.sub("", tekst)
    return normalize(tekst, strip_html=False)


def haal_op(collectie: str, doel: int = 20_000, workers: int = 6,
            paginagrootte: int = 200, min_tekens: int = 400,
            start_rps: float = 3.0) -> Path:
    if collectie not in COLLECTIES:
        raise KeyError(f"Onbekende collectie '{collectie}'. Keuze: {list(COLLECTIES)}")
    spec = COLLECTIES[collectie]
    sru, versie, query, extra = _dienst(spec)

    sess = _sessie()
    beschikbaar = tel(sess, query, extra, sru, versie)
    print(f"\n[{collectie}] {spec['beschrijving']}")
    print(f"  beschikbaar : {beschikbaar:,} documenten")
    print(f"  doel        : {doel:,}")

    ledger = Ledger(f"koop_{collectie}")
    uit_pad = CORPUS_DIR / f"{collectie}.jsonl.gz"
    print(f"  al binnen   : {len(ledger):,}")

    throttle = Throttle(start_rps=start_rps, bron=f"koop_{collectie}")
    if throttle.rps != start_rps:
        print(f"  tempo       : {throttle.rps:.1f}/s onthouden van de vorige run")
    prog = Progress(collectie, total=doel)
    # `doel` is het totaal dat binnen moet zijn, niet de aanwas van deze run.
    # Zonder `binnen` keek de lus alleen naar `verzameld` en liep `wetten` op
    # 22-08-2026 door tot 61.774 op een doel van 60.000, met 7,2M posities nog
    # te gaan, terwijl de zeven taken erachter stilstonden.
    binnen = len(ledger)
    prog.n = binnen
    verzameld = 0
    paginas = 0
    start = 1

    def download(item):
        ident, titel, datum, url = item
        try:
            r = haal_met_geduld(sess, url, throttle)
            if r is None:
                return None
            tekst = _tekst_uit_xml(r.content)
            if len(tekst) < min_tekens:
                return None
            # De SRU-titel is bij overheidspublicaties vaak woordelijk de eerste
            # zin van het document zelf. Blind vooraan plakken maakt van elk kort
            # stuk een halve duplicaat, waar het herhalingsfilter terecht op
            # aanslaat. Alleen toevoegen als hij er echt nog niet staat.
            # Vergelijken op alleen letters en cijfers: de titel staat vaak
            # woordelijk in de body maar met andere spatiering rond leestekens.
            kern = "".join(c for c in titel[:70].lower() if c.isalnum())
            kop = "".join(c for c in tekst[:500].lower() if c.isalnum())
            if titel and kern and kern not in kop:
                tekst = f"{titel}\n\n{tekst}"
            return Document(id=ident, text=tekst, source=collectie,
                            license=BRON_LICENTIE.get(collectie, STANDAARD_LICENTIE),
                            url=url, date=datum)
        except Exception:
            return None

    buffer: list[Document] = []
    # De ledger wordt pas na het wegschrijven bijgewerkt en kan een document
    # dat nog in de buffer zit dus niet herkennen. Deze set vangt dat op.
    bezig: set[str] = set()
    # Hoe vaak dezelfde positie mag mislukken voordat we hem overslaan. Zonder
    # deze grens loopt de lus eeuwig op een pagina die blijft weigeren: vijf
    # pogingen van twee minuten, dan opnieuw, en de fetcher staat stil zonder
    # dat er iets in de log verschijnt. Een collectie van 341.368 records
    # verliezen omdat pagina 4.100 stuk is, is een slechtere uitkomst dan die
    # ene pagina missen.
    MAX_POGINGEN_PER_POSITIE = 3
    mislukt_hier = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while binnen + verzameld < doel and start <= max(beschikbaar, 1):
            try:
                pagina, ruw = _records(sess, query, extra, start, paginagrootte,
                                       throttle, sru, versie)
            except Exception as e:
                mislukt_hier += 1
                print(f"\n  SRU-fout op positie {start:,} "
                      f"({mislukt_hier}/{MAX_POGINGEN_PER_POSITIE}): "
                      f"{type(e).__name__}", flush=True)
                if mislukt_hier >= MAX_POGINGEN_PER_POSITIE:
                    print(f"  positie {start:,} overgeslagen", flush=True)
                    start += paginagrootte
                    mislukt_hier = 0
                else:
                    time.sleep(5)
                continue
            if ruw < 0:
                # De server had het druk. Zelfde positie opnieuw, maar niet
                # onbeperkt.
                mislukt_hier += 1
                if mislukt_hier >= MAX_POGINGEN_PER_POSITIE:
                    print(f"\n  positie {start:,} blijft mislukken, overgeslagen",
                          flush=True)
                    start += paginagrootte
                    mislukt_hier = 0
                continue
            mislukt_hier = 0
            start += paginagrootte
            if ruw == 0:
                break              # de collectie is echt op
            if not pagina:
                continue           # hele pagina weggefilterd, gewoon doorlopen

            nieuw = [it for it in pagina
                     if it[0] not in ledger and it[0] not in bezig]
            paginas += 1
            if paginas % 25 == 0:
                # Zichtbaar houden hoe ver de paginering staat. Zonder dit is
                # een run die vroegtijdig stopt niet te onderscheiden van een
                # run die gewoon traag is.
                print(f"\n  [pagina {paginas}, positie {start:,}/{beschikbaar:,}, "
                      f"{verzameld:,} nieuw]", flush=True)
            if not nieuw:
                continue

            bezig.update(it[0] for it in nieuw)
            for fut in as_completed([pool.submit(download, it) for it in nieuw]):
                doc = fut.result()
                if doc is None:
                    continue
                buffer.append(doc)
                verzameld += 1
                prog.update(1, len(doc.text.encode("utf-8")))
                if binnen + verzameld >= doel:
                    break

            if len(buffer) >= 200:
                schrijf_en_boek(uit_pad, buffer, ledger)

    schrijf_en_boek(uit_pad, buffer, ledger)
    ledger.close()
    prog.done()
    tempo_bewaren(f"koop_{collectie}", throttle.rps, throttle.n_ok, throttle.n_429)
    print(throttle.report())
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse

    # Een download van uren is weg als de laptop ondertussen gaat slapen.
    blijf_wakker("boterham-download")
    start_waakhond(minuten=25)
    p = argparse.ArgumentParser(description="Overheidspublicaties ophalen (publiek domein)")
    p.add_argument("collecties", nargs="*", default=["handelingen"],
                   help=f"keuze: {' '.join(COLLECTIES)} of 'alles'")
    p.add_argument("--doel", type=int, default=20_000, help="documenten per collectie")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rps", type=float, default=3.0,
                   help="startsnelheid in verzoeken per seconde; past zich aan")
    p.add_argument("--tel", action="store_true", help="alleen tellen, niets downloaden")
    a = p.parse_args()

    namen = list(COLLECTIES) if "alles" in a.collecties else a.collecties

    if a.tel:
        s = _sessie()
        totaal = 0
        for n in namen:
            sru, versie, query, extra = _dienst(COLLECTIES[n])
            spec = COLLECTIES[n]
            c = tel(s, query, extra, sru, versie)
            totaal += c
            print(f"  {n:16s} {c:>10,}  {spec['beschrijving']}")
        print(f"  {'TOTAAL':16s} {totaal:>10,}")
    else:
        for n in namen:
            haal_op(n, doel=a.doel, workers=a.workers, start_rps=a.rps)
