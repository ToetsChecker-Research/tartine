"""EUR-Lex: EU-wetgeving via Cellar, in het Nederlands en het Engels.

Waarom deze bron
----------------
Twee redenen, en de tweede is de interessantste.

De eerste is volume in het Nederlands. Verordeningen, richtlijnen, besluiten en
de bijbehorende toelichtingen van 1951 tot nu, en dat is juridisch-bestuurlijk
proza van een ander soort dan het Nederlandse: EU-teksten hebben een eigen
zinsbouw met lange overwegingen ("Overwegende hetgeen volgt"), genummerde
artikelen en veel definities.

De tweede: **hetzelfde document bestaat in beide talen, artikel voor artikel
uitgelijnd.** Dat is geen toeval maar de kern van hoe de EU publiceert. Daarmee
is dit tegelijk Nederlandse pretrainingdata, Engelse pretrainingdata én
vertaalmateriaal, uit één download. Europarl doet dat ook maar is
parlementair; dit is wetgeving.

Licentie
--------
Besluit 2011/833/EU over hergebruik van documenten van de Commissie, en het
auteursrechtbericht op eur-lex.europa.eu: hergebruik is toegestaan, met
bronvermelding, ook commercieel. Dat is dezelfde grondslag als Europarl.

Let op: dat geldt voor de EU-documenten zelf. Nationale omzettingsteksten en
door lidstaten aangeleverde bijlagen kunnen een andere status hebben; die zitten
niet in wat deze fetcher ophaalt (alleen `celex`-documenten van de instellingen).

Hoe het werkt
-------------
Twee stappen, en allebei via een officiële weg zonder sleutel:

1. **Welke documenten bestaan er.** Het SPARQL-endpoint van het Publicatiebureau
   (`publications.europa.eu/webapi/rdf/sparql`) kent elk document als CDM-object.
   We vragen de CELEX-nummers op per documenttype en jaar, want een query zonder
   grens loopt in een time-out.

2. **De tekst.** Cellar levert het document via content-negotiation op
   `http://publications.europa.eu/resource/celex/{celex}`. Gemeten op
   20-08-2026: met `Accept: application/xhtml+xml` en `Accept-Language: nl`
   komt de Nederlandse versie terug (397.296 tekens voor de AVG), met `en` de
   Engelse (353.431). Met `Accept: text/html` geeft dezelfde URL een 404, en
   dat is de valkuil: het lijkt op een document dat niet bestaat terwijl je de
   verkeerde vorm vraagt.

   Cellar is een robuuste dienst (0,32s per document, gemeten 20-08-2026), dus
   deze stap draait in een pool van `--werkers` gelijktijdige verzoeken in
   plaats van één voor één met een pauze. De rem is de concurrency, niet een
   wachttijd per verzoek. Een tijdelijke fout (429 of 5xx) wordt niet als
   "taal bestaat niet" geteld maar opnieuw geprobeerd; blijft hij hangen, dan
   laten we de hele celex liggen tot een volgende run, zodat er nooit een
   halve celex in de ledger komt.

Niet elk document bestaat in elke taal (oude Franse en Duitse teksten van vóór
1973 zijn nooit vertaald). Een ontbrekende taal is dus geen fout; het paar
vervalt en de taal die er wel is gaat gewoon mee.

Gebruik
-------
    python -m src.data.fetch_eurlex --tel                  # hoeveel is er
    python -m src.data.fetch_eurlex --doel 2000            # NL en EN
    python -m src.data.fetch_eurlex --doel 2000 --talen nl # alleen Nederlands
    python -m src.data.fetch_eurlex --vanaf 2004 --tot 2024
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger,  # noqa: E402
                             Progress, write_jsonl)
from src.data.clean import normalize  # noqa: E402

SPARQL = "https://publications.europa.eu/webapi/rdf/sparql"
CELLAR = "http://publications.europa.eu/resource/celex/{celex}"
LICENTIE = "eu-reuse"

# De sectors van het CELEX-nummer die lopende tekst opleveren. Het eerste cijfer
# van een CELEX zegt wat voor document het is:
#   3 = wetgeving (verordeningen, richtlijnen, besluiten)  <- het meeste volume
#   5 = voorbereidende stukken (voorstellen, adviezen)     <- toelichtend proza
#   6 = rechtspraak van het Hof van Justitie               <- redeneerketens
# Sector 1 (verdragen) is klein, 2 en 4 zijn overeenkomsten en overig, 9 is
# parlementaire vragen. Die laatste lijken op onze kamervragen en zijn de moeite
# waard, maar ze staan hier niet aan omdat de vorm per taal sterk verschilt.
SECTORS = {
    "wetgeving": "3",
    "voorbereidend": "5",
    "rechtspraak": "6",
}

_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)


def _celex_lijst(sessie: requests.Session, sector: str, jaar: int,
                 maximaal: int) -> list[str]:
    """De CELEX-nummers van één sector in één jaar.

    Per jaar en niet in één keer: het endpoint kapt een query af die te lang
    duurt, en levert dan een geldige maar onvolledige uitkomst. Een lus per
    jaar is trager en klopt.
    """
    query = f"""
        PREFIX cdm: <http://publications.europa.eu/ontology/cdm#>
        SELECT DISTINCT ?celex WHERE {{
          ?w cdm:resource_legal_id_celex ?celex .
          FILTER(STRSTARTS(STR(?celex), "{sector}{jaar}"))
        }} LIMIT {maximaal}
    """
    # Met herhaling, want een enkele timeout op deze lijst kost een heel jaar
    # aan documenten. De aanroeper vangt de fout, print een regel en gaat naar
    # het volgende jaar; zo is wetgeving 2016 gemist en dat viel pas achteraf
    # op. De lijst wordt één keer per jaar per sector opgehaald, dus drie
    # pogingen met oplopende wachttijd kosten in het slechtste geval een minuut
    # en in het gewone geval niets.
    laatste: Exception | None = None
    for poging in range(3):
        try:
            r = sessie.get(SPARQL, params={"query": query,
                                           "format": "application/sparql-results+json"},
                           timeout=180)
            r.raise_for_status()
            return [b["celex"]["value"]
                    for b in r.json().get("results", {}).get("bindings", [])]
        except (requests.RequestException, ValueError) as e:
            laatste = e
            if poging < 2:
                wacht = 5.0 * (poging + 1)
                print(f"\n  lijst {sector}{jaar} mislukt ({type(e).__name__}), "
                      f"opnieuw over {wacht:.0f}s", flush=True)
                time.sleep(wacht)
    raise laatste


UA = "boterham-corpus/1.0 (onderzoek; open Nederlands taalmodel)"

# Cellar is een publieke dienst; requests.Session is niet gegarandeerd
# thread-safe bij gelijktijdig gebruik. Elke worker krijgt daarom zijn eigen
# sessie via thread-local opslag, zodat de verbindingspool per thread staat.
_lokaal = threading.local()

# Codes waarbij het document er wél is maar de dienst even niet levert. Die
# mogen niet als "taal ontbreekt" tellen, want dan zou de celex de ledger in
# gaan en komt hij nooit meer terug. Bij een van deze codes proberen we opnieuw
# en, als het blijft mislukken, laten we de hele celex liggen tot de volgende
# run.
_TIJDELIJK = {429, 500, 502, 503, 504}


def _sessie() -> requests.Session:
    s = getattr(_lokaal, "sessie", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        _lokaal.sessie = s
    return s


def _fetch(celex: str, taal: str, pauze: float,
           retries: int = 4) -> tuple[str, str, str, str]:
    """Haal één document in één taal op. Geeft (celex, taal, status, tekst).

    status is een van:
      "ok"        - 200 met tekst, `tekst` is genormaliseerd
      "afwezig"   - deze taal bestaat niet voor deze celex (definitief)
      "tijdelijk" - de dienst leverde niet na `retries` pogingen; opnieuw later

    `Accept: application/xhtml+xml` is niet optioneel: met `text/html` geeft
    Cellar 404 op precies dezelfde URL.
    """
    sessie = _sessie()
    url = CELLAR.format(celex=celex)
    kop = {"Accept": "application/xhtml+xml", "Accept-Language": taal}
    for poging in range(retries):
        try:
            r = sessie.get(url, timeout=180, allow_redirects=True, headers=kop)
        except requests.RequestException:
            time.sleep(1.5 * (poging + 1))
            continue
        if r.status_code == 200:
            if not r.text:
                return celex, taal, "afwezig", ""
            ruw = _SCRIPT.sub(" ", r.text)
            ruw = html.unescape(_TAG.sub(" ", ruw))
            if pauze:
                time.sleep(pauze)
            return celex, taal, "ok", normalize(ruw, strip_html=False)
        if r.status_code in _TIJDELIJK:
            time.sleep(1.5 * (poging + 1))
            continue
        # 404 en alle andere codes: deze taal is er niet. Dat is de normale
        # uitkomst voor documenten die nooit in het Nederlands of Engels zijn
        # verschenen, dus geen reden om te blijven proberen.
        return celex, taal, "afwezig", ""
    return celex, taal, "tijdelijk", ""


def _blokken(rij: list[str], grootte: int):
    for i in range(0, len(rij), grootte):
        yield rij[i:i + grootte]


def tel(sessie: requests.Session, vanaf: int, tot: int) -> None:
    print(f"  {'sector':<16}{'jaar':>6}{'documenten':>12}")
    for naam, sector in SECTORS.items():
        # Eén steekproefjaar per sector: de hele reeks tellen kost net zoveel
        # tijd als hem ophalen, en de orde van grootte is wat we willen weten.
        jaar = min(2020, tot)
        n = len(_celex_lijst(sessie, sector, jaar, 100_000))
        print(f"  {naam:<16}{jaar:>6}{n:>12,}")
        print(f"  {'':<16}{'':>6}{'  x ' + str(tot - vanaf + 1) + ' jaren ':>12}"
              f" = ruwweg {n * (tot - vanaf + 1):,}")


def _pad(taal: str) -> Path:
    return CORPUS_DIR / ("eurlex.jsonl.gz" if taal == "nl"
                         else f"eurlex_{taal}.jsonl.gz")


def haal_op(doel: int, talen: tuple[str, ...], vanaf: int, tot: int,
            sectors: tuple[str, ...], pauze: float, min_tekens: int,
            werkers: int) -> None:
    sessie = requests.Session()
    sessie.headers["User-Agent"] = UA
    ledger = Ledger("eurlex")
    prog = Progress("eurlex", total=doel * len(talen))
    buffers: dict[str, list[Document]] = {t: [] for t in talen}
    gehouden = {t: 0 for t in talen}
    overgeslagen = ontbrekend = tijdelijk = 0
    # Eén celex is klaar zodra al zijn talen terug zijn. We verwerken per blok
    # celexen: alle (celex, taal)-verzoeken van het blok gaan tegelijk de pool
    # in, en pas als het hele blok binnen is schrijven we het weg en committen
    # we de celexen in de ledger. Wordt de run midden in een blok afgebroken,
    # dan is er van dat blok niets gecommit en wordt het in zijn geheel opnieuw
    # opgehaald. Dat houdt dezelfde garantie als de seriële versie: een celex
    # staat nooit in de ledger zonder dat zijn tekst op schijf staat.
    blokgrootte = max(werkers * 16, 64)

    def flush(commit: list[str]) -> None:
        for taal, buf in buffers.items():
            if buf:
                pad = _pad(taal)
                write_jsonl(pad, buf, append=pad.exists())
                buf.clear()
        for c in commit:
            ledger.add(c)
        if commit:
            ledger.flush()

    klaar = False
    with ThreadPoolExecutor(max_workers=werkers) as pool:
        for sector in sectors:
            if klaar:
                break
            for jaar in range(vanaf, tot + 1):
                if klaar:
                    break
                try:
                    celexen = _celex_lijst(sessie, SECTORS[sector], jaar, 20_000)
                except (requests.RequestException, ValueError) as e:
                    print(f"\n  {sector} {jaar}: lijst mislukt "
                          f"({type(e).__name__})")
                    continue

                te_doen = []
                for celex in celexen:
                    if celex in ledger:
                        overgeslagen += 1
                    else:
                        te_doen.append(celex)

                for blok in _blokken(te_doen, blokgrootte):
                    if klaar:
                        break
                    futures = [pool.submit(_fetch, celex, taal, pauze)
                               for celex in blok for taal in talen]
                    per_celex: dict[str, dict[str, tuple[str, str]]] = \
                        defaultdict(dict)
                    for f in as_completed(futures):
                        celex, taal, status, tekst = f.result()
                        per_celex[celex][taal] = (status, tekst)

                    commit: list[str] = []
                    for celex, resultaten in per_celex.items():
                        # Bleef één taal tijdelijk hangen, dan laten we de hele
                        # celex liggen: niets wegschrijven en niet committen,
                        # zodat de volgende run hem compleet opnieuw ophaalt en
                        # er geen dubbele documenten ontstaan.
                        if any(resultaten.get(t, ("tijdelijk", ""))[0]
                               == "tijdelijk" for t in talen):
                            tijdelijk += 1
                            continue
                        for taal in talen:
                            status, tekst = resultaten[taal]
                            if status == "ok" and len(tekst) >= min_tekens:
                                bron = ("eurlex" if taal == "nl"
                                        else f"eurlex_{taal}")
                                buffers[taal].append(Document(
                                    id=f"{bron}:{celex}", source=bron,
                                    license=LICENTIE,
                                    url="https://eur-lex.europa.eu/legal-content/"
                                        f"{taal.upper()}/TXT/?uri=CELEX:{celex}",
                                    text=tekst, date=str(jaar),
                                    meta={"celex": celex, "sector": sector}))
                                gehouden[taal] += 1
                                prog.update(1, len(tekst))
                            else:
                                ontbrekend += 1
                        commit.append(celex)

                    flush(commit)
                    if sum(gehouden.values()) >= doel * len(talen):
                        klaar = True

    ledger.close()
    prog.done()
    for taal in talen:
        print(f"  {taal}: {gehouden[taal]:,} documenten")
    print(f"  {overgeslagen:,} al binnen, {ontbrekend:,} keer geen tekst in die "
          f"taal, {tijdelijk:,} celex blijven liggen (dienst gaf niet thuis)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--doel", type=int, default=1000, help="documenten per taal")
    p.add_argument("--talen", default="nl,en")
    p.add_argument("--vanaf", type=int, default=2004)
    p.add_argument("--tot", type=int, default=2025)
    p.add_argument("--sectors", default="wetgeving",
                   help=f"kommagescheiden: {' '.join(SECTORS)}")
    p.add_argument("--werkers", type=int, default=16,
                   help="gelijktijdige verzoeken naar Cellar; de rem is nu de "
                        "concurrency, niet een pauze per verzoek")
    p.add_argument("--pauze", type=float, default=0.0,
                   help="extra seconden per verzoek binnen een worker; 0 = uit")
    p.add_argument("--min-tekens", type=int, default=1500)
    p.add_argument("--tel", action="store_true", help="alleen tellen")
    a = p.parse_args()

    s = requests.Session()
    s.headers["User-Agent"] = UA
    print("[eurlex] EUR-Lex via Cellar (besluit 2011/833/EU)")
    if a.tel:
        tel(s, a.vanaf, a.tot)
    else:
        haal_op(a.doel, tuple(a.talen.split(",")), a.vanaf, a.tot,
                tuple(a.sectors.split(",")), a.pauze, a.min_tekens, a.werkers)
