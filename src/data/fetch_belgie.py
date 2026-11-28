"""Belgische wetgeving uit de Justel-databank van het Belgisch Staatsblad.

Waarom deze bron
----------------
Het Nederlands van Vlaanderen is niet hetzelfde Nederlands. Andere
juridische terminologie ("decreet", "besluit van de Vlaamse Regering",
"ordonnantie"), andere instellingen, deels andere woordkeus en zinsbouw. Een
model dat alleen op Nederlandse overheidsteksten traint kent de helft van het
Nederlandse taalgebied niet, en dat is een gat dat met meer Nederlandse
Kamerstukken niet dichtgaat.

Daar komt volume bij: het Belgisch Staatsblad publiceert sinds 1830 en Justel
bevat de geconsolideerde wetgeving. Meerdere miljarden tokens, publiek domein
op dezelfde grond als in Nederland (overheidsteksten).

Licentie
--------
Belgische wetgeving is vrij van auteursrecht: artikel XI.172 §2 van het Wetboek
van economisch recht sluit officiële akten van de overheid uit van
auteursrechtelijke bescherming. Dat is de Belgische tegenhanger van artikel 11
van onze Auteurswet. De databank Justel zelf is een dienst van de FOD Justitie;
wij nemen er de akten uit, niet de databankstructuur.

Hoe het werkt, en waarom zo
---------------------------
Justel heeft geen open API en geen bulkexport. Wat het wel heeft is een
voorspelbaar dossiernummer: `JJJJMMDDNN`, dus de datum van de akte plus een
volgnummer van twee cijfers. Daarmee is de databank af te lopen zonder te
hoeven zoeken.

Een misser geeft exact de paginachrome terug en geen foutcode. Daarom is de
grens op tekstlengte en niet op HTTP-status: onder `MIN_TREFFER` tekens is het
geen document. Dat is een heuristiek en die hoort hier expliciet te staan,
want als Justel ooit zijn sjabloon verandert, verandert die grens mee. Gemeten
op 22-08-2026: een lege pagina levert na opschonen 256 tekens op, de kortste
echte akte die we tegenkwamen 3.635.

Wat er op 22-08-2026 gemeten is, en waarom de constanten staan zoals ze staan
----------------------------------------------------------------------------
Drie dagen volledig afgelopen tot volgnummer 99:

    2010-12-23   59 akten, laatste op volgnummer 60, grootste gat 1
    2020-04-30   43 akten, laatste op volgnummer 47, grootste gat 3
    2021-12-28    2 akten, laatste op volgnummer  2, grootste gat 0

Daar komen twee grenzen uit die allebei te krap stonden. `MAX_PER_DAG` stond op
60 terwijl er een dag bestaat waarvan de laatste akte precies op 60 zit: een
akte drukker en de dag werd stilzwijgend afgekapt. `MISSERS_OP_RIJ` stond op 4
terwijl er in het wild een gat van 3 voorkomt, dus een ruimer gat en de rest van
die dag was weggevallen. Beide staan nu ruim, en dat kost niets meer omdat een
blok volgnummers in een keer wordt opgevraagd.

Snelheid, en waarom dit eerst niet opschoot
-------------------------------------------
Justel doet er twee tot vier seconden over per pagina, en die tijd is wachten,
geen rekenwerk. Een verzoek tegelijk komt daarmee uit op een kwart document per
seconde, en dat is de reden dat deze fetcher in twaalf uur 54 akten binnenhaalde.
Gemeten op 22-08-2026 over 48 verzoeken, drie keer achter elkaar:

     6 workers   1,97 verzoeken/s   mediaan 3,1 s   0 fouten
    12 workers   5,47 verzoeken/s   mediaan 2,1 s   0 fouten
    20 workers   6,88 verzoeken/s   mediaan 2,3 s   0 fouten

De mediaan per verzoek loopt niet op, dus de dienst knijpt niet af; wat we zien
is gewoon parallelle wachttijd. Twaalf is het punt waar de winst afvlakt: van 6
naar 12 is bijna drie keer zo snel, van 12 naar 20 nog een kwart erbij voor
bijna dubbel zoveel gelijktijdige verzoeken. Daarom staat de standaard op 12 en
niet hoger: dit is een ministeriele dienst zonder API en de laatste 25% is die
extra belasting niet waard.

De tweede reden dat het niet opschoot was ernstiger en niet zichtbaar in de
teller: **alleen treffers gingen in de ledger, missers niet.** Bij elke herstart
begon de fetcher weer op de eerste dag van het bereik en vroeg hij elke misser
opnieuw op. Dat zijn duizenden verzoeken over grond die al afgelopen was,
voordat er ook maar een nieuw document binnenkwam. Vandaar de tweede ledger, op
dagniveau: een dag die helemaal is afgelopen wordt onthouden, en een herstart
slaat hem over zonder een enkel verzoek.

Een dag geldt alleen als afgelopen wanneer er geen enkel verzoek van die dag is
mislukt. Dat is de derde fout die hier zat: een netwerkfout leverde een lege
tekst op, die telde als misser, en na genoeg missers op rij stopte de dag. Een
hapering onderweg kon zo de helft van een dag onzichtbaar weggooien.

De dagledger begon niet leeg. De oude walker liep strikt op datum vanaf
2010-01-01 en is blijven staan op 2012-10-02, dus alles daarvoor is bezocht; die
987 dagen zijn eenmalig bijgeschreven. Voordat dat gebeurde zijn er 18 van
opnieuw afgelopen om te zien wat de te krappe grenzen hadden gekost, en dat was
nul akten. Een steekproef en geen bewijs: wie het alsnog wil nakijken haalt een
bereik uit `data/state/belgischstaatsblad-dagen.ids` en de volgende run doet die
dagen over.

Stand van de andere Vlaamse bronnen (20-08-2026)
------------------------------------------------
    Vlaamse Codex     `codex.vlaanderen.be/api/documenten` geeft 404; de
                      endpoint bestaat niet meer op dat pad.
    Vlaams Parlement  geeft 403 op elke niet-browserclient.

Die twee staan dus nog open. Deze fetcher dekt het Belgisch Staatsblad, en dat
is van de drie de grootste.

Gebruik
-------
    python -m src.data.fetch_belgie --tel                     # steekproef
    python -m src.data.fetch_belgie --vanaf 2015 --tot 2025
    python -m src.data.fetch_belgie --vanaf 2020-01-01 --doel 500
"""
from __future__ import annotations

import argparse
import html
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger,  # noqa: E402
                             Progress, write_jsonl)
from src.data.clean import normalize  # noqa: E402

BRON = "belgischstaatsblad"
DAGEN_LEDGER = f"{BRON}-dagen"
LICENTIE = "pd-be-xi172"
URL = ("https://www.ejustice.just.fgov.be/cgi_loi/change_lg.pl"
       "?language=nl&la=N&table_name=wet&cn={cn}")
UA = "boterham-corpus/1.0 (onderzoek; open Nederlands taalmodel)"

# Een pagina zonder document is de kale chrome: 256 tekens na opschonen op
# 22-08-2026. De drempel ligt daar ruim boven, zodat een iets ander sjabloon
# niet meteen duizenden lege documenten oplevert, en ruim onder de kortste
# echte akte.
MIN_TREFFER = 700
# Volgnummers zijn niet aaneengesloten. Het grootste gat dat we in het wild
# gemeten hebben is 3 (2020-04-30); dit staat er ruim boven, want een dag die te
# vroeg stopt verliest akten die we nooit meer terugzien.
MISSERS_OP_RIJ = 8
# Er bestaat een dag met zijn laatste akte op volgnummer 60 (2010-12-23). De
# grens moet daar ver boven liggen, anders kapt hij stilzwijgend af. Kost niets:
# een dag stopt bij de missers op rij, niet bij deze grens.
MAX_PER_DAG = 200
# Twee keer opnieuw proberen na een hapering, dan pas opgeven. Opgeven betekent
# hier: de dag niet als afgelopen wegschrijven, zodat een volgende run hem
# overdoet.
POGINGEN = 3
# Mislukken zoveel dagen op rij helemaal, dan ligt de bron eruit en heeft
# doorgaan geen zin: elk volgnummer kost dan POGINGEN keer wachten en geeft
# gegarandeerd niets terug. Op 22-08-2026 gaf het hele `cgi_loi`-pad 500 terwijl
# de site zelf 200 gaf, en liep deze fetcher tweeenhalf uur door met nul akten
# en geen enkele melding. Stoppen met een duidelijke regel is beter dan een
# teller die op nul blijft staan en eruitziet als traag.
DAGEN_MISLUKT_STOP = 3

_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.S | re.I)
# De navigatiekop staat op elke pagina en is geen inhoud. Hij loopt tot en met
# het dossiernummer; daarna begint de akte.
#
# Dit stond eerst als een alternatie met `Naar boven.*?$` erin, mét `re.S`. Die
# vlag laat `$` op het einde van de tékst slaan in plaats van op een regeleinde,
# dus dat patroon at alles op vanaf het eerste "Naar boven" en elke pagina kwam
# onder de lengtedrempel uit. De telling meldde vervolgens keurig nul akten op
# vijf verschillende dagen: een filter dat alles wegsnijdt ziet er precies zo
# uit als een bron die leeg is.
_KOP = re.compile(r"^.*?Dossiernummer\s*:\s*\d+", re.S)

_lokaal = threading.local()


def _sessie() -> requests.Session:
    """Een sessie per thread. `requests.Session` deelt een connectiepool die
    niet voor gelijktijdig gebruik gemaakt is."""
    s = getattr(_lokaal, "sessie", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = UA
        _lokaal.sessie = s
    return s


def _schoon(ruw_html: str) -> str:
    ruw = _SCRIPT.sub(" ", ruw_html)
    ruw = html.unescape(_TAG.sub(" ", ruw))
    zonder_kop = _KOP.sub("", ruw, count=1)
    # Alleen gebruiken als er iets overblijft: bij een pagina zonder akte staat
    # er geen dossiernummer en zou de kop-regex niets doen, maar bij een ander
    # sjabloon zou hij te veel kunnen pakken. Dan liever de hele pagina.
    return normalize(zonder_kop if len(zonder_kop) > 200 else ruw,
                     strip_html=False)


def _tekst(sessie: requests.Session, cn: str) -> str | None:
    """De akte, `""` als het volgnummer niet bestaat, `None` als het ophalen
    mislukte.

    Dat onderscheid is het hele punt. Vroeger gaf deze functie bij een
    netwerkfout gewoon `""` terug, en dan is een hapering niet te onderscheiden
    van een volgnummer dat niet bestaat.
    """
    for poging in range(POGINGEN):
        try:
            r = sessie.get(URL.format(cn=cn), timeout=60)
        except requests.RequestException:
            time.sleep(2 ** poging)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            try:
                pauze = float(r.headers.get("Retry-After"))
            except (TypeError, ValueError):
                pauze = 2 ** poging * 5
            time.sleep(min(pauze, 60))
            continue
        if r.status_code != 200:
            # Een 404 of 403 op dit pad hoort niet voor te komen, maar als hij
            # komt is het geen ontbrekende akte en ook geen hapering.
            return None
        return _schoon(r.text)
    return None


def _dagen(vanaf: date, tot: date):
    d = vanaf
    while d <= tot:
        yield d
        d += timedelta(days=1)


def _dag_afgaan(pool: ThreadPoolExecutor, d: date, blok: int,
                pauze: float) -> tuple[list[tuple[str, str]], bool]:
    """Alle akten van een dag. Geeft de treffers terug en of de dag af is.

    De volgnummers gaan in blokken tegelijk de deur uit. We stoppen pas als de
    staart van een blok uit `MISSERS_OP_RIJ` missers bestaat; een gat midden in
    een blok is geen reden om te stoppen, en de treffers erachter komen dus
    gewoon mee. Dat is strenger dan het oude gedrag, dat bij de vierde misser
    ophield en alles daarna liet liggen.
    """
    def probeer(seq: int) -> tuple[str, str | None]:
        if pauze:
            time.sleep(pauze)
        cn = f"{d:%Y%m%d}{seq:02d}"
        return cn, _tekst(_sessie(), cn)

    treffers: list[tuple[str, str]] = []
    fout = False
    staart = 0
    seq = 1
    while seq <= MAX_PER_DAG and staart < MISSERS_OP_RIJ:
        nummers = range(seq, min(seq + blok, MAX_PER_DAG + 1))
        mislukt = 0
        for cn, tekst in pool.map(probeer, nummers):
            if tekst is None:
                fout = True
                mislukt += 1
                staart = 0          # geen misser: we weten het gewoon niet
            elif len(tekst) < MIN_TREFFER:
                staart += 1
            else:
                staart = 0
                treffers.append((cn, tekst))
        # Komt een heel blok mislukt terug, dan is de bron stuk en niet de dag.
        # Doorgaan tot MAX_PER_DAG kost dan honderden verzoeken die allemaal
        # POGINGEN keer wachten, en levert per definitie niets op.
        if mislukt == len(nummers):
            break
        seq += blok
    return treffers, not fout


def tel(pauze: float, workers: int) -> None:
    """Steekproef: hoeveel akten staan er op een handvol dagen?

    Geen volledige telling, want die kost evenveel verzoeken als ophalen. Een
    gemiddelde per dag maal het aantal dagen is genoeg om te beslissen of het de
    moeite is.
    """
    proefdagen = [date(2015, 3, 12), date(2018, 6, 21), date(2020, 9, 17),
                  date(2023, 2, 9), date(2024, 11, 14)]
    totaal = tekens = 0
    print(f"  {'dag':<14}{'akten':>7}{'tekens':>10}")
    with ThreadPoolExecutor(workers) as pool:
        for d in proefdagen:
            treffers, _ = _dag_afgaan(pool, d, max(workers * 2, 16), pauze)
            t = sum(len(x) for _, x in treffers)
            print(f"  {d.isoformat():<14}{len(treffers):>7}{t:>10,}")
            totaal += len(treffers)
            tekens += t
    dagen = len(proefdagen)
    print(f"\n  gemiddeld {totaal / dagen:.1f} akten en {tekens / dagen:,.0f} "
          f"tekens per dag")
    print(f"  ruwweg {totaal / dagen * 365 * 10:,.0f} akten en "
          f"{tekens / dagen * 365 * 10 / 1e9:.2f}G tekens over tien jaar")


def haal_op(vanaf: date, tot: date, doel: int, pauze: float,
            workers: int) -> None:
    ledger = Ledger(BRON)
    dagen = Ledger(DAGEN_LEDGER)
    uit_pad = CORPUS_DIR / f"{BRON}.jsonl.gz"
    prog = Progress(BRON, total=doel or None)
    buffer: list[Document] = []
    wacht_ids: list[str] = []
    wacht_dagen: list[str] = []
    gehouden = overgeslagen = dagen_over = mislukt_op_rij = 0
    blok = max(workers * 2, 16)

    def wegschrijven() -> None:
        """Eerst de tekst op schijf, dan pas de ledgers.

        Andersom zou een afgebroken run die akten als binnen tellen zonder dat
        ze ergens bewaard zijn, en ze komen dan nooit terug. Dezelfde volgorde
        geldt voor de dagledger: een dag die als afgelopen genoteerd staat wordt
        nooit meer bezocht.
        """
        if buffer:
            write_jsonl(uit_pad, buffer, append=uit_pad.exists())
            buffer.clear()
        for id_ in wacht_ids:
            ledger.add(id_)
        wacht_ids.clear()
        for dag in wacht_dagen:
            dagen.add(dag)
        wacht_dagen.clear()
        ledger.flush()
        dagen.flush()

    try:
        with ThreadPoolExecutor(workers) as pool:
            for d in _dagen(vanaf, tot):
                if doel and gehouden >= doel:
                    break
                sleutel = d.isoformat()
                if sleutel in dagen:
                    dagen_over += 1
                    continue
                treffers, af = _dag_afgaan(pool, d, blok, pauze)
                if af or treffers:
                    mislukt_op_rij = 0
                else:
                    mislukt_op_rij += 1
                    if mislukt_op_rij >= DAGEN_MISLUKT_STOP:
                        print()
                        print(f"  {mislukt_op_rij} dagen op rij zonder "
                              f"een enkel gelukt verzoek, laatste "
                              f"{sleutel}. De bron geeft niets terug; "
                              f"gestopt. Wat binnen is blijft staan, een "
                              f"volgende run pakt hier op.", flush=True)
                        break
                # Ook zonder nieuwe documenten de regel bijwerken. Zonder dit
                # staat de teller stil zolang een run over al afgelopen grond
                # loopt, en dat is precies hoe een fetcher eruitziet die hangt.
                prog.update(0)
                for cn, tekst in treffers:
                    if cn in ledger:
                        overgeslagen += 1
                        continue
                    wacht_ids.append(cn)
                    buffer.append(Document(
                        id=f"{BRON}:{cn}", source=BRON, license=LICENTIE,
                        url=URL.format(cn=cn), text=tekst, date=sleutel,
                        meta={"dossiernummer": cn}))
                    gehouden += 1
                    prog.update(1, len(tekst))
                if af:
                    wacht_dagen.append(sleutel)
                # Ook op het aantal dagen wegschrijven en niet alleen op de
                # buffer. Loopt de run over grond die al in de documentledger
                # staat, dan komt er niets in de buffer en zou geen enkele dag
                # ooit worden vastgelegd: de fetcher werkt dan wel, maar een
                # herstart begint weer van voren af aan.
                if len(buffer) >= 50 or len(wacht_dagen) >= 10:
                    wegschrijven()
    finally:
        wegschrijven()
        ledger.close()
        dagen.close()
        prog.done()
    print(f"  {gehouden:,} akten nieuw, {overgeslagen:,} al binnen, "
          f"{dagen_over:,} dagen overgeslagen -> {uit_pad}")


def _datum(s: str, standaard_maand_dag: str) -> date:
    return date.fromisoformat(s if "-" in s else f"{s}-{standaard_maand_dag}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--vanaf", default="2015", help="jaar of JJJJ-MM-DD")
    p.add_argument("--tot", default="2025", help="jaar of JJJJ-MM-DD")
    p.add_argument("--doel", type=int, default=0, help="max akten, 0 = alles")
    p.add_argument("--pauze", type=float, default=0.2,
                   help="seconden per verzoek per worker; Justel heeft geen API")
    p.add_argument("--workers", type=int, default=12,
                   help="verzoeken naast elkaar; boven de 12 vlakt de winst af, "
                        "zie de meting in de docstring")
    p.add_argument("--tel", action="store_true", help="steekproef van vijf dagen")
    a = p.parse_args()

    print("[belgischstaatsblad] Justel, FOD Justitie (WER art. XI.172 §2)")
    if a.tel:
        tel(a.pauze, a.workers)
    else:
        # Een einddatum in de toekomst kost alleen maar lege verzoeken.
        tot = min(_datum(a.tot, "12-31"), date.today())
        haal_op(_datum(a.vanaf, "01-01"), tot, a.doel, a.pauze, a.workers)
