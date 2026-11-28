"""Haalt uitspraken op bij Rechtspraak.nl.

Rechterlijke uitspraken vallen onder artikel 11 Auteurswet: publiek domein.

Wat er anders is dan in de eerste versie van deze repo:

  1. De XML wordt echt geparseerd. De oude versie deed `re.sub('<[^>]+>','')`
     over het hele antwoord, waardoor het RDF-metadatablok (ECLI-codes, URI's,
     instantienamen, datumvelden) als "tekst" in het corpus belandde. Dat is
     geen Nederlands proza en het model leert er alleen ruis van. Nu pakken we
     uitsluitend <uitspraak>, <conclusie> en <inhoudsindicatie>.
  2. Parallel en hervatbaar. De oude versie deed 2000 sequentiele requests met
     een sleep ertussen en begon bij een crash weer bij nul.
  3. De zoek-API is gepagineerd op datum. Zonder datumvensters geeft `from=`
     boven ongeveer 1000 niets meer terug, waardoor je nooit verder komt dan een
     paar duizend zaken, hoeveel je ook opvraagt.
"""

from __future__ import annotations

import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger, Progress,  # noqa: E402
                             Throttle, haal_met_geduld, schrijf_en_boek,
                             start_waakhond, write_jsonl)
from src.data.clean import normalize  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

ZOEK = "https://data.rechtspraak.nl/uitspraken/zoeken"
INHOUD = "https://data.rechtspraak.nl/uitspraken/content"
LICENTIE = "pd-art11-aw"

# Alleen deze knopen bevatten de daadwerkelijke uitspraak.
INHOUD_TAGS = {"uitspraak", "conclusie", "inhoudsindicatie"}
# Binnen de uitspraak zit een infoblok met instantie, datum en zaaknummer als
# losse velden. Dat is metadata, geen proza.
SKIP_TAGS = {"uitspraak.info", "conclusie.info", "rdf", "description", "footnote"}
BLOK_TAGS = {"para", "title", "section", "nr", "bridgehead", "listitem", "emphasis"}


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "boterham-corpus/1.0 (open Nederlands taalmodel)"})
    s.mount("https://", requests.adapters.HTTPAdapter(
        pool_connections=32, pool_maxsize=32, max_retries=2))
    return s


def _tekst(el: ET.Element, uit: list[str]) -> None:
    tag = el.tag.rsplit("}", 1)[-1].lower()
    if tag in SKIP_TAGS:
        return
    if el.text and el.text.strip():
        uit.append(el.text.strip())
    for kind in el:
        _tekst(kind, uit)
        if kind.tail and kind.tail.strip():
            uit.append(kind.tail.strip())
    if tag in BLOK_TAGS:
        uit.append("\n\n")


def parse_uitspraak(data: bytes) -> tuple[str, str]:
    """Geeft (volledige tekst, inhoudsindicatie) terug.

    De inhoudsindicatie is een door de rechtbank zelf geschreven samenvatting
    van de uitspraak. Dat is gratis, door mensen gemaakte, publiek-domein
    trainingsdata voor samenvatten: precies de taak van WikiLingua-nl. Er
    liggen er honderdduizenden.

    Daarom halen we hem apart op in plaats van hem alleen aan de body te
    plakken. In de body blijft hij ook staan: hij hoort bij het document, en
    het model mag best leren dat een uitspraak met een samenvatting opent.
    """
    import re
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return "", ""

    delen: list[str] = []
    samenvatting: list[str] = []
    for el in root:
        tag = el.tag.rsplit("}", 1)[-1].lower()
        if tag not in INHOUD_TAGS:
            continue
        if tag == "inhoudsindicatie":
            _tekst(el, samenvatting)
        _tekst(el, delen)

    def _samen(stukken: list[str]) -> str:
        t = " ".join(d for d in stukken if d)
        return normalize(re.sub(r"\s*\n\n\s*", "\n\n", t), strip_html=False)

    return _samen(delen), _samen(samenvatting)


def _eclis_in_venster(sess: requests.Session, van: date, tot: date,
                      maximum: int = 1000) -> list[str]:
    """ECLI's binnen een datumvenster, met het venster gehalveerd zodra het vol zit.

    De API geeft er nooit meer dan `maximum` per query terug en meldt niet dat
    er meer waren. Een venster dat precies vol terugkomt is dus afgekapt, en
    zonder deze splitsing verdween de rest geruisloos: de run van 22-08-2026
    liep het hele bereik 1995-2026 af en kwam op 881.356 van de ~2,5M ECLI's
    uit. Vijf dagen zijn in drukke jaren simpelweg meer dan duizend uitspraken.
    """
    uit = _zoek_venster(sess, van, tot, maximum)
    if len(uit) < maximum:
        return uit
    if (tot - van).days <= 1:
        # Een enkele dag valt niet verder te knippen. Zeggen dat we hier
        # afkappen is beter dan het stilzwijgend doen.
        print(f"  venster {van} vol op {maximum}, niet verder te splitsen",
              flush=True)
        return uit
    midden = van + (tot - van) / 2
    beide = (_eclis_in_venster(sess, van, midden, maximum)
             + _eclis_in_venster(sess, midden, tot, maximum))
    return list(dict.fromkeys(beide))   # de grensdag zit in allebei de helften


def _zoek_venster(sess: requests.Session, van: date, tot: date,
                  maximum: int) -> list[str]:
    url = (f"{ZOEK}?max={maximum}&return=DOC"
           f"&date={van.isoformat()}&date={tot.isoformat()}")
    try:
        r = sess.get(url, timeout=120)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.content)
    except Exception:
        return []
    uit = []
    for entry in root.iter():
        if entry.tag.endswith("}id") and entry.text and "ECLI:" in entry.text:
            uit.append(entry.text.strip().split("id=")[-1])
    return uit


def haal_op(doel: int = 100_000, workers: int = 12, start_rps: float = 12.0,
            vanaf: str = "1999-01-01", tot: str | None = None,
            venster_dagen: int = 7, min_tekens: int = 400) -> Path:
    sess = _sessie()
    throttle = Throttle(start_rps=start_rps, bron="rechtspraak")
    if throttle.rps != start_rps:
        print(f"  tempo       : {throttle.rps:.1f}/s onthouden van de vorige run")
    ledger = Ledger("rechtspraak")
    uit_pad = CORPUS_DIR / "rechtspraak.jsonl.gz"

    start = date.fromisoformat(vanaf)
    eind = date.fromisoformat(tot) if tot else date.today()

    print(f"\n[rechtspraak] Uitspraken en conclusies (publiek domein, art. 11 Aw)")
    print(f"  periode     : {start} t/m {eind}")
    print(f"  doel        : {doel:,}")
    print(f"  al binnen   : {len(ledger):,}")

    prog = Progress("rechtspraak", total=doel)
    # `doel` is het totaal dat binnen moet zijn, niet wat deze run erbij haalt.
    # Zonder `binnen` telde de lus alleen `verzameld` en liep een hervatte run
    # dus door tot doel bovenop alles wat er al stond.
    binnen = len(ledger)
    prog.n = binnen
    verzameld = 0
    buffer: list[Document] = []
    # De ledger wordt pas na het wegschrijven bijgewerkt, dus die kan een
    # document dat nog in de buffer zit niet herkennen. Twee opeenvolgende
    # vensters delen hun grensdag, en zonder deze set zou die dubbel binnenkomen.
    bezig: set[str] = set()

    def download(ecli: str):
        try:
            # Via de throttle: een 429 wordt opnieuw geprobeerd in plaats van
            # stilzwijgend weggegooid. Zie Throttle in common.py.
            r = haal_met_geduld(sess, f"{INHOUD}?id={ecli}", throttle)
            if r is None:
                return None
            tekst, samenvatting = parse_uitspraak(r.content)
            if len(tekst) < min_tekens:
                return None
            meta = {}
            # Alleen bewaren als het echt een samenvatting is: lang genoeg om
            # informatief te zijn en duidelijk korter dan het stuk zelf.
            if 80 <= len(samenvatting) <= len(tekst) * 0.5:
                meta["inhoudsindicatie"] = samenvatting
            return Document(id=ecli, text=tekst, source="rechtspraak",
                            license=LICENTIE, url=f"{INHOUD}?id={ecli}", meta=meta)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cursor = start
        while cursor < eind and binnen + verzameld < doel:
            venster_eind = min(cursor + timedelta(days=venster_dagen), eind)
            eclis = [e for e in _eclis_in_venster(sess, cursor, venster_eind)
                     if e not in ledger and e not in bezig]
            cursor = venster_eind

            if not eclis:
                continue
            bezig.update(eclis)

            for fut in as_completed([pool.submit(download, e) for e in eclis]):
                doc = fut.result()
                if doc is None:
                    continue
                buffer.append(doc)
                verzameld += 1
                prog.update(1, len(doc.text.encode("utf-8")))
                if binnen + verzameld >= doel:
                    break

            # Kleiner dan de 500 van eerst: bij een crash is de buffer weg, en
            # 500 documenten was op 21-08 acht minuten oogst.
            if len(buffer) >= 200:
                schrijf_en_boek(uit_pad, buffer, ledger)

    schrijf_en_boek(uit_pad, buffer, ledger)
    ledger.close()
    prog.done()
    print(throttle.report())
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse

    # Een download van uren is weg als de laptop ondertussen gaat slapen.
    blijf_wakker("boterham-download")
    # Draait uren tot dagen als eigen proces; zonder waakhond is een
    # vastgelopen lus pas de volgende ochtend te zien. Zie common.py.
    start_waakhond(minuten=25)
    p = argparse.ArgumentParser(description="Rechtspraak ophalen (publiek domein)")
    p.add_argument("--doel", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rps", type=float, default=12.0)
    # 1999 en niet eerder, en dat is geen willekeurige ronde datum: vanaf dat
    # jaar leveren de gerechten hun uitspraken digitaal aan bij Rechtspraak.nl.
    # Wat daarvóór ligt is ingescand en door OCR gehaald, met de fouten die
    # daarbij horen (l/1, rn/m, koppeltekens midden in een woord). Die fouten
    # zijn in juridisch proza extra vervelend omdat ze in bedragen, artikel-
    # nummers en ECLI-codes terechtkomen, en dat is precies de tekst waarvan
    # het model moet leren dat cijfers ertoe doen.
    #
    # De verleiding is om verder terug te gaan voor meer volume. Doe dat niet
    # zonder eerst de OCR-kwaliteit te meten: een corpus dat 5% ruis bevat
    # leert het model die ruis produceren, en dat is niet terug te draaien met
    # meer schone data erbovenop.
    p.add_argument("--vanaf", default="1999-01-01",
                   help="niet eerder dan 1999: daarvóór is het OCR van scans")
    p.add_argument("--tot", default=None)
    p.add_argument("--venster", type=int, default=7, help="dagen per zoekvenster")
    a = p.parse_args()
    haal_op(doel=a.doel, workers=a.workers, start_rps=a.rps, vanaf=a.vanaf,
            tot=a.tot, venster_dagen=a.venster)
