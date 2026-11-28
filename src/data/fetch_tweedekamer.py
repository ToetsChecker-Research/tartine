"""Haalt plenaire vergaderverslagen op bij het Open Data Portaal van de Tweede Kamer.

Waarom deze bron er nog bij komt terwijl we Handelingen al via KOOP halen:

  KOOP levert ongeveer 0,8 documenten per seconde, ongeacht hoeveel processen je
  ernaast zet. Dit portaal levert er gemeten 17,5 per seconde, zonder sleutel en
  zonder throttling. Het verschil tussen twintig uur en vijf minuten.

  Belangrijker is wat erin zit. Register is het schaarse goed in dit corpus (zie
  src/data/mix.py): ontspannen, gesproken Nederlands is niet rechtmatig te
  verkrijgen, en zonder dat klinkt een model als een ambtenaar. Een VLOS-verslag
  is een volledige vergaderdag woordelijk uitgeschreven, mét interrupties en mét
  wie wat zegt. Dat is de dialoogvorm die nergens anders vandaan komt.

  Gemeten opbrengst: 1.458 Eindpublicaties van ongeveer 157.000 tokens per stuk.

Drie keuzes die verklaring behoeven:

  1. Alleen Eindpublicaties. Tussenpublicatie (16.809) en Voorpublicatie (4.996)
     zijn eerdere versies van dezelfde vergadering. Ze allemaal ophalen betekent
     drie bijna identieke kopieen van elk debat door je corpus, en dat is precies
     het soort herhaling waar een model op gaat memoriseren.

  2. Splitsen per agendapunt. Een hele vergaderdag is tot 862 KB tekst en zou in
     zijn geheel sneuvelen op de `max_chars` van 500.000 in clean.py. Per
     activiteit kom je bovendien uit op dezelfde korrel als KOOP-Handelingen.

  3. Sprekerlabels bewaren. De platte tekstextractie van fetch_koop levert bij
     dit formaat tijdstempels tussen de zinnen op ("2021-04-21T10:17:02 false
     Opening"), want VLOS zet metadata in gewone tekstknopen. Deze parser loopt
     alleen over `alineaitem` en houdt onderweg bij wie aan het woord is.

Auteursrecht: art. 15b Auteurswet, dezelfde grondslag als Handelingen via KOOP.
Een vergaderverslag is geen wet en geen rechterlijke uitspraak, dus art. 11 gaat
er niet over. Zie BRON_LICENTIE in common.py.
"""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (BRON_LICENTIE, CORPUS_DIR, Document,  # noqa: E402
                             Ledger, Progress, Throttle, haal_met_geduld,
                             write_jsonl)
from src.data.clean import normalize  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

BASE = "https://gegevensmagazijn.tweedekamer.nl/OData/v4/2.0"
BRON = "kamerdebatten"

# De API geeft maximaal 250 resultaten per pagina; 500 levert een HTTP 400.
PAGINA = 250

# Eindpublicatie is de afgeronde versie. De andere twee soorten zijn eerdere
# versies van dezelfde vergadering en dus duplicaten.
STANDAARD_SOORTEN = ("Eindpublicatie",)

# Elementen waarvan de tekst geen verslag is maar metadata. VLOS zet tijdstempels
# en namen in gewone tekstknopen, dus zonder deze lijst lopen ze door de zinnen.
NIET_TEKST = {
    "markeertijdbegin", "markeertijdeind", "objectid", "soort", "fractie",
    "aanhef", "verslagnaam", "weergavenaam", "voornaam", "achternaam",
    "functie", "tussenvoegsel",
}

_DATUM = re.compile(r"\b(\d{4}-\d{2}-\d{2})T")


def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1]


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-corpus/1.0 (open Nederlands taalmodel; publiek domein-data)",
        "Accept-Encoding": "gzip, deflate",
    })
    a = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    s.mount("https://", a)
    return s


# --------------------------------------------------------------------------
# De lijst met verslagen
# --------------------------------------------------------------------------

def lijst_verslagen(sess: requests.Session, soorten=STANDAARD_SOORTEN) -> list[dict]:
    """Alle verslagen van de gevraagde soorten, met paginering."""
    voorwaarden = " or ".join(f"Soort eq '{s}'" for s in soorten)
    filter_ = f"ContentType ne null and ({voorwaarden})"
    uit: list[dict] = []
    skip = 0
    while True:
        r = sess.get(f"{BASE}/Verslag", timeout=90, params={
            "$top": PAGINA, "$skip": skip, "$filter": filter_,
            "$select": "Id,Soort,GewijzigdOp,ContentLength"})
        r.raise_for_status()
        deel = r.json().get("value", [])
        if not deel:
            break
        uit += deel
        skip += len(deel)
        if len(deel) < PAGINA:
            break
    return uit


# --------------------------------------------------------------------------
# VLOS ontleden
# --------------------------------------------------------------------------

def _spreker_label(el) -> str:
    """"De heer Van Aalst (PVV)" uit het spreker-blok van een spreekbeurt."""
    for kind in el:
        if _tag(kind) != "sprekers":
            continue
        for spreker in kind:
            velden = {_tag(k): (k.text or "").strip() for k in spreker}
            naam = velden.get("verslagnaam") or velden.get("achternaam")
            if not naam:
                continue
            aanhef = velden.get("aanhef", "")
            fractie = velden.get("fractie", "")
            label = f"{aanhef} {naam}".strip()
            return f"{label} ({fractie})" if fractie else label
    return ""


def _blokken(el, spreker: str, uit: list[tuple[str, str]]) -> None:
    """Loopt de boom af en houdt bij wie er aan het woord is.

    Dat een interrumpant binnen een woordvoerder genest zit lost zichzelf op:
    de recursie werkt `spreker` op de weg naar beneden bij, dus een alineaitem
    krijgt altijd de dichtstbijzijnde spreker erboven.
    """
    t = _tag(el)
    if t in ("woordvoerder", "interrumpant"):
        spreker = _spreker_label(el) or spreker
    if t == "alineaitem":
        # itertext(): binnen een alinea zit opmaak zoals <nadruk>.
        tekst = " ".join(x.strip() for x in el.itertext() if x and x.strip())
        if tekst:
            uit.append((spreker, tekst))
        return
    if t in NIET_TEKST:
        return
    for kind in el:
        _blokken(kind, spreker, uit)


def _sprekers_in(el) -> list[str]:
    """Namen van iedereen die in dit agendapunt aan het woord is geweest.

    Uit de gestructureerde <spreker>-blokken, niet uit de lopende tekst. Van
    deze namen staat vast dat het ambtsdragers in functie zijn; van een naam die
    ergens in een zin voorkomt weet je dat niet. Alleen deze lijst overleeft de
    PII-stap, zie pii.behoud_uit().
    """
    namen: set[str] = set()
    for s in el.iter():
        if _tag(s) != "spreker":
            continue
        velden = {_tag(k): (k.text or "").strip() for k in s}
        for sleutel in ("verslagnaam", "achternaam", "weergavenaam"):
            if velden.get(sleutel):
                namen.add(velden[sleutel])
    return sorted(namen)


def _titel_van(activiteit) -> str:
    for el in activiteit.iter():
        if _tag(el) in ("titel", "onderwerp") and el.text and el.text.strip():
            return el.text.strip()
    return ""


def _samenvoegen(blokken: list[tuple[str, str]]) -> str:
    """Opeenvolgende alinea's van dezelfde spreker onder een label."""
    regels: list[str] = []
    vorige = None
    for spreker, tekst in blokken:
        if spreker != vorige:
            regels.append(f"\n{spreker}:" if spreker else "")
            vorige = spreker
        regels.append(tekst)
    return "\n\n".join(r for r in regels if r).strip()


def verslag_naar_documenten(xml: bytes, verslag_id: str,
                            min_tekens: int = 400) -> list[Document]:
    """Een VLOS-verslag opsplitsen in een document per agendapunt."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []

    datum = ""
    m = _DATUM.search(xml[:4000].decode("utf-8", errors="replace"))
    if m:
        datum = m.group(1)

    activiteiten = [el for el in root.iter() if _tag(el) == "activiteit"]
    if not activiteiten:
        activiteiten = [root]

    uit: list[Document] = []
    for i, act in enumerate(activiteiten):
        blokken: list[tuple[str, str]] = []
        _blokken(act, "", blokken)
        tekst = _samenvoegen(blokken)
        titel = _titel_van(act)
        if titel and titel.lower() not in tekst[:200].lower():
            tekst = f"{titel}\n\n{tekst}"
        tekst = normalize(tekst, strip_html=False)
        if len(tekst) < min_tekens:
            continue
        uit.append(Document(
            id=f"{verslag_id}#{i}", text=tekst, source=BRON,
            license=BRON_LICENTIE.get(BRON, "pd-art15b-aw"),
            url=f"{BASE}/Verslag/{verslag_id}/resource", date=datum,
            meta={"sprekers": _sprekers_in(act)}))
    return uit


# --------------------------------------------------------------------------
# Ophalen
# --------------------------------------------------------------------------

def haal_op(doel: int = 0, workers: int = 6, start_rps: float = 8.0,
            soorten=STANDAARD_SOORTEN, min_tekens: int = 400) -> Path:
    sess = _sessie()
    print(f"\n[{BRON}] Plenaire vergaderverslagen van de Tweede Kamer (VLOS)")
    print(f"  soorten     : {', '.join(soorten)}")

    verslagen = lijst_verslagen(sess, soorten)
    print(f"  beschikbaar : {len(verslagen):,} verslagen")

    # Zonder voorvoegsel, zodat status.py de bron herkent aan de bestandsnaam.
    ledger = Ledger(BRON)
    uit_pad = CORPUS_DIR / f"{BRON}.jsonl.gz"
    print(f"  al binnen   : {len(ledger):,}")

    todo = [v for v in verslagen if v["Id"] not in ledger]
    if doel:
        todo = todo[:doel]
    print(f"  te doen     : {len(todo):,}")
    if not todo:
        print("  niets te doen")
        return uit_pad

    throttle = Throttle(start_rps=start_rps, max_rps=25.0, bron=BRON)
    if throttle.rps != start_rps:
        print(f"  tempo       : {throttle.rps:.1f}/s onthouden van de vorige run")
    prog = Progress(BRON, total=len(verslagen))
    prog.n = len(ledger)

    def download(v: dict):
        r = haal_met_geduld(sess, f"{BASE}/Verslag/{v['Id']}/resource",
                            throttle, timeout=180)
        if r is None:
            return v["Id"], []
        return v["Id"], verslag_naar_documenten(r.content, v["Id"], min_tekens)

    buffer: list[Document] = []
    stukken = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for verslag_id, docs in pool.map(download, todo):
            # Het ledger houdt verslagen bij, niet de losse agendapunten: een
            # verslag dat niets opleverde moet ook niet opnieuw worden gehaald.
            ledger.add(verslag_id)
            buffer += docs
            stukken += len(docs)
            prog.update(1, sum(len(d.text.encode("utf-8")) for d in docs))
            if len(buffer) >= 200:
                write_jsonl(uit_pad, buffer, append=True)
                buffer.clear()
                ledger.flush()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    ledger.close()
    prog.done()
    print(throttle.report())
    print(f"  agendapunten: {stukken:,} uit {len(todo):,} verslagen")
    print(f"  opgeslagen  : {uit_pad}")
    return uit_pad


if __name__ == "__main__":
    import argparse

    blijf_wakker("boterham-download")
    p = argparse.ArgumentParser(
        description="Vergaderverslagen van de Tweede Kamer ophalen (art. 15b Aw)")
    p.add_argument("--doel", type=int, default=0, help="maximaal aantal verslagen, 0 is alles")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rps", type=float, default=8.0)
    p.add_argument("--soorten", nargs="*", default=list(STANDAARD_SOORTEN),
                   help="Eindpublicatie (aanbevolen), Voorpublicatie, Tussenpublicatie")
    p.add_argument("--tel", action="store_true", help="alleen tellen")
    a = p.parse_args()

    if a.tel:
        s = _sessie()
        for soort in ("Eindpublicatie", "Voorpublicatie", "Tussenpublicatie"):
            n = len(lijst_verslagen(s, (soort,)))
            print(f"  {soort:<18}{n:>8,}")
    else:
        haal_op(doel=a.doel, workers=a.workers, start_rps=a.rps,
                soorten=tuple(a.soorten))
