"""Haalt open lesmateriaal op via Edurep en Wikiwijs.

Waarom deze bron
----------------
Ons corpus is overheidsproza: uitspraken, debatten, kamerstukken. Daar staat
nergens in hoe je iets uitlegt aan iemand die het nog niet weet. Lesmateriaal
doet precies dat, in het Nederlands, met opgaven erbij, en een flink deel ervan
staat onder een vrije licentie.

Twee diensten, en ze doen elk iets anders:

  Edurep (Kennisnet) is de catalogus. Een SRU-dienst, hetzelfde protocol als
  het KOOP-register waar `fetch_koop.py` al mee praat, zonder sleutel.
  Doorzoekbaar op licentie, taal en niveau. Gemeten 17-08-2026: 79.711 records
  met een vrije licentie, waarvan 75.731 Nederlandstalig.

  Wikiwijs is waar de tekst staat. Elk arrangement heeft een export-json op
  export.wikiwijs.nl met de secties, de inhoud en de licentie erin.

De catalogus geeft dus het adres en Wikiwijs de tekst.

De duizendgrens
---------------
Edurep geeft per zoekopdracht maximaal 1.000 records terug, ongeacht wat
`numberOfRecords` belooft. Gemeten: startRecord 991 geeft nog tien records,
startRecord 1000 geeft er nog één. Bij 75.731 treffers is een enkele query dus
1,3% van de bron.

Daarom wordt de zoekruimte opgedeeld: per licentiewaarde en per vakterm. De
deelverzamelingen overlappen en dat is prima, want er wordt op arrangement-id
ontdubbeld. Wat telt is dat geen enkele deelquery tegen de duizend aan loopt;
als dat wél gebeurt wordt het gemeld, want dan mist er materiaal en moet de
opdeling fijner.

De licentie klopt niet altijd met zichzelf
------------------------------------------
Bij elke Stercollectie die ik heb bekeken zegt `license.identifier` cc-by-sa-40
en `license.name` "CC Naamsvermelding-GelijkDelen 4.0", terwijl `license.link`
naar by-nc-sa wijst. Twee velden zeggen dus geen NC en één veld wel, en Edurep
indexeert het onafhankelijk als cc-by-sa-40.

Dat is vrijwel zeker een sjabloonfout aan de kant van Wikiwijs, maar "vrijwel
zeker" is geen licentie. Daarom: de identifier is leidend, de link gaat mee in
de meta, en het document krijgt `licentie_conflict: true`. Zo staat het in de
data en kan de gepubliceerde dataset die groep apart zetten of weglaten zonder
dat er opnieuw opgehaald hoeft te worden. Met `--alleen-eenduidig` gaan ze er
meteen uit.
"""

from __future__ import annotations

import html
import json
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger,  # noqa: E402
                             Progress, Throttle, haal_met_geduld,
                             tempo_bewaren, write_jsonl)
from src.wakker import blijf_wakker  # noqa: E402

SRU = "https://wszoeken.edurep.kennisnet.nl/edurep/sruns"
EXPORT = "https://export.wikiwijs.nl/asset/arrangement/{id}.json"

# Wat we vrij noemen. NC en ND staan er bewust niet bij: een dataset die wij
# als open publiceren mag geen materiaal bevatten dat commercieel hergebruik of
# bewerking verbiedt, want dan klopt de licentie van het geheel niet meer.
VRIJE_LICENTIES = ["cc-by-40", "cc-by-sa-40", "cc-by-30", "cc-by-sa-30",
                   "cc-by-25", "cc-by-sa-25", "cc0-10", "publicdomain"]

# De opdeling van de zoekruimte. Vakken en veelvoorkomende schoolwoorden; de
# overlap is gewenst, want een arrangement dat onder drie termen valt wordt
# drie keer gevonden en één keer bewaard.
TERMEN = [
    "wiskunde", "rekenen", "algebra", "meetkunde", "statistiek", "natuurkunde",
    "scheikunde", "biologie", "techniek", "informatica", "programmeren",
    "aardrijkskunde", "geschiedenis", "economie", "bedrijfseconomie",
    "maatschappijleer", "burgerschap", "filosofie", "levensbeschouwing",
    "nederlands", "taal", "spelling", "grammatica", "woordenschat", "lezen",
    "schrijven", "begrijpend lezen", "literatuur", "engels", "duits", "frans",
    "kunst", "muziek", "tekenen", "drama", "beeldende vorming",
    "lichamelijke opvoeding", "sport", "gezondheid", "verzorging", "koken",
    "zorg en welzijn", "economie en ondernemen", "horeca", "bouwen",
    "elektrotechniek", "mobiliteit", "groen", "media", "vormgeving",
    "onderzoek", "presenteren", "samenwerken", "planning", "loopbaan",
    "duurzaamheid", "klimaat", "energie", "water", "voeding", "dieren",
    "planten", "heelal", "geologie", "verkeer", "geld", "recht", "politiek",
    "europa", "nederland", "wereld", "cultuur", "religie", "oorlog",
    "industrie", "landbouw", "stad", "migratie", "bevolking",
]

SCHOON_HTML = re.compile(r"<[^>]+>")
BLOKEIND = re.compile(r"</(p|div|h[1-6]|tr|table|section)>", re.IGNORECASE)

# Zie fetch_rijksoverheid voor de uitleg: een inline-tag mag geen spatie
# achterlaten, anders komt er een spatie voor elk leesteken. Gemeten
# 17-08-2026: 67,0% van de wikiwijs-arrangementen had dit.
INLINE = re.compile(
    r"</?(?:a|span|strong|b|em|i|u|abbr|sup|sub|small|mark|code|q|cite|time|"
    r"label|bdi|wbr|font)\b[^>]*>", re.IGNORECASE)

# De navigatie van het Freudenthal Instituut en van Wikiwijs zelf, die in de
# `content`-velden van een arrangement meekomt. Het is de omlijsting van de
# site en niet het lesmateriaal:
#
#   Over dit initiatief | Uitgebreid zoeken | Showcase | Archief | Subsets
#   Copyright Freudenthal Instituut, Universiteit Utrecht
#
# Die laatste regel is bovendien misleidend in een dataset die op licentie
# gefilterd is: de copyrightvermelding van de uitgever hoort in de meta en niet
# in de tekst, want daar leest een model hem als inhoud.
NAVREGEL = re.compile(
    r"^\s*(?:(?:[\w .'-]{1,30}\s*\|\s*){2,}[\w .'-]{1,30}"
    r"|Copyright\b.*|©.*"
    r"|Over dit initiatief|Uitgebreid zoeken|Showcase|Archief|Subsets"
    r"|Bron:\s*\S+|Deze les is gemaakt met.*|Gemaakt met Wikiwijs.*"
    r"|Klik hier.*|Ga naar .*|Terug naar .*"
    r"|Universiteit Utrecht|Freudenthal Instituut)\s*$", re.IGNORECASE)


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-corpus/0.1 (open Nederlandse dataset)",
        "Accept": "application/xml, application/json, */*",
    })
    return s


# --------------------------------------------------------------------------
# Catalogus
# --------------------------------------------------------------------------

def zoek(sess, throttle: Throttle, query: str, per_pagina: int = 100,
         grens: int = 1000) -> tuple[set[int], bool]:
    """Arrangement-id's voor deze query, plus of hij tegen de grens liep."""
    ids: set[int] = set()
    start = 1
    tegen_grens = False
    while start <= grens:
        u = (f"{SRU}?operation=searchRetrieve&version=1.2"
             f"&maximumRecords={min(per_pagina, grens - start + 1)}"
             f"&startRecord={start}&recordSchema=lom"
             f"&query={urllib.parse.quote(query)}")
        r = haal_met_geduld(sess, u, throttle)
        if r is None:
            break
        tekst = html.unescape(r.text)
        gevonden = re.findall(r"maken\.wikiwijs\.nl/(\d+)", tekst)
        ids |= {int(g) for g in gevonden}
        n = len(re.findall(r"<srw:record>", tekst))
        if n == 0:
            break
        start += n
        if start > grens:
            # Meer dan de grens betekent: deze deelquery is te grof en er blijft
            # materiaal onbereikbaar liggen. Dat hoort gemeld te worden.
            tegen_grens = True
    return ids, tegen_grens


# --------------------------------------------------------------------------
# Tekst
# --------------------------------------------------------------------------

def naar_tekst(fragment: str) -> str:
    """HTML uit een Wikiwijs-blok naar leesbare platte tekst.

    Zelfde drie reparaties als in fetch_rijksoverheid, om dezelfde reden:
    inline-tags laten geen spatie achter, `</li>` telt niet als blokeinde (dat
    gaf een lege regel tussen elk paar opsommingsitems), en de navigatie van de
    uitgever gaat er per regel uit.
    """
    t = re.sub(r"(?s)<(script|style|nav|video|audio|object).*?</\1>", " ", fragment)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = INLINE.sub("", t)
    t = re.sub(r"<li\b[^>]*>", "\n- ", t, flags=re.IGNORECASE)
    t = re.sub(r"</li>", "", t, flags=re.IGNORECASE)
    t = BLOKEIND.sub("\n", t)
    t = SCHOON_HTML.sub(" ", t)
    t = html.unescape(t)
    t = re.sub(r"[ \t]+", " ", t)
    regels = [r.strip() for r in t.split("\n")]
    regels = [r for r in regels if not NAVREGEL.match(r)]
    t = "\n".join(regels)
    t = re.sub(r"\n\s*\n\s*\n+", "\n\n", t)
    return t.strip()


def inhoud_van(knoop, uit: list[str]) -> None:
    """Alle `content`-velden, in de volgorde waarin ze in het arrangement staan."""
    if isinstance(knoop, dict):
        for k, v in knoop.items():
            if k == "content" and isinstance(v, str):
                uit.append(v)
            else:
                inhoud_van(v, uit)
    elif isinstance(knoop, list):
        for v in knoop:
            inhoud_van(v, uit)


def licentie_van(d: dict) -> tuple[str, str, bool]:
    """(identifier, link, conflict). Zie de uitleg bovenaan dit bestand."""
    lic = (d.get("metadata") or {}).get("license") or {}
    ident = (lic.get("identifier") or "").strip().lower()
    link = (lic.get("link") or "").strip()
    naam = (lic.get("name") or "").lower()
    link_nc = "by-nc" in link or "-nd" in link
    ident_nc = "nc" in ident.split("-") or "nd" in ident.split("-")
    naam_nc = "nietcommercieel" in naam.replace(" ", "") or "geenafgeleide" in naam.replace(" ", "")
    return ident, link, bool(link_nc) != bool(ident_nc or naam_nc)


# --------------------------------------------------------------------------
# Ophalen
# --------------------------------------------------------------------------

def haal_op(termen=None, licenties=None, min_tekens: int = 500,
            alleen_eenduidig: bool = False, start_rps: float = 3.0,
            max_arrangementen: int | None = None) -> Path:
    termen = termen or TERMEN
    licenties = licenties or VRIJE_LICENTIES
    sess = _sessie()
    throttle = Throttle(start_rps=start_rps, max_rps=8.0, bron="wikiwijs")
    ledger = Ledger("wikiwijs")
    uit_pad = CORPUS_DIR / "wikiwijs.jsonl.gz"

    print(f"Edurep: {len(licenties)} licenties x {len(termen)} termen "
          f"= {len(licenties) * len(termen)} deelqueries")

    alle: set[int] = set()
    grens_geraakt = []
    for lic in licenties:
        for term in termen:
            q = (f'lom.rights.copyrightandotherrestrictions="{lic}" '
                 f'AND lom.general.language=nl AND {term}')
            ids, vol = zoek(sess, throttle, q)
            alle |= ids
            if vol:
                grens_geraakt.append(f"{lic}/{term}")
        print(f"  {lic:<16} loopt op naar {len(alle):,} arrangementen")

    if grens_geraakt:
        print(f"\n  LET OP: {len(grens_geraakt)} deelqueries liepen tegen de "
              f"duizendgrens; daar mist materiaal.")
        print(f"    {', '.join(grens_geraakt[:8])}"
              f"{' ...' if len(grens_geraakt) > 8 else ''}")

    nieuw = sorted(i for i in alle if str(i) not in ledger)
    te_doen = nieuw[:max_arrangementen] if max_arrangementen else nieuw
    print(f"\n  {len(alle):,} gevonden, {len(alle) - len(nieuw):,} eerder al "
          f"opgehaald, {len(nieuw):,} nieuw"
          + (f", waarvan {len(te_doen):,} deze run (--max)"
             if len(te_doen) != len(nieuw) else ""))

    prog = Progress("wikiwijs", total=len(te_doen), every=3.0)
    buffer: list[Document] = []
    weg = Counter()
    per_licentie = Counter()
    conflicten = 0

    for aid in te_doen:
        r = haal_met_geduld(sess, EXPORT.format(id=aid), throttle)
        ledger.add(str(aid))
        if r is None:
            weg["niet op te halen"] += 1
            continue
        try:
            d = json.loads(r.text)
        except Exception:
            weg["json stuk"] += 1
            continue

        ident, link, conflict = licentie_van(d)
        if ident not in licenties:
            weg[f"licentie {ident or 'onbekend'}"] += 1
            continue
        if conflict:
            conflicten += 1
            if alleen_eenduidig:
                weg["licentie spreekt zichzelf tegen"] += 1
                continue

        blokken = []
        inhoud_van(d.get("sections") or [], blokken)
        tekst = "\n\n".join(x for x in (naar_tekst(b) for b in blokken) if x)
        titel = (d.get("title") or "").strip()
        if titel and not tekst.startswith(titel):
            tekst = f"{titel}\n\n{tekst}"
        if len(tekst) < min_tekens:
            weg["te weinig tekst"] += 1
            continue

        doc = Document(
            id=f"wikiwijs:{aid}",
            text=tekst,
            source="wikiwijs",
            license=ident,
            url=f"https://maken.wikiwijs.nl/{aid}/",
            date=(d.get("lastModifiedDate") or "")[:10],
            meta={"titel": titel,
                  "uitgever": ((d.get("publisher") or {}).get("name") or ""),
                  "auteurs": (d.get("documentAuthors") or [])[:10],
                  "licentie_link": link,
                  "licentie_conflict": conflict},
        )
        buffer.append(doc)
        per_licentie[ident] += 1
        prog.update(1, len(tekst.encode("utf-8")))

        if len(buffer) >= 200:
            write_jsonl(uit_pad, buffer, append=True)
            buffer.clear()
            ledger.flush()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    ledger.close()
    prog.done()
    tempo_bewaren("wikiwijs", throttle.rps, throttle.n_ok, throttle.n_429)

    bewaard = sum(per_licentie.values())
    print(f"\n  {bewaard:,} arrangementen in {uit_pad}")
    print(f"  licentie zegt zichzelf tegen bij {conflicten:,} "
          f"({100 * conflicten / max(1, bewaard):.1f}%), "
          f"gemarkeerd met licentie_conflict")
    if weg:
        print(f"\n  weggegooid ({sum(weg.values()):,}):")
        for reden, n in weg.most_common(12):
            print(f"    {reden:<36}{n:>7,}")
    print("\n  per licentie:")
    for lic, n in per_licentie.most_common():
        print(f"    {lic:<16}{n:>7,}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    blijf_wakker("boterham-wikiwijs")
    p = argparse.ArgumentParser(description="Open lesmateriaal via Edurep/Wikiwijs")
    p.add_argument("--termen", nargs="*", default=None)
    p.add_argument("--licenties", nargs="*", default=None)
    p.add_argument("--min-tekens", type=int, default=500)
    p.add_argument("--alleen-eenduidig", action="store_true",
                   help="arrangementen weigeren waarvan de licentievelden "
                        "elkaar tegenspreken")
    p.add_argument("--max", type=int, default=None, dest="max_arrangementen")
    p.add_argument("--rps", type=float, default=3.0)
    a = p.parse_args()
    haal_op(termen=a.termen, licenties=a.licenties, min_tekens=a.min_tekens,
            alleen_eenduidig=a.alleen_eenduidig, start_rps=a.rps,
            max_arrangementen=a.max_arrangementen)
