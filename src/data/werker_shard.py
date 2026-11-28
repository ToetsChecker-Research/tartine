"""Verwerkt een deel van het corpus als zelfstandig proces.

Waarom geen multiprocessing.Pool: op Windows start die met `spawn`, en de
kindprocessen openen daarvoor een handle naar hun ouder. Draait het hoofdproces
losgekoppeld op de achtergrond, dan mislukt dat met
`OSError: [WinError 87] De parameter is onjuist` en klapt de hele run. In de
voorgrond werkt het wel, wat het een bijzonder vervelende bug maakt: hij treft
juist de lange run die je 's nachts wegzet.

Dus doen we het zonder. Elke werker is een gewoon `python -m`-proces dat zijn
eigen deel van de documenten leest en zijn eigen deelbestand schrijft. Geen
gedeeld geheugen, geen handshake, geen pickle van megabytes aan tekst heen en
weer. Een werker die omvalt neemt de rest niet mee.

Verdeling: elke werker leest hetzelfde bronbestand maar pakt alleen document
i waarvoor i %% aantal == deel. Het uitpakken van gzip gebeurt dus meerdere
keren, maar dat kost seconden tegenover uren aan verwerkingstijd, en het
alternatief (vooraf splitsen) kost een volledige extra schrijfronde.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.clean import (QualityFilter, config_voor, herstel_afbreking,  # noqa: E501
                            herstel_leestekens, is_doorverwijspagina, normalize,
                            onbruikbaar_document, sjabloongaten,
                            strip_boilerplate, strip_encyclopedie,
                            strip_engelse_staart, strip_gutenberg,
                            strip_justel, strip_lesmateriaal, strip_parlement,
                            strip_publicatieblad, strip_pubmed,
                            strip_staatsblad, strip_wikitext,
                            verdicht_opsomming)

# Boven deze dichtheid is een wiki-document zo vol gaten van weggehaalde
# linksjablonen dat de zinnen niet meer lopen. Zie clean.sjabloongaten.
MAX_SJABLOONGATEN = 3.0

# `wetten.jsonl.gz` bevat geen wetten. De zoekvraag `cql.allRecords=1` met
# `x-connection=BWB` gaf op 14-09-2026 geteld 61.774 documenten, waarvan 45.892
# gemeentebladen, 5.104 Staatscourant, 3.417 Kamerstukken en nul uit het
# Basiswettenbestand. Die kregen zo het gewicht van `wetten` in de mix, terwijl
# `gemeenteblad` juist is uitgesloten omdat het vrijwel allemaal hetzelfde
# vergunningssjabloon is. Het documentnummer zegt uit welk blad het komt.
_KOOP_PREFIX = {
    "gmb": "gemeenteblad", "stcrt": "staatscourant", "kst": "kamerstukken",
    "ah": "kamervragen", "kv": "kamervragen_open", "h": "handelingen",
    "stb": "staatsblad", "trb": "tractatenblad", "wsb": "waterschapsblad",
    "prb": "provinciaalblad", "bgr": "bladgr",
}

# Bronnen waar een korte regel zonder eindleesteken een kop is en geen inhoud.
# De Engelse wiki-varianten komen uit dezelfde dumps in hetzelfde formaat en
# hoorden hier vanaf het begin bij; tot 25-08-2026 stonden ze er niet, dus
# kregen ze de wikitext-, kop- en infoboxresten niet weggehaald.
ENCYCLOPEDISCH = {"wikipedia", "wikinews", "wikibooks", "wikivoyage", "wikisource",
                  "wikipedia_en", "wikinews_en", "wikibooks_en"}

# Bronnen met presentielijsten, documentkoppen en uitstelberichten.
PARLEMENTAIR = {"handelingen", "kamerdebatten", "kamerstukken", "kamervragen",
                "kamervragen_open"}

# Bronnen die uit html zijn geschraapt. Daar laat het strippen van inline-tags
# een lege regel tussen elk paar opsommingsitems achter. Zie
# clean.verdicht_opsomming.
GESCHRAAPT = {"rijksoverheid", "wikiwijs"}

# Engelse lesmateriaalplatforms. Ook uit html geschraapt, dus dezelfde
# opsommingsreparatie, plus de sjabloonresten die alleen daar voorkomen.
LESMATERIAAL = {"pressbooks_en", "libretexts_en", "oercommons_en"}

# Examens gaan hier bewust niet doorheen: de licentie van het CvTE staat
# hergebruik toe "zonder enige wijziging". Normaliseren zou dat schenden. De
# pdf-eigen reparaties zitten daarom in fetch_examens.py, waar ze de tekst
# terugbrengen naar wat er in het werk stond in plaats van hem te veranderen.
ONGEWIJZIGD = {"examens"}
from src.data.common import STATE_DIR, read_jsonl_deel, write_jsonl
from src.data.decontaminate import INDEX_PATH, ngram_hashes, normaliseer
from src.data.dedup import MinHasher, _woorden, exacte_hash
from src.data.pii import behoud_uit, scrubber_voor

DEEL_DIR = STATE_DIR / "delen"


_ENGELSE_WIKI_URL = re.compile(r"https://nl\.(wiki[a-z]+)_en\.org/")
_DUBBELE_TITEL = re.compile(r"\A\s*([^\n]{10,400}?) \1(?=\s*\n)")


def herlabel(doc: dict) -> dict:
    """Zet `source` en `license` van een document uit `wetten` goed.

    Alleen echte BWB-documenten blijven `wetten`. Een onbekend voorvoegsel
    wordt `koop_overig`, zonder gewicht, want van die documenten weten we niet
    wat ze zijn en dan horen ze niet stilzwijgend in de training.
    """
    # De Engelse wiki-dumps van vóór 14-09-2026 hebben een url als
    # "https://nl.wikipedia_en.org/wiki/...". Opnieuw ophalen kost bij enwiki een
    # halve dag, dus het adres wordt hier rechtgezet.
    url = doc.get("url") or ""
    if "_en.org/" in url:
        doc["url"] = _ENGELSE_WIKI_URL.sub(r"https://en.\1.org/", url)
    if doc.get("source") != "wetten":
        return doc
    docid = doc.get("id") or ""
    if docid.upper().startswith("BWB"):
        return doc
    from src.data.common import BRON_LICENTIE
    bron = _KOOP_PREFIX.get(docid.split("-", 1)[0], "koop_overig")
    doc["source"] = bron
    doc["license"] = BRON_LICENTIE.get(bron, "pd-art15b-aw")
    return doc


def schoon_tekst(bron: str, tekst: str,
                 filters: dict[str, QualityFilter]) -> tuple[str, str | None]:
    """De schoonmaak van één document: (tekst, None), of (tekst, reden) als
    het weg moet.

    Losgetrokken uit de werkerlus zodat de keuring precies deze stappen kan
    tonen. Anders keurt een mens iets anders dan wat het model te zien krijgt.
    PII, decontaminatie en dedup zitten hier bewust niet in: die hebben
    toestand nodig (een scrubber per bron, de index, de bandhashes).
    """
    if bron in ENCYCLOPEDISCH and sjabloongaten(tekst) >= MAX_SJABLOONGATEN:
        return tekst, "sjabloongaten"
    if bron not in ONGEWIJZIGD:
        # herstel_leestekens draait op élke bron en niet alleen op de
        # geschraapte. Gemeten 17-08-2026 op 2.000 documenten per bron staat er
        # een spatie vóór een leesteken in 95,3% van de kamerdebatten ("De
        # voorzitter :"), 77,8% van de Handelingen, 45,5% van de kamerstukken en
        # 36,4% van de rechtspraak ("[adres] te [plaats] ."). Het komt uit de
        # xml-extractie en uit onze eigen PII-vervanging, en in geen enkele vorm
        # van Nederlands is het correct.
        tekst = herstel_leestekens(strip_boilerplate(normalize(tekst)))
    # Encyclopedische bronnen krijgen een extra ronde: kopregels, tabelresten en
    # sleutel-waardeparen eruit. Bij rechtspraak en Handelingen mag dat juist
    # niet, daar is een korte regel zonder punt meestal een sprekersnaam of een
    # dictum.
    if bron in ENCYCLOPEDISCH:
        # Een doorverwijspagina is een wegwijzer en geen artikel: een reeks
        # onvoltooide zinnen die allemaal met hetzelfde woord beginnen.
        # Weigeren en niet knippen, want er blijft niets over.
        if is_doorverwijspagina(tekst):
            return tekst, "doorverwijspagina"
        tekst = strip_encyclopedie(herstel_afbreking(strip_wikitext(tekst)))
        if bron.endswith("_en"):
            tekst = strip_engelse_staart(tekst)
    elif bron in GESCHRAAPT:
        tekst = verdicht_opsomming(tekst)
    elif bron in ("eurlex", "eurlex_en"):
        tekst = strip_publicatieblad(tekst)
    elif bron == "belgischstaatsblad":
        tekst = strip_justel(tekst)
    elif bron == "staatsblad":
        tekst = herstel_afbreking(strip_staatsblad(tekst))
    elif bron == "wetten":
        # De BWB-xml heeft een intitulé en een citeertitel, en die zijn vaak
        # gelijk: "Regeling vermogenswaardering Ioaz Regeling vermogenswaardering
        # Ioaz" als eerste regel.
        tekst = _DUBBELE_TITEL.sub(r"\1", tekst, count=1)
    elif bron == "gutenberg_en":
        tekst = strip_gutenberg(tekst)
    elif bron == "pubmed_en":
        tekst = strip_pubmed(tekst)
    elif bron in LESMATERIAAL:
        tekst = verdicht_opsomming(strip_lesmateriaal(tekst))
    elif bron in PARLEMENTAIR:
        # Eerst kijken of het document als geheel zin heeft: een uitstelbericht
        # is een vraag zonder antwoord, en dat is precies het register waarvoor
        # we kamervragen ophalen.
        reden = onbruikbaar_document(tekst)
        if reden:
            return tekst, reden
        # herstel_afbreking erbij: de KOOP-xml breekt regels midden in een zin
        # ("Vragen van het lid ... aan de\nminister en de staatssecretaris").
        tekst = herstel_afbreking(strip_parlement(tekst))

    if bron not in filters:
        filters[bron] = QualityFilter(config_voor(bron))
    return tekst, filters[bron].check(tekst) or None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deel", type=int, required=True)
    p.add_argument("--aantal", type=int, required=True)
    p.add_argument("--bronnen", nargs="+", required=True)
    p.add_argument("--zonder-decontaminatie", action="store_true")
    p.add_argument("--hervat", action="store_true",
                   help="verder waar dit deel gebleven was (zie herstel_delen.py)")
    p.add_argument("--sla-over", default=None,
                   help="bestand met document-id's die al in data/schoon staan")
    a = p.parse_args()
    al_binnen: set[str] = set()
    if a.sla_over:
        with open(a.sla_over, encoding="utf-8") as f:
            al_binnen = {r.rstrip("\n") for r in f if r.strip()}

    DEEL_DIR.mkdir(parents=True, exist_ok=True)
    uit_pad = DEEL_DIR / f"deel-{a.deel:03d}.jsonl.gz"
    stat_pad = DEEL_DIR / f"deel-{a.deel:03d}.json"

    # gelezen telt per bronbestand hoeveel documenten van het eigen deel al
    # binnen zijn. Dat is het enige getal waarmee je verder kunt: `uit` telt wat
    # de filters overlieten en zegt niets over de plek in de invoer.
    gelezen: dict[str, int] = {}
    stats: dict[str, dict] = {}
    kwaliteit: dict[str, dict] = {}
    pii: dict[str, dict] = {}
    n_uit = 0

    if a.hervat and stat_pad.exists():
        stand = json.loads(stat_pad.read_text(encoding="utf-8"))
        if not stand.get("gecontroleerd"):
            raise SystemExit(
                f"deel {a.deel}: het deelbestand is niet nagelopen. Draai eerst "
                f"scripts/herstel_delen.py --deel {a.deel}, anders komt de staart "
                f"van een afgebroken schrijfblok dubbel in het corpus.")
        gelezen = dict(stand.get("gelezen", {}))
        n_uit = stand["uit"]
        stats, kwaliteit, pii = stand["stats"], stand["kwaliteit"], stand["pii"]
        print(f"deel {a.deel}: hervat op {n_uit:,} documenten, "
              f"{sum(gelezen.values()):,} al gelezen")
    elif uit_pad.exists():
        uit_pad.unlink()

    # mmap: alle werkers delen dezelfde pagina's van de 130 MB-index via de
    # paginacache in plaats van er elk een eigen kopie van te maken.
    index = None if a.zonder_decontaminatie else np.load(INDEX_PATH, mmap_mode="r")
    minhash = MinHasher()
    filters: dict[str, QualityFilter] = {}
    scrubbers: dict[str, object] = {}

    buffer: list[dict] = []

    def tel(bron: str, sleutel: str, n: int = 1) -> None:
        s = stats.setdefault(bron, {})
        s[sleutel] = s.get(sleutel, 0) + n

    for pad in a.bronnen:
        pad = Path(pad)
        bron_naam = pad.name.replace(".jsonl.gz", "")
        # De verdeling zit in de lezer zelf, zodat regels van andere werkers
        # niet eens door json.loads gaan. Zie read_jsonl_deel voor de meting.
        stroom = read_jsonl_deel(pad, a.deel, a.aantal)
        if gelezen.get(bron_naam):
            # Bij hervatten het al verwerkte stuk overslaan. Het uitpakken
            # gebeurt toch, want gzip is niet terug te spoelen; wat we uitsparen
            # is het werk erna, en dat is waar de uren in zitten.
            stroom = itertools.islice(stroom, gelezen[bron_naam], None)
        for doc in stroom:
            gelezen[bron_naam] = gelezen.get(bron_naam, 0) + 1
            if al_binnen and doc.get("id") in al_binnen:
                continue
            bron = herlabel(doc).get("source", bron_naam)
            tel(bron, "ingelezen")

            tekst, reden = schoon_tekst(bron, doc.get("text", ""), filters)
            if reden:
                tel(bron, "weg_kwaliteit")
                k = kwaliteit.setdefault(bron, {})
                k[reden] = k.get(reden, 0) + 1
                continue

            if bron not in scrubbers:
                scrubbers[bron] = scrubber_voor(bron)
            sc = scrubbers[bron]
            voor = dict(sc.counts)
            tekst = sc.scrub(tekst, behoud_uit(doc))
            for k2, v in sc.counts.items():
                delta = v - voor.get(k2, 0)
                if delta:
                    d = pii.setdefault(bron, {})
                    d[k2] = d.get(k2, 0) + delta

            if index is not None:
                h = ngram_hashes(normaliseer(tekst))
                if h.size:
                    pos = np.searchsorted(index, h)
                    pos[pos >= index.size] = 0
                    if int((np.asarray(index[pos]) == h).sum()):
                        tel(bron, "weg_benchmark")
                        continue

            woorden = _woorden(tekst)
            banden = minhash.bandhashes(tekst, woorden)
            buffer.append({
                "text": tekst, "source": bron,
                "license": doc.get("license", "onbekend"),
                "id": doc.get("id", ""), "url": doc.get("url", ""),
                # meta draagt bronspecifieke velden mee, zoals de door de
                # rechtbank geschreven inhoudsindicatie. Dat is gratis
                # samenvattingstrainingsdata en mag niet onderweg wegvallen.
                "meta": doc.get("meta") or {},
                "exact": str(exacte_hash(tekst, woorden)),
                "banden": None if banden is None else banden.tolist(),
            })
            n_uit += 1
            if len(buffer) >= 2000:
                write_jsonl(uit_pad, buffer, append=True)
                buffer.clear()
                # Tussentijds wegschrijven zodat de orkestrator kan zien dat er
                # voortgang is, ook al is dit deel nog lang niet klaar.
                stat_pad.write_text(json.dumps(
                    {"deel": a.deel, "klaar": False, "uit": n_uit,
                     "gelezen": gelezen, "gecontroleerd": True, "stats": stats,
                     "kwaliteit": kwaliteit, "pii": pii}, ensure_ascii=False),
                    encoding="utf-8")

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    stat_pad.write_text(json.dumps(
        {"deel": a.deel, "klaar": True, "uit": n_uit, "gelezen": gelezen,
         "gecontroleerd": True, "stats": stats, "kwaliteit": kwaliteit,
         "pii": pii}, ensure_ascii=False), encoding="utf-8")
    print(f"deel {a.deel}: {n_uit:,} documenten")


if __name__ == "__main__":
    main()
