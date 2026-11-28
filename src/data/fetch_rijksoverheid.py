"""Haalt rijksoverheid.nl op: wetten en regels uitgelegd in gewone taal.

Waarom niet gewoon het Basiswettenbestand
-----------------------------------------
Het BWB staat klaar bij KOOP, 7,2 miljoen documenten, publiek domein onder
art. 11 Auteurswet. Maar wetteksten zijn geschreven om juridisch dicht te
zitten, niet om gelezen te worden:

  "Indien de aanvraag betrekking heeft op een activiteit als bedoeld in
  artikel 2.1, eerste lid, onder e, wordt de omgevingsvergunning geweigerd
  indien (...)"

Onze tokenizer is al scheef naar juridisch Nederlands en
drie van de vier EuroEval-taken zijn encyclopedisch. Nog een paar miljard
tokens wetteksten duwt precies de verkeerde kant op.

Rijksoverheid.nl legt diezelfde regels uit in de taal waarin iemand ze zou
vragen: "Hoeveel mag mijn huur per jaar stijgen?" met het antwoord eronder in
gewone zinnen. Dat is dezelfde kennis in het register dat we missen.

De rechten
----------
Rijksoverheid.nl verklaart de tekst op de site onder CC0 1.0, met één
uitzondering die er expliciet bij staat: foto's, video's en infographics vallen
er niet onder, want daar rust auteursrecht van derden op. Wij halen alleen
tekst op, dus dat raakt ons niet, en er wordt ook geen `<img>` gevolgd.

Wat er ligt
-----------
De sitemap-index verwijst naar 1.199 deelsitemaps. Twee soorten pagina's zijn
interessant:

  vraag-en-antwoord   De kop is letterlijk een vraag, de pagina is het
                      antwoord. Een vraag-antwoordpaar dat door de rijksoverheid
                      zelf is geschreven, in gewone taal, over regelgeving.
  onderwerpen         Uitleg per onderwerp, zelfde register, langere stukken.

Documenten (kamerbrieven, rapporten) zijn pdf's en zitten grotendeels al in de
kamerstukken; die staan standaard uit.
"""

from __future__ import annotations

import html
import re
import sys
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger,  # noqa: E402
                             Progress, Throttle, haal_met_geduld,
                             tempo_bewaren, write_jsonl)
from src.wakker import blijf_wakker  # noqa: E402

BASIS = "https://www.rijksoverheid.nl"
SITEMAP = f"{BASIS}/sitemap.xml"
LICENTIE = "cc0-1.0"

# De paden zoals ze in de sitemap staan, en dat is niet hetzelfde als de paden
# die de site nog serveert. `/onderwerpen/huurverhoging` werkt gewoon, maar
# staat in geen enkele sitemap; de sitemap gebruikt `/themas/`. De eerste versie
# van dit bestand zocht op `/onderwerpen/` en vond er daarom nul, zonder dat er
# iets misging: er was simpelweg niets dat matchte.
#
# Verdeling over ~120.000 urls, gemeten op een steekproef van 12 deelsitemaps:
#   documenten 88%  ·  actueel 10%  ·  themas 1,3%  ·  vraag-en-antwoord 0,5%
SOORTEN = {
    "vraag-en-antwoord": "/vraag-en-antwoord/",
    # De diepe themapagina's zijn artikelen ("Leeftijdsdiscriminatie op de
    # arbeidsmarkt", 1.493 tekens). De ondiepe zijn navigatie met kaartjes en
    # leveren na het strippen van `<nav>` nul tekens op; die vallen vanzelf af
    # op `min_tekens`.
    "themas": "/themas/",
    # Landingspagina's bij een pdf: kop plus een samenvatting van een paar
    # honderd tekens. Dat is 88% van de site, dus ~105.000 pagina's en ruwweg
    # 9M tokens, maar het zijn samenvattingen en geen volledige documenten, en
    # de pdf's eronder zitten grotendeels al in kamerstukken. Staat daarom uit.
    "documenten": "/documenten/",
}

STANDAARD_SOORTEN = ["vraag-en-antwoord", "themas"]

BLOKEIND = re.compile(r"</(p|div|li|h[1-6]|tr|table|section|dd|dt)>", re.IGNORECASE)

# Blokken die op elke pagina staan en niets met het onderwerp te maken hebben.
# `video`, `audio` en `object` staan erbij sinds 17-08-2026: de mediaspeler
# levert anders een blok "0:00 / 0:00 Downloaden ... mp4 113 MB Ondertiteling
# srt Download" op, midden in een verder prima artikel. Gemeten: 4,5% van de
# pagina's.
MEUBILAIR = re.compile(
    r"(?s)<(script|style|nav|form|aside|figure|noscript|video|audio|object)\b"
    r".*?</\1>", re.IGNORECASE)

# Tags die midden in een zin staan. Die mogen niet door een spatie vervangen
# worden, want dan komt er een spatie tussen het woord en het leesteken:
#
#   "Vraag zorgtoeslag aan bij Dienst Toeslagen ."
#   "Als u uit 1 van deze landen komt: Europese Unie (EU) ;"
#
# Gemeten 17-08-2026: 70,5% van de pagina's had dit. Het is niet inhoudelijk
# fout, maar het staat in bijna elke zin en dus leert het model die spatie.
INLINE = re.compile(
    r"</?(?:a|span|strong|b|em|i|u|abbr|sup|sub|small|mark|code|q|cite|time|"
    r"label|bdi|wbr)\b[^>]*>", re.IGNORECASE)

# Losse regels die de site zelf zijn en niet het onderwerp. Ze overleven het
# strippen van `<nav>` omdat ze in de hoofdtekst staan: het zijn knoppen en
# voorleeshulpen die als tekst in de html staan.
JUNKREGEL = re.compile(
    r"^\s*(?:Terug naar (?:inhoudsopgave|boven)|Lees voor|Lees verder"
    r"|Read this (?:information|page) in English"
    r"|Deel deze pagina|Print(?: deze pagina)?|Downloaden?|Download"
    r"|Ondertiteling|Audiobeschrijving|Uitgeschreven tekst"
    r"|\d+:\d\d(?:\s*/\s*\d+:\d\d)?|/|srt|mp3|mp4"
    r"|Meer (?:vragen en antwoorden|nieuws|onderwerpen|documenten))\s*$",
    re.IGNORECASE)

# Staartteksten die de extractie soms meepakt. Ze zijn kort, ze staan achteraan,
# en ze vertellen niets over het onderwerp.
STAARTZINNEN = (
    "Deze informatie is geplaatst door",
    "Hebt u een vraag over dit onderwerp",
    "Bent u tevreden over deze pagina",
    "Zoeken binnen Rijksoverheid.nl",
)


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-corpus/0.1 (open Nederlandse dataset)",
        "Accept": "text/html,application/xml,*/*",
    })
    return s


def alle_urls(sess, throttle: Throttle, soorten: list[str],
              max_kaarten: int | None = None) -> list[tuple[str, str]]:
    """(url, soort) voor elke pagina van de gevraagde soorten."""
    r = haal_met_geduld(sess, SITEMAP, throttle)
    if r is None:
        return []
    deelkaarten = re.findall(r"<loc>(.*?)</loc>", r.text)
    if max_kaarten:
        deelkaarten = deelkaarten[:max_kaarten]
    print(f"  {len(deelkaarten):,} deelsitemaps")

    uit: list[tuple[str, str]] = []
    gezien: set[str] = set()
    for i, kaart in enumerate(deelkaarten, 1):
        rk = haal_met_geduld(sess, kaart, throttle)
        if rk is None:
            continue
        for u in re.findall(r"<loc>(.*?)</loc>", rk.text):
            if u in gezien:
                continue
            for soort in soorten:
                if SOORTEN[soort] in u:
                    # Een themapagina met /vraag-en-antwoord/ erin is een vraag,
                    # geen thema. De specifiekere soort wint.
                    if soort != "vraag-en-antwoord" and "/vraag-en-antwoord/" in u:
                        continue
                    gezien.add(u)
                    uit.append((u, soort))
                    break
        if i % 100 == 0:
            print(f"    sitemap {i}/{len(deelkaarten)}: {len(uit):,} pagina's",
                  flush=True)
    return uit


def leeg_html(fragment: str) -> str:
    """Html naar platte tekst, zonder de sporen van het strippen zelf.

    Drie dingen die 17-08-2026 zijn rechtgezet, alle drie gevonden in de data
    en niet door een test:

      inline-tags werden een spatie, waardoor er een spatie voor elk leesteken
      kwam te staan ("Dienst Toeslagen ."). Ze verdwijnen nu zonder spoor;

      `<li>` gaf "\\n- " en `</li>` gaf nóg een "\\n", zodat elk opsommingsitem
      een lege regel achter zich kreeg die in de bron niet staat. `</li>` telt
      nu niet meer als blokeinde;

      knopteksten ("Lees voor", "Terug naar inhoudsopgave") en de mediaspeler
      stonden gewoon in de hoofdtekst. Die gaan er per regel uit.
    """
    t = MEUBILAIR.sub(" ", fragment)
    t = re.sub(r"<br\s*/?>", "\n", t, flags=re.IGNORECASE)
    t = INLINE.sub("", t)
    t = re.sub(r"<li\b[^>]*>", "\n- ", t, flags=re.IGNORECASE)
    t = re.sub(r"</li>", "", t, flags=re.IGNORECASE)
    t = BLOKEIND.sub("\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = html.unescape(t)
    t = re.sub(r"[ \t]+", " ", t)
    regels = [r.strip() for r in t.split("\n")]
    regels = [r for r in regels if not JUNKREGEL.match(r)]
    t = "\n".join(regels)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


# Een themapagina die alleen doorverwijst. Zo ziet er een uit:
#
#   Gelijke behandeling op het werk
#   Vraag en antwoord
#   - Welke vragen mogen niet gesteld worden tijdens een sollicitatiegesprek?
#   - Wat zijn de regels voor een medische keuring bij een sollicitatie?
#   ...
#   Nieuws
#   - Meer openheid over loonkloof tussen mannen en vrouwen
#
# Er staat geen uitleg in, alleen de titels van andere pagina's. Die andere
# pagina's halen we los op, dus dit is puur dubbelop plus ruis. Hij kwam door
# `min_tekens` heen omdat een lijst met twintig linkteksten makkelijk 1.100
# tekens haalt: lengte meet geen inhoud.
_LINKKOPPEN = ("vraag en antwoord", "nieuws", "documenten", "onderwerpen",
               "meer over dit onderwerp", "publicaties", "wetten en regelingen",
               "zie ook", "gerelateerde onderwerpen")


def is_navigatiepagina(tekst: str) -> bool:
    """True als deze pagina alleen naar andere pagina's wijst.

    De maatstaf is niet de lengte maar de aanwezigheid van lopende tekst: twee
    alinea's van vijftien woorden of meer maken het een artikel, hoeveel links
    er ook onder staan.

    Een hoog aandeel opsommingstekens is op zichzelf niet genoeg, en dat was de
    eerste versie wel. Die weigerde 6,7% van de pagina's, waaronder "Welke
    arbeidsvoorwaarden heb ik als uitzendkracht?": een echte uitleg met een
    opsomming van regels eronder. Het verschil met een navigatiepagina zit in
    wat er in de opsomming staat: een link is een titel (kort, geen punt aan het
    eind, vaak een vraag), een regel uit een uitleg is een zin.
    """
    regels = [r.strip() for r in tekst.split("\n") if r.strip()]
    if len(regels) < 4:
        return False
    proza = sum(1 for r in regels
                if len(r.split()) >= 15 and r.rstrip().endswith((".", "!", "?", '"', "”")))
    if proza >= 2:
        return False
    bullets = [r for r in regels if r.startswith("- ")]
    if not bullets:
        return False
    titelachtig = sum(1 for r in bullets if not r.rstrip().endswith((".", ";", ",")))
    # De kop telt alleen als er direct een linklijst onder hangt. Dat is de
    # vorm van een landingspagina: "Vraag en antwoord" en daaronder meteen de
    # titels. Staat de kop ergens los, dan is het een gewone tussenkop.
    koppen = sum(1 for i, r in enumerate(regels[:-1])
                 if r.lower().rstrip(":") in _LINKKOPPEN
                 and regels[i + 1].startswith("- "))
    veel_links = len(bullets) / len(regels) > 0.4 and titelachtig / len(bullets) > 0.7
    # De sectiekop is de doorslaggevende voorwaarde en geen alternatief. Zonder
    # die eis sneuvelde "Welke landen zijn lid van de NAVO?", waar de opsomming
    # van 32 landennamen juist het antwoord is. Een landingspagina zet zijn
    # links altijd onder een kop als "Vraag en antwoord" of "Nieuws"; een
    # antwoord met een lijst erin doet dat nooit.
    return koppen >= 1 and veel_links


def ontleed(pagina: str) -> tuple[str, str]:
    """(kop, tekst). Lege kop betekent: deze pagina is niet bruikbaar."""
    kop = ""
    m = re.search(r"(?s)<h1[^>]*>(.*?)</h1>", pagina)
    if m:
        kop = leeg_html(m.group(1)).strip()
    hoofd = re.search(r"(?s)<main\b.*?</main>", pagina)
    if not hoofd:
        return "", ""
    tekst = leeg_html(hoofd.group(0))
    for zin in STAARTZINNEN:
        i = tekst.find(zin)
        if i > 200:
            tekst = tekst[:i].strip()
    return kop, tekst


def haal_op(soorten=None, min_tekens: int = 250, start_rps: float = 3.0,
            max_paginas: int | None = None,
            max_kaarten: int | None = None) -> Path:
    soorten = soorten or list(STANDAARD_SOORTEN)
    sess = _sessie()
    throttle = Throttle(start_rps=start_rps, max_rps=8.0, bron="rijksoverheid")
    ledger = Ledger("rijksoverheid")
    uit_pad = CORPUS_DIR / "rijksoverheid.jsonl.gz"

    print(f"Rijksoverheid.nl ({', '.join(soorten)}), tekst onder CC0")
    urls = alle_urls(sess, throttle, soorten, max_kaarten)
    per_soort = Counter(s for _, s in urls)
    print(f"  gevonden: " + ", ".join(f"{s} {n:,}" for s, n in per_soort.items()))

    nieuw = [(u, s) for u, s in urls if u not in ledger]
    te_doen = nieuw[:max_paginas] if max_paginas else nieuw
    print(f"  {len(urls) - len(nieuw):,} eerder opgehaald, {len(te_doen):,} te doen")

    prog = Progress("rijksoverheid", total=len(te_doen), every=3.0)
    buffer: list[Document] = []
    weg = Counter()
    bewaard = Counter()

    for url, soort in te_doen:
        r = haal_met_geduld(sess, url, throttle)
        ledger.add(url)
        if r is None:
            weg["niet op te halen"] += 1
            continue
        kop, tekst = ontleed(r.text)
        if not kop:
            weg["geen kop"] += 1
            continue
        if len(tekst) < min_tekens:
            weg["te weinig tekst"] += 1
            continue
        if is_navigatiepagina(tekst):
            weg["alleen doorverwijzingen"] += 1
            continue

        doc = Document(
            id=f"rijksoverheid:{url.split('rijksoverheid.nl/')[-1]}",
            text=f"{kop}\n\n{tekst}",
            source="rijksoverheid",
            license=LICENTIE,
            url=url,
            meta={"soort": soort, "titel": kop,
                  # Bij een vraag-en-antwoordpagina is de kop letterlijk de
                  # vraag. Dat apart vastleggen scheelt straks raden in
                  # bouw_instructie.py.
                  "vraag": kop if soort == "vraag-en-antwoord" else "",
                  "antwoord": tekst if soort == "vraag-en-antwoord" else ""},
        )
        buffer.append(doc)
        bewaard[soort] += 1
        prog.update(1, len(doc.text.encode("utf-8")))

        if len(buffer) >= 300:
            write_jsonl(uit_pad, buffer, append=True)
            buffer.clear()
            ledger.flush()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    ledger.close()
    prog.done()
    tempo_bewaren("rijksoverheid", throttle.rps, throttle.n_ok, throttle.n_429)

    print(f"\n  {sum(bewaard.values()):,} pagina's in {uit_pad}")
    for soort, n in bewaard.most_common():
        print(f"    {soort:<22}{n:>7,}")
    if weg:
        print(f"\n  weggegooid ({sum(weg.values()):,}):")
        for reden, n in weg.most_common():
            print(f"    {reden:<22}{n:>7,}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    blijf_wakker("boterham-rijksoverheid")
    p = argparse.ArgumentParser(description="Rijksoverheid.nl, tekst onder CC0")
    p.add_argument("--soorten", nargs="*", default=None, choices=list(SOORTEN))
    p.add_argument("--min-tekens", type=int, default=250)
    p.add_argument("--max", type=int, default=None, dest="max_paginas")
    p.add_argument("--max-sitemaps", type=int, default=None, dest="max_kaarten",
                   help="alleen de eerste N deelsitemaps lezen (om te proeven)")
    p.add_argument("--rps", type=float, default=3.0)
    a = p.parse_args()
    haal_op(soorten=a.soorten, min_tekens=a.min_tekens, start_rps=a.rps,
            max_paginas=a.max_paginas, max_kaarten=a.max_kaarten)
