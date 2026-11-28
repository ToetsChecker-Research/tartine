"""Haalt centrale examens en correctievoorschriften op van examenblad.nl.

De rechtenvraag, want die bepaalt hier alles
--------------------------------------------
De copyrightpagina van examenblad.nl zegt letterlijk:

  "Het auteursrecht van deze site en van de hier beschikbare opgaven en examens
  ligt bij de Staat der Nederlanden. (...) Iedere andere openbaarmaking of
  verveelvoudiging al dan niet voor commercieel hergebruik en mits voorzien van
  een bronvermelding en zonder enige wijziging is toegestaan, tenzij expliciet
  op de site of het werk anders wordt aangegeven."

Dat is ruim, en het heeft twee harde randen. Daar is de hele opzet van dit
bestand op gebouwd.

  1. "Zonder enige wijziging." De vraagtekst gaat er dus **ongewijzigd** in.
     Geen normalisatie, geen PII-filter, geen aanhalingstekens rechtzetten.
     Wat we wél weghalen is paginameubilair (kopregels als
     "VW-1025-a-24-1-o 3 / 11 lees verder"), want dat is de omlijsting van de
     pdf en niet het werk. Dat onderscheid staat in `strip_meubilair()` en
     nergens anders, zodat het te controleren is.

     Sinds 17-08-2026 staat er één ding naast: `herstel_pdf()` plakt woorden
     terug aan elkaar die pypdf heeft opgebroken ("conc urrentie",
     "migr atiestromen", "Ist anbul"). Dat lijkt op een wijziging en is het
     tegendeel: die spaties staan niet in het werk, ze zijn door onze extractie
     toegevoegd. Ze weghalen brengt de tekst dichter bij wat het CvTE heeft
     gepubliceerd in plaats van er verder vandaan. De reparatie leunt op een
     woordenlijst uit ons eigen corpus (`src/data/lexicon.py`), doet niets waar
     hij twijfelt, en telt wat hij doet.

     Wat we ook weghalen: de aanwijzingen aan de corrector ("Opmerking: voor
     elke fout 1 scorepunt in mindering brengen") en de scorepunten in de
     kantlijn. Die gaan over het nakijken en niet over de stof. Zie
     `snoei_antwoord()`.

  2. Werk van derden. Het CvTE schrijft in elke syllabus dat het hergebruik van
     auteursrechtelijk beschermd werk van derden ín de examens niet door het
     CvTE geregeld wordt. Dat zijn de leesteksten bij de talen, de
     bronnenboekjes bij geschiedenis, de kaarten en tabellen. Vragen die
     daarnaar verwijzen gaan er dus uit, en hele vakken waar dat structureel zo
     is gaan er in hun geheel uit. Zie `TAALVAKKEN` en `VERWIJZINGEN`.

Wat er daarna nog overblijft is een vraag die op zichzelf staat, van de Staat
der Nederlanden is, en met bronvermelding herbruikt mag worden.

Waarom het de moeite is
-----------------------
Het correctievoorschrift geeft bij elke vraag het officiële antwoord met de
scorepunten erbij. Dat is een vraag-antwoordpaar dat door vakdocenten is
geschreven en door het CvTE is vastgesteld, in het register van MMLU-nl. Zulke
paren kunnen we nergens anders kopen.

De teleurstelling zit in de pdf's
---------------------------------
Formules overleven de tekstextractie niet. `f(x) = x^5 - 3x` komt eruit als
"5() 3f xx x x". Bij wiskunde, natuurkunde en scheikunde is daarmee het grootste
deel onbruikbaar, en dat is geen filterkeuze maar een eigenschap van de bron.
`ruis_score()` meet het per vraag in plaats van het per vak te gokken, en wat
erdoorheen komt is leesbaar. De rapportage onderaan zegt hoeveel er sneuvelt,
want een filter waarvan je de opbrengst niet kent is geen filter maar een hoop.
"""

from __future__ import annotations

import io
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import (CORPUS_DIR, Document, Ledger,  # noqa: E402
                             Progress, Throttle, haal_met_geduld,
                             tempo_bewaren, write_jsonl)
from src.data.lexicon import herstel_spaties  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

BASIS = "https://www.examenblad.nl"
LICENTIE = "cvte-bronvermelding-ongewijzigd"

NIVEAUS = ["vwo", "havo", "vmbo-gl", "vmbo-tl", "vmbo-kb", "vmbo-bb"]

# De live site draait van 2018; 2002 tot 2017 staat op cvte.sitearchief.nl en
# heeft een ander adresschema. Dat is bewust niet meegenomen: eerst meten wat
# deze tien jaargangen opleveren.
JAREN = list(range(2018, 2027))

# Vakken waar het examen om een tekst van een ander heen is gebouwd. Bij de
# talen is dat het hele examen: leesvaardigheid met krantenartikelen en
# literaire fragmenten van uitgevers. Daar valt geen bruikbare vraag uit te
# knippen, want de vraag zonder de tekst is betekenisloos en de tekst mag niet
# mee.
TAALVAKKEN = ("nederlands", "engels", "duits", "frans", "spaans", "fries",
              "russisch", "turks", "arabisch", "italiaans", "grieks", "latijn",
              "ktv", "letterkunde")

# Een vraag die hiernaar verwijst leunt op iets dat niet in de tekst zit: een
# bronnenboekje, een figuur, een tabel, een uitwerkbijlage. Of het nou van een
# derde is of gewoon een plaatje, zonder dat ding is de vraag onbeantwoordbaar
# en dus waardeloos als trainingsvoorbeeld.
_VERWIJSWOORDEN = [
    "bron", "bronnen", "bronnenboekje", "informatiebron", "uitwerkbijlage",
    "bijlage", "figuur", "figuren", "afbeelding", "afbeeldingen", "tabel",
    "tabellen", "grafiek", "diagram", "kaart", "kaartfragment", "foto",
    "fotos", "atlas", "fragment", "tekening", "schema", "hierboven",
    "bovenstaande", "onderstaande", "nevenstaande",
]


def _gespatieerd(woord: str) -> str:
    """Een patroon dat het woord ook vindt als de pdf er spaties in heeft gezet.

    pypdf breekt woorden willekeurig op: "uitwerkb ijlage", "sam enwerking".
    Een filter op `\\buitwerkbijlage\\b` mist dat dus, en dan glipt precies de
    vraag door die naar een bijlage verwijst. Gemeten op vwo 2024: dat gebeurde.
    Tussen elke letter mag nu witruimte staan, en de woordgrens aan het begin
    blijft staan zodat "bron" niet binnen een ander woord aanslaat.
    """
    return r"\b" + r"\s*".join(re.escape(c) for c in woord)


VERWIJZINGEN = re.compile(
    "(" + "|".join(_gespatieerd(w) for w in _VERWIJSWOORDEN) + r"|"
    + _gespatieerd("tekst") + r"\s*\d|"
    + _gespatieerd("regel") + r"s?\s*\d|"
    + _gespatieerd("zie") + r"\s+(de|het|een|figuur|bron|tabel))",
    re.IGNORECASE)

# Het vraagnummer in een opgavenbestand: het aantal punten in de kantlijn, dan
# het nummer, dan de vraag. Bijvoorbeeld "3p 1 Bewijs dat ...".
VRAAGKOP = re.compile(r"^[ \t]*(\d+)p[ \t]+(\d+)[ \t]+", re.MULTILINE)

# In het correctievoorschrift: "1 maximumscore 3".
#
# Waarom hier `\s*` tussen élke letter staat: de pdf-extractie legt spaties
# midden in woorden ("12 maximumsco re 3"). Deze kop is de grens tussen twee
# antwoorden, dus als hij één keer niet herkend wordt plakt het volgende
# antwoord aan het vorige vast. Zo kwam het er ook uit: een antwoord dat
# eindigde op "lever." en daarna gewoon doorging met de volgende vraag. Een
# gemiste grens is hier dus niet "één voorbeeld minder" maar "één voorbeeld
# fout", en dat is de duurdere fout.
ANTWOORDKOP = re.compile(
    r"^[ \t]*(\d+)[ \t]+m\s*a\s*x\s*i\s*m\s*u\s*m\s*s\s*c\s*o\s*r\s*e[ \t]*(\d+)",
    re.MULTILINE)

# Paginameubilair: de kopregel met de examencode, het paginanummer en de
# doorbladerpijl. Dit is de omlijsting van de pdf, niet het werk.
#
# De examencode komt met willekeurige spaties uit de pdf ("VW-0131- a-18-1-c",
# "GT-0233-a- 18-1-c"), dus tussen elk onderdeel mag witruimte staan. Zonder dat
# bleef 12,5% van de vragen met "lees verder ►►►" erin staan.
# De examencode heeft niet één vorm. In de data staan minstens deze drie:
#
#   VW-1025-a-24-1-o     niveau, vakcode, variant, jaar, tijdvak, soort
#   VW-0251-h-o          zonder jaar en tijdvak (oudere jaargangen)
#   VW-1023-a-18-2-c-A   met een aanvulling op het correctievoorschrift
#
# Vandaar een algemene vorm in plaats van drie losse patronen: twee
# hoofdletters, een nummer, en daarna één of meer korte segmenten. Die vorm
# komt in Nederlands proza niet voor, dus hij is veilig ruim.
_CODE = r"[A-Z]{2}\s*-\s*\d{3,4}(?:\s*-\s*[A-Za-z0-9]{1,2}\b)+"


def _los(woorden: str) -> str:
    """Een patroon dat de woorden ook vindt met spaties er middenin.

    "lees verder" komt uit de pdf als "lees ver der", "lees v erder" en
    "lees ve rder". Dat zijn drie van de acht varianten die 17-08-2026 in de
    data stonden nadat het patroon met één vaste spatie eroverheen was gegaan.
    Elke tussenruimte optioneel maken vangt ze alle acht.
    """
    return r"\s*".join(re.escape(c) for c in woorden if not c.isspace())


# De pijlen en blokjes die het CvTE als doorblader- en eindteken gebruikt. Een
# deel staat in de private use area van de pdf-fonts (), dus er is geen
# unicodenaam om op te filteren; het zijn gewoon de tekens die in de uitvoer
# staan.
_PIJL = r"[►▬■►▶]"

MEUBILAIR = [
    # De voettekst, waar hij ook staat: op een eigen regel of achter de laatste
    # zin geplakt.
    re.compile(rf"\s*{_CODE}\s*\d*(?:\s*/\s*\d+)?"
               rf"\s*(?:{_los('lees verder')})?\s*{_PIJL}*\s*$", re.MULTILINE),
    re.compile(rf"\s*{_los('lees verder')}\s*{_PIJL}*"),
    # Het slotblok van een correctievoorschrift.
    re.compile(rf"\s*{_los('einde')}\s*{_PIJL}*\s*$", re.MULTILINE | re.IGNORECASE),
    re.compile(r"^.*Accordeer deze gegevens.*Cito.*$", re.MULTILINE),
    re.compile(r"^\s*aanvulling op het correc\s*tievoorschrift.*$",
               re.MULTILINE | re.IGNORECASE),
    re.compile(r"^\s*Vraag\s+Antwoord\s+Scores\s*$", re.MULTILINE),
    re.compile(r"^\s*-\s*\d+\s*-\s*$", re.MULTILINE),
    # Wat er na het bovenstaande nog los overblijft.
    re.compile(rf"{_PIJL}+"),
]

# De aanwijzingen aan de corrector. Ze staan ná het antwoord, ze gaan over het
# nakijken en niet over de stof, en een model dat ze meeleert gaat ze
# meeschrijven ("Voor elke fout 1 scorepunt in mindering brengen").
CORRECTORNOOT = re.compile(
    r"\n\s*(?:Opmerking(?:en)?|Indien\b|Let op\b|Aan dit antwoord|"
    r"Voor (?:elke|elk|een) (?:fout|onvolledig|niet)|"
    r"Als de kandidaat|Bij dit antwoord|Er zijn geen scorepunten)",
    re.IGNORECASE)

# Het scorepunt dat het CvTE achter elk antwoordelement zet: een los cijfer aan
# het eind van de regel. Het hoort bij het beoordelingsmodel en niet bij het
# antwoord, en het is precies het soort losse getal waar een klein model op gaat
# hallucineren.
SCOREPUNT = re.compile(r"[ \t]+\d{1,2}[ \t]*$", re.MULTILINE)

# De volgende opgave begint. Alles daarna hoort niet meer bij dit antwoord.
VOLGENDE_OPGAVE = re.compile(r"\n\s*Opgave\s+\d+\b")


def _sessie() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "boterham-corpus/0.1 (open Nederlandse dataset)",
        "Accept": "text/html,application/pdf,*/*",
    })
    return s


# --------------------------------------------------------------------------
# Vinden welke documenten er zijn
# --------------------------------------------------------------------------

def documentpaginas(sess, throttle: Throttle, jaar: int, niveau: str) -> dict[str, str]:
    """Alle documentpagina's van dit jaar en niveau, met hun vakslug erbij.

    De sitemap helpt niet: die bevat 1.005 urls en geen enkele documentpagina.
    De weg die wel werkt loopt via /{jaar}/{niveau}/vakken, dan de vier
    categorieen, dan de vakpagina's, en daar staan de documentlinks op.
    """
    gevonden: dict[str, str] = {}
    r = haal_met_geduld(sess, f"{BASIS}/{jaar}/{niveau}/vakken", throttle)
    if r is None:
        return gevonden
    categorieen = set(re.findall(rf'href="(/{jaar}/{niveau}/vakken/[^"#]+)"', r.text))

    vakken: set[str] = set()
    for cat in sorted(categorieen):
        rc = haal_met_geduld(sess, BASIS + cat, throttle)
        if rc is None:
            continue
        vakken |= set(re.findall(
            rf'href="(/{jaar}/{niveau}/vakken/[^"#]+/[^"#]+)"', rc.text))

    for vak in sorted(vakken):
        slug = vak.rsplit("/", 1)[-1]
        if any(t in slug for t in TAALVAKKEN):
            continue
        rv = haal_met_geduld(sess, BASIS + vak, throttle)
        if rv is None:
            continue
        for doc in set(re.findall(
                rf'href="(/{jaar}/{niveau}/documenten/[^"#]+)"', rv.text)):
            gevonden[doc] = slug
    return gevonden


def soort_van(pad: str) -> str | None:
    """Opgaven, correctievoorschrift, of iets anders.

    De code aan het eind zegt het: -o is opgaven, -c is correctievoorschrift,
    -o-e en -c-a zijn errata en aanvullingen, en de rest (normeringstabellen,
    quickscans, examenprogramma's) heeft geen vragen in zich.
    """
    naam = pad.rsplit("/", 1)[-1]
    if re.search(r"-\d-o$", naam):
        return "opgaven"
    if re.search(r"-\d-c$", naam):
        return "correctievoorschrift"
    return None


def sleutel_van(pad: str) -> str | None:
    """De examencode zonder de o/c, zodat opgaven en voorschrift bij elkaar
    komen. "vw-1025-a-24-1-o" en "vw-1025-a-24-1-c" geven allebei
    "vw-1025-a-24-1"."""
    naam = pad.rsplit("/", 1)[-1]
    m = re.match(r"^(.*-\d)-[oc]$", naam)
    return m.group(1) if m else None


# --------------------------------------------------------------------------
# Van pdf naar tekst
# --------------------------------------------------------------------------

def pdf_tekst(ruw: bytes) -> str:
    from pypdf import PdfReader
    lezer = PdfReader(io.BytesIO(ruw))
    return "\n".join((p.extract_text() or "") for p in lezer.pages)


def strip_meubilair(tekst: str) -> str:
    """Haalt de omlijsting van de pdf weg en laat het werk staan.

    Het gaat uitsluitend om regels die het CvTE zelf niet als onderdeel van de
    opgave beschouwt: de kopregel met examencode en paginanummer, de
    doorbladerpijl, de kolomkop van het beoordelingsmodel.
    """
    for patroon in MEUBILAIR:
        tekst = patroon.sub("", tekst)
    return tekst


def herstel_pdf(tekst: str) -> tuple[str, int]:
    """Plakt de woorden terug die de pdf-extractie heeft opgebroken.

    Waarom dit mag terwijl de licentie hergebruik "zonder enige wijziging"
    eist: die spaties staan niet in het werk. Ze zijn door `pypdf` toegevoegd
    doordat het letters op x-positie sorteert en bij elk gaatje in de zetting
    een spatie invoegt. "monopolistische conc urrentie" is niet wat het CvTE
    heeft gepubliceerd; "monopolistische concurrentie" wel. Dit is dus een
    reparatie van onze extractie en geen wijziging van het werk, en dat
    onderscheid is de reden dat de reparatie op één plek staat, geteld wordt en
    op een woordenlijst leunt in plaats van op een regelset.

    Het onderscheid is niet gratis: waar de lijst het mis heeft, veranderen we
    de tekst wél. Daarom is de regel streng (zie `lexicon.herstel_spaties`) en
    wordt het aantal reparaties per bestand gerapporteerd.
    """
    return herstel_spaties(tekst)


def ruis_score(tekst: str) -> float:
    """Hoe verminkt is deze tekst door de pdf-extractie?

    Formules komen er als losse letters uit: "5() 3f xx x x". Gewoon Nederlands
    proza heeft weinig woorden van één letter; verminkte wiskunde heeft er
    bijna niets anders. Dit meet dat, in plaats van hele vakken te weigeren op
    een vermoeden.
    """
    woorden = re.findall(r"[A-Za-zÀ-ÿ]+", tekst)
    if len(woorden) < 8:
        return 1.0
    enkel = sum(1 for w in woorden if len(w) == 1)
    return enkel / len(woorden)


# Een formule die de extractie niet heeft overleefd, herkenbaar aan de vorm en
# niet aan losse letters. `ruis_score` telt woorden van één letter en mist
# daarmee precies de gevallen die eruit sprongen:
#
#     "( 13,6 1 21e t AA −−=, dus) 13,6 1 21e t−−=  1"
#     "Q = 0,03768 · (480 - t)^1,85" kwam eruit als "Qt=⋅ −"
#
# Daar staat geen enkele losse letter in en toch is er geen wiskunde meer over.
# Wat wél opvalt is de operatorsoep: rekentekens die op elkaar staan, een
# gelijkteken zonder iets erachter, en unicode-wiskundetekens die in gewone
# tekst niet voorkomen.
_OPERATORSOEP = re.compile(r"[=+\-−·⋅×÷^_]{2,}|=\s*[,.;)\s]|[⋅−∑∫√≈≤≥±]")
_LOSSE_HAAK = re.compile(r"\(\s*\)|\(\s*[,;]")


def formule_kapot(tekst: str, drempel: float = 0.008) -> bool:
    """True als deze tekst een verminkte formule bevat.

    De drempel is een dichtheid per teken en geen absoluut aantal, want een
    lange vraag mag best één keer een maal-teken bevatten. Gemeten op onze
    5.845 vragen van 17-08-2026: hierboven zitten vrijwel alleen de exacte
    vakken waar de formule onleesbaar uit de pdf komt.
    """
    if not tekst:
        return False
    treffers = len(_OPERATORSOEP.findall(tekst)) + len(_LOSSE_HAAK.findall(tekst))
    return treffers / len(tekst) > drempel


def splits_vragen(tekst: str) -> list[tuple[int, int, str]]:
    """(nummer, punten, vraagtekst) per vraag uit een opgavenbestand.

    De opmaak van een examen zit zo in elkaar: eerst de inleiding, dan in de
    kantlijn het puntenaantal en het vraagnummer, dan de vraagzin. De
    tekstextractie levert dat achter elkaar op, en dan hoort de tekst ná een
    vraagzin dus bij de vólgende vraag en niet bij deze.

    De eerste versie plakte die staart aan de verkeerde vraag. Zichtbaar in de
    steekproef: vraag 24 van economie 2024 eindigde met de inleiding over het
    eigen risico, en die hoort bij vraag 25. Nu wordt elk segment gesplitst in
    de vraagzin (tot de eerste witregel) en de staart, en die staart wordt de
    inleiding van de volgende vraag. Daarmee staat de vraag weer in de volgorde
    waarin een leerling hem leest.
    """
    koppen = list(VRAAGKOP.finditer(tekst))
    if not koppen:
        return []

    segmenten = []
    for i, m in enumerate(koppen):
        eind = koppen[i + 1].start() if i + 1 < len(koppen) else len(tekst)
        segmenten.append((int(m.group(2)), int(m.group(1)),
                          tekst[m.end():eind]))

    uit = []
    inleiding = ""          # de eerste vraag krijgt geen inleiding mee: alles
                            # ervoor is het voorblad met de examenvoorschriften
    for nr, punten, segment in segmenten:
        stukken = re.split(r"\n\s*\n", segment.strip(), maxsplit=1)
        vraagzin = stukken[0].strip()
        staart = stukken[1].strip() if len(stukken) > 1 else ""

        # Een vraagzin van niets is meestal een verkeerd geraden witregel. Dan
        # liever de alinea erachter erbij dan een vraag van vier woorden.
        if len(vraagzin) < 40 and staart:
            extra = re.split(r"\n\s*\n", staart, maxsplit=1)
            vraagzin = (vraagzin + "\n" + extra[0]).strip()
            staart = extra[1].strip() if len(extra) > 1 else ""

        volledig = f"{inleiding}\n\n{vraagzin}".strip() if inleiding else vraagzin
        uit.append((nr, punten, volledig))
        inleiding = staart
    return uit


def snoei_antwoord(antwoord: str) -> str:
    """Haalt van het antwoord af wat er niet bij hoort.

    Drie dingen, in deze volgorde, en alle drie gevonden in de steekproef
    van 17-08-2026:

      1. de aanwijzingen aan de corrector ("Opmerking: voor elke fout 1
         scorepunt in mindering brengen"). Dat gaat over het nakijken;
      2. de kop van de volgende opgave, die de pdf achter het laatste antwoord
         van de vorige opgave plakt;
      3. de scorepunten in de kantlijn: een los cijfer aan het regeleinde.

    Punt 3 is de twijfelachtigste van de drie en het is een keuze. Ze horen bij
    het beoordelingsmodel en niet bij het antwoord, en een los "1" aan het eind
    van een zin is voor een taalmodel een uitnodiging om overal getallen achter
    te zetten. Wat ermee verdwijnt is de puntenverdeling per antwoordelement,
    en die staat nog wel in de meta (`maximumscore`).
    """
    m = CORRECTORNOOT.search(antwoord)
    if m:
        antwoord = antwoord[:m.start()]
    m = VOLGENDE_OPGAVE.search(antwoord)
    if m:
        antwoord = antwoord[:m.start()]
    antwoord = SCOREPUNT.sub("", antwoord)
    return antwoord.strip()


# De aanloop waarmee een correctievoorschrift het antwoord inleidt. Het is een
# aanwijzing aan de nakijker en geen antwoord op de vraag:
#
#   "Uit het antwoord moet blijken dat de kribben verlaagd zijn."
#   "Voorbeeld van een juist antwoord is: oligopolie, want ..."
#
# Gemeten 17-08-2026: 69,8% van onze 5.845 antwoorden begint zo. Dat is te veel
# om weg te gooien en te veel om te laten staan: een model dat hierop traint
# antwoordt straks op élke vraag met "Uit het antwoord moet blijken dat ...".
# Het is de vorm die fout is, niet de inhoud, dus de vorm gaat eraf.
AANLOOP = re.compile(
    r"^\s*(?:[-•‣●−]\s*)?"
    r"(?:uit (?:het|de) (?:antwoord|uitleg|beschrijving|berekening|toelichting"
    r"|redenering|verklaring)(?:\s+van\s+de\s+kandidaat)?\s+moet\s+blijken\s+dat"
    r"|(?:een\s+)?voorbeeld(?:en)?\s+van\s+(?:een|de)\s+juist[e]?\s+"
    r"(?:antwoord|uitleg|beschrijving|berekening|toelichting|redenering|"
    r"verklaring)(?:en)?\s*(?:is|zijn)?\s*:?"
    r"|(?:een\s+)?juist(?:e)?\s+(?:antwoord|uitleg|beschrijving|berekening|"
    r"toelichting|redenering|verklaring)(?:en)?\s*(?:is|zijn)\s*:?"
    r"|de\s+kern\s+van\s+(?:een|het)\s+(?:juist|goed)[e]?\s+antwoord\s*:?"
    r"|het\s+antwoord\s+moet\s+(?:de\s+volgende|bevatten)[^:.]*:?"
    r"|(?:een\s+)?juiste\s+(?:redenen|oorzaken|antwoorden|voorbeelden)\s+"
    r"(?:zijn|is)\s*:?"
    r")\s*[:,]?\s*", re.IGNORECASE)


def ontfrommel_antwoord(antwoord: str) -> str:
    """Het antwoord zonder de aanwijzing aan de nakijker eromheen.

    Dit staat náást het letterlijke antwoord en niet in plaats daarvan. De
    licentie van examenblad.nl eist hergebruik "zonder enige wijziging", en dit
    ís een wijziging: hier wordt tekst van het CvTE herschreven. Daarom gaat de
    letterlijke versie mee in `meta.antwoord` en in de documenttekst, en is dit
    een apart veld dat wij zelf hebben afgeleid en dat als zodanig in de
    datasheet hoort.

    Alleen de aanloop van de eerste regel gaat eraf, plus de aanloop per
    opsommingspunt. Wat erna komt blijft woord voor woord staan.
    """
    regels = []
    for regel in antwoord.split("\n"):
        nieuw = AANLOOP.sub("", regel, count=1)
        # Een regel die alleen uit de aanloop bestond ("Juiste redenen zijn:")
        # verdwijnt; een regel met inhoud erachter houdt die inhoud.
        if nieuw.strip() or not regel.strip():
            regels.append(nieuw if nieuw.strip() else regel)
    uit = "\n".join(regels).strip()
    # Een opsomming van één punt heeft het opsommingsteken niet nodig.
    if uit.count("\n") == 0:
        uit = re.sub(r"^[-•‣●−]\s*", "", uit)
    return uit or antwoord.strip()


def splits_antwoorden(tekst: str) -> dict[int, tuple[int, str]]:
    """{nummer: (maximumscore, antwoord)} uit een correctievoorschrift."""
    koppen = list(ANTWOORDKOP.finditer(tekst))
    uit: dict[int, tuple[int, str]] = {}
    for i, m in enumerate(koppen):
        eind = koppen[i + 1].start() if i + 1 < len(koppen) else len(tekst)
        nr = int(m.group(1))
        if nr in uit:      # het voorschrift noemt sommige nummers twee keer
            continue
        uit[nr] = (int(m.group(2)), snoei_antwoord(tekst[m.end():eind]))
    return uit


def bruikbaar(vraag: str, antwoord: str, max_ruis: float = 0.30) -> str | None:
    """None als de vraag mee mag, anders de reden waarom niet."""
    if len(vraag) < 40:
        return "te kort"
    if len(vraag) > 4000:
        return "te lang"
    if VERWIJZINGEN.search(vraag) or VERWIJZINGEN.search(antwoord):
        return "verwijst naar bron of figuur"
    if ruis_score(vraag) > max_ruis or ruis_score(antwoord) > max_ruis:
        return "verminkte formules"
    if formule_kapot(vraag) or formule_kapot(antwoord):
        return "verminkte formules"
    if not antwoord.strip():
        return "geen antwoord"
    return None


# --------------------------------------------------------------------------
# Ophalen
# --------------------------------------------------------------------------

def haal_op(jaren=None, niveaus=None, max_ruis: float = 0.30,
            start_rps: float = 2.0) -> Path:
    jaren = jaren or JAREN
    niveaus = niveaus or NIVEAUS
    sess = _sessie()
    throttle = Throttle(start_rps=start_rps, max_rps=6.0, bron="examens")
    ledger = Ledger("examens")
    uit_pad = CORPUS_DIR / "examens.jsonl.gz"

    prog = Progress("examens", every=3.0)
    buffer: list[Document] = []
    weg = Counter()
    per_vak = Counter()
    gepaard = 0
    hersteld = 0

    print(f"Examenblad: {len(jaren)} jaargangen x {len(niveaus)} niveaus")
    print(f"  taalvakken overgeslagen: {', '.join(TAALVAKKEN[:6])}, ...")

    for jaar in jaren:
        for niveau in niveaus:
            paginas = documentpaginas(sess, throttle, jaar, niveau)
            if not paginas:
                continue

            # Opgaven en correctievoorschrift horen bij elkaar; zonder het paar
            # heb je een vraag zonder antwoord en dat is voor ons niets waard.
            paren: dict[str, dict] = defaultdict(dict)
            for pad, vak in paginas.items():
                soort = soort_van(pad)
                sleutel = sleutel_van(pad)
                if soort and sleutel:
                    paren[sleutel][soort] = pad
                    paren[sleutel]["vak"] = vak

            for sleutel, deel in sorted(paren.items()):
                if "opgaven" not in deel or "correctievoorschrift" not in deel:
                    weg["geen compleet paar"] += 1
                    continue
                if sleutel in ledger:
                    # Tellen en niet stilzwijgend overslaan. Zonder deze regel
                    # meldde een run waarin álles al binnen was precies
                    # hetzelfde als een run waarin de bron kapot was: "0
                    # vraag-antwoordparen" met daarnaast alleen de 115
                    # eenzijdige documenten als reden. Dat heeft op 18-08-2026
                    # een avond gekost aan het zoeken naar een fout die er niet
                    # was.
                    weg["al binnen (ledger)"] += 1
                    continue

                teksten = {}
                for soort in ("opgaven", "correctievoorschrift"):
                    r = haal_met_geduld(sess, BASIS + deel[soort], throttle)
                    if r is None:
                        break
                    try:
                        ruw = strip_meubilair(pdf_tekst(r.content))
                        teksten[soort], n_hersteld = herstel_pdf(ruw)
                        hersteld += n_hersteld
                    except Exception:
                        break
                if len(teksten) != 2:
                    weg["pdf onleesbaar"] += 1
                    ledger.add(sleutel)
                    continue

                vragen = splits_vragen(teksten["opgaven"])
                antwoorden = splits_antwoorden(teksten["correctievoorschrift"])
                vak = deel["vak"]

                for nr, punten, vraag in vragen:
                    if nr not in antwoorden:
                        weg["geen antwoord in voorschrift"] += 1
                        continue
                    score, antwoord = antwoorden[nr]
                    reden = bruikbaar(vraag, antwoord, max_ruis)
                    if reden:
                        weg[reden] += 1
                        continue

                    doc = Document(
                        id=f"examen:{sleutel}:{nr}",
                        # Ongewijzigd, met de vraag en het officiele antwoord
                        # onder elkaar. De labels eromheen zijn van ons, de
                        # tekst ertussen is van het CvTE.
                        text=f"Vraag {nr} ({punten} punten)\n{vraag}\n\n"
                             f"Antwoord (maximumscore {score})\n{antwoord}",
                        source="examens",
                        license=LICENTIE,
                        url=BASIS + deel["opgaven"],
                        date=str(jaar),
                        meta={"jaar": jaar, "niveau": niveau, "vak": vak,
                              "examencode": sleutel, "vraagnummer": nr,
                              "punten": punten, "maximumscore": score,
                              "vraag": vraag, "antwoord": antwoord,
                              # Van ons, niet van het CvTE: hetzelfde antwoord
                              # zonder "Uit het antwoord moet blijken dat".
                              # Zie ontfrommel_antwoord() voor waarom dat een
                              # apart veld is en geen vervanging.
                              "antwoord_kaal": ontfrommel_antwoord(antwoord),
                              "bronvermelding": "College voor Toetsen en Examens, "
                                                "Staat der Nederlanden, via examenblad.nl"},
                    )
                    buffer.append(doc)
                    per_vak[vak] += 1
                    gepaard += 1
                    prog.update(1, len(doc.text.encode("utf-8")))

                ledger.add(sleutel)
                if len(buffer) >= 300:
                    write_jsonl(uit_pad, buffer, append=True)
                    buffer.clear()
                    ledger.flush()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    ledger.close()
    prog.done()
    tempo_bewaren("examens", throttle.rps, throttle.n_ok, throttle.n_429)

    print(f"\n  {gepaard:,} vraag-antwoordparen in {uit_pad}")
    if weg:
        print(f"\n  weggegooid ({sum(weg.values()):,}):")
        for reden, n in weg.most_common():
            print(f"    {reden:<32}{n:>7,}")
    print(f"\n  per vak ({len(per_vak)} vakken):")
    for vak, n in per_vak.most_common(25):
        print(f"    {vak:<44}{n:>6,}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    blijf_wakker("boterham-examens")
    p = argparse.ArgumentParser(description="Centrale examens van examenblad.nl")
    p.add_argument("--jaren", type=int, nargs="*", default=None)
    p.add_argument("--niveaus", nargs="*", default=None)
    p.add_argument("--max-ruis", type=float, default=0.30,
                   help="aandeel woorden van een letter waarboven de tekst als "
                        "verminkt geldt")
    p.add_argument("--rps", type=float, default=2.0)
    a = p.parse_args()
    haal_op(jaren=a.jaren, niveaus=a.niveaus, max_ruis=a.max_ruis, start_rps=a.rps)
