"""Echte vragen van mensen, met de antwoorden die er echt op gegeven zijn.

Aanleiding, gemeten op 18-08-2026. `sft-v2-alles` antwoordde op "Wie was
Mozart?" met de projectbeschrijving, op "HAHAHAJHJHDUIH" met een
grammaticacorrectie en op "2+2" met 3. Dat is geen toeval en ook geen gebrek
aan parameters. Het is wat er in de trainingsdata staat: van alle prompts
zónder meegeleverde tekst was 52% een som, 37% een grammaticavraag, 9%
meerkeuze en 2,6% een van 99 handgeschreven feiten. Er was **geen enkel**
voorbeeld van een kale vraag waarop het goede antwoord "dat weet ik niet" is.
Een model dat alleen die vier dingen kent, moet elke andere vraag in een van
die vier duwen, en dat doet het dan ook.

Deze module vult dat gat met materiaal dat we al hebben. Kamervragen zijn
letterlijk vraag-antwoordparen: een Kamerlid stelt een vraag in gewoon
Nederlands, een minister geeft antwoord, en beide staan in hetzelfde document.
Publiek domein op grond van artikel 11 Auteurswet, door mensen geschreven, over
elk denkbaar onderwerp, en met 36.574 documenten in het corpus.

Er komen drie soorten voorbeelden uit, en het onderscheid ertussen is de hele
les die het model moet leren:

  openvraag    de vraag, mét een tekst waar het antwoord in staat -> antwoorden
  onthouding   dezelfde vraag, mét een tekst van een ander onderwerp -> zwijgen
  geenkennis   dezelfde vraag, zónder enige tekst -> zwijgen, en om een bron vragen

De eerste twee vormen een paar met precies één verschil, net als bij de
bestaande onthoudingsdata en om dezelfde reden: dan kan het model het niet
goed krijgen door naar de vraag te kijken, alleen door naar de tekst te kijken.
De derde is nieuw en is het antwoord op de kapotte generaties hierboven.

Wat dit expliciet niet doet is een model gebruiken om vragen te verzinnen. De
vragen zijn gesteld door Kamerleden en de antwoorden zijn gegeven door
bewindspersonen. Er komt geen enkel woord uit een taalmodel, en dat is precies
het verschil tussen dit en de synthetische pijplijnen waar de projectdoelen tegen
waarschuwt.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.common import read_jsonl                      # noqa: E402
from src.prompt import _vormen, dialoog, qa_variant, prompt as chatprompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
UIT_DIR = ROOT / "data" / "instructie"

GEEN_KENNIS = _vormen("geen-kennis")
AANHEF = _vormen("aanhef")

# --------------------------------------------------------------------------
# Ontleden
# --------------------------------------------------------------------------
#
# Kamervragen komen in twee opmaken voor, en allebei moeten ze mee. In de oudste
# staan eerst alle vragen en daarna, onder het kopje "Antwoord", alle
# antwoorden, allebei genummerd. In de nieuwere staan ze om en om: "Vraag 1",
# "Antwoord 1", "Vraag 2". Gemeten over drie shards: de tweede opmaak is 62%
# van de documenten, dus hem overslaan zou tweederde van deze bron weggooien.

_INTERLEAVED = re.compile(
    r"(?:^|\n)\s*Vraag\s+(\d{1,2})\b[\.\):]?\s*(.+?)"
    r"(?:^|\n)\s*Antwoord\s+\1\b[\.\):]?\s*(.+?)"
    r"(?=(?:^|\n)\s*(?:Vraag\s+\d|Toelichting|Mededeling)|\Z)",
    re.DOTALL | re.MULTILINE)

_SPLITS = re.compile(
    r"\n\s*Antwoord\s*\n|"
    r"\n\s*Antwoord(?:en)? van (?:de )?(?:minister|staatssecretaris|ministers)",
    re.IGNORECASE)

# Een genummerd blok begint aan het begin van een regel met een cijfer en gaat
# door tot het volgende. De hoofdletter-eis erachter houdt jaartallen en
# bedragen buiten de deur: "1 Uitgaande van" is een vraag, "2010 Z02748" niet.
_NUMMER = re.compile(r"(?:(?<=\n)|(?<=\A))\s*(\d{1,2})[\.\)]?\s+(?=[A-ZÀ-ÖØ-Þ«\"'(])")

# Vragen die over de procedure gaan in plaats van over de inhoud. Ze zijn
# talrijk, het antwoord is altijd "Ja", en ze leren een model alleen dat "Ja"
# vaak goed is.
_PROCEDUREEL = re.compile(
    r"deze vragen.{0,40}beantwoorden|"
    r"binnen de gebruikelijke termijn|"
    r"vragen (?:een voor een|afzonderlijk) te beantwoorden|"
    r"kunt u de vragen.{0,30}beantwoorden", re.IGNORECASE)


def _blokken(tekst: str) -> dict[int, str]:
    uit: dict[int, str] = {}
    treffers = list(_NUMMER.finditer(tekst))
    for i, m in enumerate(treffers):
        nr = int(m.group(1))
        eind = treffers[i + 1].start() if i + 1 < len(treffers) else len(tekst)
        stuk = " ".join(tekst[m.end():eind].split())
        if stuk and nr not in uit:
            uit[nr] = stuk
    return uit


def paren_uit(doc: dict) -> list[tuple[str, str]]:
    """De (vraag, antwoord)-paren uit één kamervragendocument."""
    tekst = doc.get("text") or ""

    treffers = _INTERLEAVED.findall(tekst)
    if treffers:
        return [(" ".join(v.split()), " ".join(a.split()))
                for _, v, a in treffers]

    deel = _SPLITS.split(tekst, maxsplit=1)
    if len(deel) < 2:
        return []
    vragen, antwoorden = _blokken(deel[0]), _blokken(deel[1])
    return [(vragen[nr], antwoorden[nr])
            for nr in sorted(set(vragen) & set(antwoorden))]


# --------------------------------------------------------------------------
# Andere bronnen met kant-en-klare paren
# --------------------------------------------------------------------------
#
# Tot 19-08-2026 keek deze module alleen naar `kamervragen`. Gevolg: elke open
# vraag in de finetuningset ging over een onderwerp waar een Kamerlid vragen
# over stelt, en dat is een smal deel van waar iemand een model iets over
# vraagt. Twee bronnen die er al lagen hebben hun vraag en antwoord gewoon in
# `meta` staan en hoefden alleen aangesloten te worden:
#
#   rijksoverheid  1.862 vraag-en-antwoordpagina's, CC0. Uitleg in gewone taal
#                  over regelingen, geschreven vóór een burger die het vraagt.
#                  Precies het register van een gebruiker.
#   examens        5.845 vragen met het correctievoorschrift erbij. Schooltaal,
#                  over vakinhoud in plaats van beleid, en met een antwoord dat
#                  door het CvTE is vastgesteld.
#
# Wat er bij de examens niet uit mag: het antwoordmodel is geen antwoord. "Juiste
# antwoorden zijn:" gevolgd door drie streepjes is een scoringsinstructie voor
# een corrector, en een model dat dat naspreekt geeft geen antwoord maar een
# nakijkblad. Die worden hieronder eruit gefilterd.


def _paren_rijksoverheid(doc: dict) -> list[tuple[str, str]]:
    m = doc.get("meta") or {}
    if m.get("soort") != "vraag-en-antwoord":
        return []
    v, a = (m.get("vraag") or "").strip(), (m.get("antwoord") or "").strip()
    if not (v and a):
        return []
    # Een rijksoverheidspagina beantwoordt de vraag in de eerste alinea en gaat
    # daarna over op uitzonderingen, links en verwante regelingen. De hele
    # pagina als antwoord nemen kost drie keer zoveel tokens als een extractief
    # voorbeeld en leert het model uitweiden. Gemeten op de eerste run: van de
    # 195 pagina's haalden er 3 de lengtegrens van `bruikbaar`, de rest was te
    # lang. Met alleen de eerste alinea halen ze hem vrijwel allemaal.
    eerste = a.split(2 * chr(10))[0].strip()
    if len(eerste) >= 80:
        a = eerste
    return [(v, a)]


# Waarom er van de 5.845 examenvragen maar een handvol bruikbaar is
# ------------------------------------------------------------------
# Het antwoord bij een examenvraag komt uit het correctievoorschrift, en dat is
# geen antwoord maar een scoringsinstructie voor een corrector:
#
#   "Uit het antwoord moet blijken dat veranderde eiwitten niet herkend worden"
#   "Juiste antwoorden zijn: - komt uit centrumlanden  1"
#   "naam van de wet: het Kinderwetje (van Van Houten)  1"
#
# Een model dat hierop traint antwoordt met "Uit het antwoord moet blijken
# dat...", en dat is precies de vorm die we niet willen. Het omzetten naar een
# echt antwoord vraagt herschrijven, en dat mag hier twee keer niet: de licentie
# van het CvTE staat hergebruik toe "zonder enige wijziging", en het projectdoel
# verbiedt tekst die uit een model komt.
#
# Wat overblijft is het deel waar het voorschrift toevallig wél een lopend
# antwoord is. Gemeten op 19-08-2026 over 3.075 vragen: 22 daarvan. Dat is de
# eerlijke opbrengst van deze bron voor deze taak, en de rest blijft gewoon in
# de dataset staan waar hij thuishoort.
_ANTWOORDMODEL = re.compile(
    r"^\s*(?:juiste antwoorden? (?:zijn|is)|voorbeeld(?:en)? van (?:een )?juist"
    r"|de juiste antwoord|maximumscore|indien|per juist|antwoordmodel"
    r"|zie het antwoordmodel|opmerking|uit (?:het|de) (?:antwoord|uitleg|"
    r"berekening|tekening|toelichting)\s+moet\s+blijken"
    r"|uit de uitleg moet blijk|de uitleg moet|het antwoord moet)",
    re.IGNORECASE)

# Een regel die met een opsommingsteken of een scorepunt begint hoort bij een
# scoringslijst. Op het aantal regelovergangen filteren kon niet: de tekst komt
# uit een pdf en breekt middenin een zin af, dus 2.978 van de 3.075 vragen
# vielen af op iets wat gewoon doorlopend proza was.
_SCORINGSREGEL = re.compile(
    r"(?:^|\n)\s*(?:[-\u2212\u2022\uf02d\u00b7]|\d+\s*punt)", re.IGNORECASE)


def _paren_examens(doc: dict) -> list[tuple[str, str]]:
    m = doc.get("meta") or {}
    v, a = (m.get("vraag") or "").strip(), (m.get("antwoord") or "").strip()
    if not (v and a):
        return []
    if _ANTWOORDMODEL.match(a) or _SCORINGSREGEL.search(a):
        return []
    return [(v, a)]


# `examens` stond hier ook, en is er op 14-09-2026 uitgehaald. In de steekproef
# kwamen examenvragen alleen voor als `geenkennis` ("Welke
# verbrandingsvoorwaarde kan worden weggenomen met een blusdeken?" -> "Dat
# staat me niet bij") en als onthouding, en allebei met de pdf-spatiëring erin
# ("m oeten", "kroonbl aderen"). Een examenvraag is schoolkennis die het model
# juist wél moet kunnen, dus hem als weet-niet-voorbeeld gebruiken leert het
# omgekeerde. `_paren_examens` blijft staan voor wie er een antwoordtaak van
# wil maken.
_PAREN_UIT = {
    "kamervragen":   paren_uit,
    "rijksoverheid": _paren_rijksoverheid,
}


# Vraagwoorden en gebiedende wijzen waarmee een opgave kan beginnen. Een
# examenvraag is bijna nooit een vraagzin: "Geef aan waarin ...", "Bereken de
# ...", "Leg uit waarom ...". De vraagteken-eis in `bruikbaar` is op
# kamervragen afgesteld en wees op de eerste run 628 van de 632
# examendocumenten af.
_OPGAVE_OPENING = re.compile(
    r"^\s*(?:geef|bereken|leg\s+uit|noem|beschrijf|verklaar|bepaal|toon\s+aan"
    r"|laat\s+zien|beargumenteer|benoem|vergelijk|teken|schrijf|bespreek"
    r"|welke|welk|wat|wie|waarom|waar|wanneer|hoe|hoeveel)", re.IGNORECASE)


def bruikbaar(vraag: str, antwoord: str, min_v: int = 25, max_v: int = 400,
              min_a: int = 3, max_a: int = 600) -> bool:
    """Houdt een paar tegen dat niets leert.

    De bovengrens op het antwoord is geen kwaliteitsoordeel maar een
    budgetkeuze: de mediaan is 503 tekens en p90 is 1.482, en een doel van
    1.482 tekens kost in de finetuning net zoveel als tien extractieve
    voorbeelden. Afkappen op een zinsgrens zou erger zijn dan weglaten, want
    dan leert het model dat een antwoord halverwege mag ophouden.
    """
    if not (min_v <= len(vraag) <= max_v and min_a <= len(antwoord) <= max_a):
        return False
    if _PROCEDUREEL.search(vraag):
        return False
    # Een vraag zonder vraagteken is meestal een afgebroken stuk tekst. Tenzij
    # hij als opgave begint: "Bereken de gemiddelde snelheid." is een volledige
    # vraag zonder vraagteken, en dat is de normale vorm op een examen.
    if "?" not in vraag and not _OPGAVE_OPENING.match(vraag):
        return False
    # Verwijzingen naar iets buiten het document ("zie mijn brief van...") zijn
    # niet te beantwoorden uit de context die wij meegeven.
    if antwoord.lower().startswith(("zie antwoord", "zie het antwoord",
                                    "zie mijn antwoord", "zie de antwoorden")):
        return False
    if _KRUISVERWIJZING.search(antwoord):
        return False
    # Een kaal "Ja." of "Nee." is geen leerbaar doel. Gemeten 06-09-2026 op de
    # 40.000 openvragen: 2.297 (5,7%) hadden dit als antwoord. De context van
    # een openvraag bestaat uit de antwoorden van hetzelfde document, dus daar
    # staan er meestal nog een paar in — het model kan niet zien welke bij deze
    # vraag hoort, en wat het wél leert is dat "Ja." vaak goed is. Precies de
    # reden waarom `_PROCEDUREEL` er al staat, alleen ving die alleen de
    # procedurele vragen en niet de inhoudelijke met een kaal antwoord.
    #
    # Een bevestigend antwoord mét onderbouwing ("Ja, ik ben hiermee bekend, en
    # ...") blijft gewoon staan; het gaat om het antwoord dat verder niets zegt.
    if _KAAL_ANTWOORD.match(antwoord.strip()):
        return False
    # Placeholders horen in de context thuis en niet in het doel. Een model dat
    # hierop traint schrijft "[NAAM]" op als het een naam nodig heeft, en dat is
    # geen ontbrekende naam maar een verzonnen token. 596 van de 40.000
    # openvragen hadden er een.
    if _PLACEHOLDER.search(antwoord):
        return False
    return True


# Antwoorden die uit niets anders bestaan dan een bevestiging of ontkenning.
_KAAL_ANTWOORD = re.compile(
    r"^(?:ja|nee|neen|jawel|zeker|klopt|dat klopt|inderdaad|akkoord)[.!]?$",
    re.IGNORECASE)

# De placeholders die `src/data/pii.py` achterlaat.
_PLACEHOLDER = re.compile(
    r"\[(?:NAAM|POSTCODE|EMAIL|TELEFOON|BSN|IBAN|ADRES|KENTEKEN|"
    r"BETAALKAART|GEBOORTEDATUM)\]")


# Een antwoord dat naar een genummerde vraag verwijst die wij niet meesturen.
# In een Kamerstuk staat een reeks van twintig vragen met twintig antwoorden en
# verwijzen die naar elkaar; wij knippen er één paar uit, en dan wijst
# "Zie hiervoor het antwoord op de vragen 1 tot en met 3." naar niets.
#
# Dit stond als een `startswith` op vier vaste openingen en ving dus alleen de
# verwijzing die vooraan stond. Gemeten 20-08-2026 op de gebouwde set:
# 28,7% van `meerdelig` en 13,1% van `openvraag` had er alsnog een, meestal
# als laatste zin. Dat is niet alleen onleerbaar, het is precies het gedrag dat
# dit project uit het model wil houden: met stelligheid verwijzen naar iets dat
# er niet is. Een model leert hier dat een antwoord mag eindigen op een
# verzonnen bronvermelding.
_KRUISVERWIJZING = re.compile(
    r"\bzie\s+(?:ook\s+|hiervoor\s+|verder\s+|tevens\s+)?"
    r"(?:het\s+|de\s+|mijn\s+)?antwoord(?:en)?\b"
    r"|\bantwoord(?:en)?\s+(?:op\s+)?(?:de\s+)?vra(?:ag|gen)\b"
    r"|\bvra(?:ag|gen)\s+\d+\b"
    r"|\bantwoord(?:en)?\s+\d+\b",
    re.IGNORECASE)



# --------------------------------------------------------------------------
# De redenering
# --------------------------------------------------------------------------
#
# Ook hier geldt: de denkstap mag geen feit noemen dat de generator niet kan
# controleren. Wat hij wel weet is waar de vraag over gaat (de inhoudswoorden
# eruit) en of het antwoord in de meegeleverde tekst staat. Daar zijn deze
# vormen op gebouwd. De helft van de voorbeelden krijgt er geen, zodat het
# denkblok geen aanwijzing wordt voor de taak.

_DENK_OPEN = [
    "De vraag gaat over {kern}. Ik zoek in de tekst het stuk dat daarover gaat.",
    "Even zoeken waar {kern} staat en wat er precies over gezegd wordt.",
    "Ik lees de tekst door op {kern} en pak dat antwoord eruit.",
    "Onderwerp van de vraag: {kern}. Dat staat in de tekst, dus ik geef dat.",
    "Ik loop de tekst na en zoek het antwoord over {kern}.",
]

_DENK_VREEMD = [
    "De vraag gaat over {kern}. In deze tekst staat daar niets over.",
    "Ik zoek naar {kern} en kom het in deze tekst niet tegen.",
    "Deze tekst gaat over iets anders; over {kern} staat er niets.",
    "Ik lees de tekst door op {kern} en vind niets dat de vraag beantwoordt.",
    "Over {kern} zegt deze tekst niets, dus ik kan het antwoord niet geven.",
]

# Deze twee taken hebben geen context om naar te verwijzen, dus de denkstap kan
# geen inhoud bevatten en bestaat uit vaste zinnen. Dat is precies waarom ze in
# twee helften uiteen zijn getrokken.
#
# Rekenwerk, en het is de reden voor deze vorm: vijf vaste zinnen over 30.000
# `geenkennis`-voorbeelden waarvan de helft een denkblok krijgt, is 3.000 keer
# dezelfde zin. Een model van 100M parameters leert die woordelijk, en dan is
# het denkblok geen redenering meer maar een reflex die vóór het antwoord wordt
# uitgespuugd. Erger nog: het is dan een reflex die aan het *antwoord*
# vastzit ("dat weet ik niet"), en dat is precies de koppeling die we niet
# willen, want dan gaat het model denken dat denken hetzelfde is als weigeren.
#
# Twaalf maal twaalf is 144 combinaties, dus ongeveer honderd herhalingen per
# combinatie. Dat is dezelfde orde als bij de andere taken, waar de variatie uit
# de ingevulde inhoud komt.
_DENK_GEENKENNIS_VASTSTELLING = [
    "Er zit geen tekst bij deze vraag",
    "Hier is geen bron bij gegeven",
    "Ik heb hier niets bij gekregen om op te varen",
    "Er staat geen document bij deze vraag",
    "Deze vraag komt zonder tekst",
    "Ik krijg hier geen materiaal bij",
    "Er is niets meegestuurd om in te kijken",
    "Bij deze vraag zit geen bron",
    "Ik zie hier geen tekst om op terug te vallen",
    "Er hoort geen document bij deze vraag",
    "Deze vraag staat op zichzelf, zonder tekst",
    "Er is hier niets bijgeleverd",
]

_DENK_GEENKENNIS_GEVOLG = [
    "en ik weet dit niet uit mijn hoofd.",
    "en dit zou ik moeten opzoeken.",
    "dus gokken zou een verzinsel opleveren.",
    "dus ik kan het niet nakijken.",
    "en zonder bron ga ik niets beweren.",
    "dus ik zeg eerlijk dat ik het niet weet.",
    "en uit mijn hoofd ken ik dit niet.",
    "dus ik heb geen manier om dit te controleren.",
    "en iets verzinnen is erger dan niets zeggen.",
    "dus het antwoord zou een gok zijn.",
    "en daar kan ik geen betrouwbaar antwoord op geven.",
    "dus ik houd het bij wat ik zeker weet, en dat is dit niet.",
]

_DENK_ONZIN_VASTSTELLING = [
    "Hier staan losse tekens",
    "Ik zie hier geen zin staan",
    "Dit is geen Nederlands",
    "Wat hier staat is geen woord",
    "Dit lijkt geram op het toetsenbord",
    "Er staat hier niets leesbaars",
    "Dit vormt geen zin",
    "Wat hier staat kan ik niet lezen",
    "Dit zijn losse letters",
    "Hier staat geen vraag",
]

_DENK_ONZIN_GEVOLG = [
    "en dus ook geen vraag.",
    "dus er valt niets te beantwoorden.",
    "dus ik snap niet wat er bedoeld wordt.",
    "dus ik kan er niets mee.",
    "en er zit geen vraag in.",
    "dus ik vraag liever wat er bedoeld wordt.",
    "dus hier kan ik niet op antwoorden.",
    "en raden wat er bedoeld is heeft geen zin.",
]


def _plak(vaststelling: str, gevolg: str) -> str:
    """Twee hoofdzinnen aan elkaar, met het juiste leesteken ertussen.

    "dus" verbindt twee hoofdzinnen en krijgt dan een komma; "en" niet. Dat
    lijkt muggenzifterij tot je bedenkt dat deze zinnen in dezelfde
    trainingsset staan als 50.000 grammaticaoefeningen. Een kommafout die
    vijftienduizend keer voorbijkomt is geen slordigheid meer maar les.
    """
    scheiding = ", " if gevolg.startswith("dus") else " "
    return f"{vaststelling}{scheiding}{gevolg}"


def _denk_geenkennis(rng: random.Random) -> str:
    return _plak(rng.choice(_DENK_GEENKENNIS_VASTSTELLING),
                 rng.choice(_DENK_GEENKENNIS_GEVOLG))


def _denk_onzin(rng: random.Random) -> str:
    return _plak(rng.choice(_DENK_ONZIN_VASTSTELLING),
                 rng.choice(_DENK_ONZIN_GEVOLG))


# Deelwoorden en werkwoordsvormen. Ze zijn lang en worden dus als "langste
# woord" gekozen, terwijl ze geen onderwerp dragen. Gevonden 20-08-2026: de
# vraag "Wat is de argumentatie om op alcohol bevattende dranken niet verplicht
# alle ingrediënten te benoemen?" gaf als denkstap "Onderwerp van de vraag:
# argumentatie en bevattende." Het tweede woord is een tegenwoordig deelwoord
# en zegt niets, en het model leert hier dat een denkstap uit losse woorden mag
# bestaan.
_DEELWOORD = re.compile(r"(?:end|ende|erend|erende|eerd|eerde|erd|erde)$")


def _kern(vraag: str, maximum: int = 4) -> str:
    """De inhoudswoorden uit de vraag, als korte omschrijving."""
    stop = {"bent", "kunt", "wilt", "hebt", "heeft", "wordt", "worden", "deze",
            "welke", "waarom", "hoeveel", "wanneer", "klopt", "vindt", "gaat",
            "zijn", "over", "voor", "naar", "door", "wordt", "onze", "hoe",
            "kunnen", "willen", "moeten", "waarop", "waarin", "daarbij",
            # Toegevoegd 20-08-2026, zie _DEELWOORD hieronder.
            "waarvoor", "waardoor", "waarmee", "waarnaar", "slechts",
            "verplicht", "mogelijk", "eventueel", "bereid", "voornemens",
            "namelijk", "vervolgens", "tevens", "eveneens", "andere",
            "verschillende", "bepaalde", "genoemde", "betreffende"}
    woorden = [w for w in re.findall(r"[a-zà-öø-ÿ]{5,}", vraag.casefold())
               if w not in stop and not _DEELWOORD.search(w)]
    if not woorden:
        return "wat er gevraagd wordt"
    # De langste woorden dragen het onderwerp, en ze staan in de volgorde van de
    # vraag zodat de zin leesbaar blijft.
    beste = sorted(sorted(set(woorden), key=woorden.index),
                   key=len, reverse=True)[:maximum]
    beste = sorted(beste, key=woorden.index)
    return " en ".join(beste[:2]) if len(beste) > 1 else beste[0]


# --------------------------------------------------------------------------
# Bouwen
# --------------------------------------------------------------------------

def _context(paren: list[tuple[str, str]], i: int,
             budget: int = 2400) -> str | None:
    """De antwoorden van dit document als één tekst, met nummer `i` erin.

    Er staan bewust meer antwoorden in dan alleen het goede. Een context die
    precies het antwoord is maakt de taak overschrijven; met vier antwoorden
    erin moet het model kiezen, en dat is de taak die SQuAD-nl stelt.

    Lukt dat niet, dan komt er `None` uit en gaat het paar weg. Dat gebeurde
    bij 0,3% van de openvragen: één paar in het document, of een antwoord dat
    het hele budget opat, en dan is de "context" letterlijk het antwoord. Dat
    is geen leesvraag maar een overschrijfoefening, en die zit al in
    `extractief`.
    """
    stukken = [paren[i][1]]
    lengte = len(stukken[0])
    for j in sorted(range(len(paren)), key=lambda j: abs(j - i)):
        if j == i:
            continue
        if lengte + len(paren[j][1]) > budget:
            continue
        stukken.append(paren[j][1])
        lengte += len(paren[j][1])
    if len(stukken) < 2:
        return None
    # Het goede antwoord mag niet altijd vooraan staan, anders leert het model
    # de eerste alinea te kopiëren. Dat is precies de fout die 18-08 bij
    # samenvatten gevonden werd.
    volgorde = list(range(len(stukken)))
    random.Random(hash(paren[i][0]) & 0xFFFF).shuffle(volgorde)
    return "\n\n".join(stukken[k] for k in volgorde)


def _kale_vraag(vraag: str, rng: random.Random) -> str:
    """De vraag zoals een gebruiker hem intypt: zonder tekst, zonder opdracht."""
    aanhef = rng.choice(AANHEF)
    if aanhef and vraag[:1].isupper() and aanhef.rstrip().endswith((",", ":")):
        vraag = vraag[0].lower() + vraag[1:]
    return f"{aanhef}{vraag}"


def _woorden(s: str) -> set[str]:
    return set(re.findall(r"[0-9a-zà-öø-ÿ]{4,}", s.casefold()))


# --------------------------------------------------------------------------
# Encyclopedische vragen zonder context
# --------------------------------------------------------------------------
#
# De kamervragen hierboven zijn echte vragen, maar wel allemaal in hetzelfde
# register: een Kamerlid dat een bewindspersoon aanspreekt. Traint het model
# alleen daarop, dan leert het "vraag die klinkt als een Kamervraag -> ik weet
# het niet", en dat is niet wat we willen. "Wie was Mozart?" moet hetzelfde
# antwoord krijgen.
#
# Wikipedia levert de andere helft: 671.963 titels, en over vrijwel elke titel
# kun je een vraag stellen die dit model niet betrouwbaar uit zijn hoofd kan
# beantwoorden. Het antwoord is dus "dat weet ik niet", en dat is geen
# armoedebekentenis maar het doel: met een tekst erbij (zie
# src/rag/) weet het het wél.

_PERSOON = re.compile(r"\(\s*(?:\d{1,2}\s+\w+\s+)?\d{3,4}\s*[-–]\s*"
                      r"(?:\d{1,2}\s+\w+\s+)?\d{3,4}\s*\)")

_VRAAG_PERSOON = ["Wie was {t}?", "Wie is {t}?", "Wat weet je over {t}?",
                  "Kun je iets vertellen over {t}?", "Waar is {t} bekend van?",
                  "Wat heeft {t} gedaan?"]

# "Waar gaat X over?" staat er bewust niet bij: dat past op een boek of een
# richtlijn maar niet op een plaats of een persoon, en de detectie hieronder is
# te grof om dat onderscheid te maken. Een vraag die niemand zo zou stellen
# leert het model een vorm die het nooit terugziet.
_VRAAG_DING = ["Wat is {t}?", "Wat betekent {t}?", "Wat weet je over {t}?",
               "Kun je uitleggen wat {t} is?", "Kun je iets vertellen over {t}?",
               "Wat kun je me vertellen over {t}?"]


def wiki_vragen(shards: list[Path], doel: int, rng: random.Random,
                verboden: set[str] | None = None) -> list[dict]:
    """Kale vragen over Wikipedia-onderwerpen, met een onthouding als antwoord."""
    # `doel` staat sinds 18-08-2026 op 0, en toch stond er precies één van deze
    # voorbeelden in de set: "Hey, wat weet je over Albert Speer?" met "Daar kan
    # ik geen antwoord op geven." eronder. De grens werd pas ná het toevoegen
    # gecontroleerd. Dat is niet alleen een voorbeeld te veel, het is er een die
    # het omgekeerde leert van de 80.000 wikifeiten, waar precies die vraagvorm
    # over precies zo'n onderwerp wél een antwoord krijgt.
    if doel <= 0:
        return []
    verboden = verboden or set()
    uit: list[dict] = []
    for shard in shards:
        for doc in read_jsonl(shard):
            if doc.get("source") != "wikipedia":
                continue
            tekst = doc.get("text") or ""
            titel = tekst.split("\n", 1)[0].strip()
            # Titels met haakjes ("Torn (Natalie Imbruglia)") en heel lange
            # titels leveren onnatuurlijke vragen op.
            if not (3 <= len(titel) <= 45) or "(" in titel or titel.islower():
                continue
            if titel.casefold() in verboden:
                continue
            kop = " ".join(tekst.split("\n", 1)[-1].split()[:40])
            vormen = _VRAAG_PERSOON if _PERSOON.search(kop) else _VRAAG_DING
            vraag = _kale_vraag(rng.choice(vormen).format(t=titel), rng)
            v = dialoog(vraag, rng.choice(GEEN_KENNIS))
            v.update(taak="geenkennis", onderwerp="encyclopedisch",
                     bron=f"wikipedia:{doc.get('id', '')}")
            uit.append(v)
            if len(uit) >= doel:
                return uit
    return uit



# --------------------------------------------------------------------------
# Invoer die geen vraag is
# --------------------------------------------------------------------------
#
# "HAHAHAJHJHDUIHDIWBDKJEBDIOEJ" kreeg op 18-08 een grammaticacorrectie terug
# ("De zin leest correct: geen vreemde vorm, geen ontbrekend woord"). Logisch:
# van alle prompts zonder tekst erbij was 37% een grammaticavraag, en een losse
# reeks tekens lijkt daar meer op dan op een som. Er was geen enkel voorbeeld
# waarin het goede antwoord "ik snap je niet" is.
#
# De invoer hieronder is verzonnen, en dat mag: er komt geen kennis bij kijken.
# Dat een reeks willekeurige letters geen vraag is, is met zekerheid vast te
# stellen zonder bron, en dat is precies het criterium voor wat er
# wel en niet gegenereerd mag worden.

_ONBEGREPEN = [
    "Ik snap niet goed wat je bedoelt. Kun je het anders opschrijven?",
    "Dit begrijp ik niet. Wat wil je weten?",
    "Hier kan ik niets mee. Stel je vraag eens in een hele zin?",
    "Ik lees hier geen vraag in. Wat kan ik voor je doen?",
    "Dat is me niet duidelijk. Kun je het uitleggen?",
    "Ik weet niet wat je hiermee bedoelt.",
    "Sorry, ik volg het niet. Kun je het anders formuleren?",
]

_TOETSEN = "asdfghjklqwertyuiopzxcvbnm"


def onzin_invoer(doel: int, rng: random.Random) -> list[dict]:
    """Invoer die geen vraag is: geram op het toetsenbord, losse tekens, leegte."""
    uit: list[dict] = []
    while len(uit) < doel:
        soort = rng.randrange(5)
        if soort == 0:                         # geram, hoofdletters
            n = rng.randint(8, 30)
            tekst = "".join(rng.choice(_TOETSEN) for _ in range(n)).upper()
        elif soort == 1:                       # geram, kleine letters
            tekst = "".join(rng.choice(_TOETSEN) for _ in range(rng.randint(6, 24)))
        elif soort == 2:                       # herhaalde tekens
            tekst = rng.choice("ahjkxz?!.") * rng.randint(4, 20)
        elif soort == 3:                       # losse leestekens en cijfers
            tekst = "".join(rng.choice(r"?!.,;:-_/\|()[]{}*#@0123456789")
                            for _ in range(rng.randint(3, 15)))
        else:                                  # twee woorden zonder verband
            tekst = " ".join("".join(rng.choice(_TOETSEN)
                                     for _ in range(rng.randint(3, 9)))
                             for _ in range(rng.randint(2, 4)))
        v = dialoog(tekst, rng.choice(_ONBEGREPEN),
                    denken=_denk_onzin(rng) if rng.random() < 0.5 else None)
        v.update(taak="onbegrepen", onderwerp="onzin", bron="gegenereerd")
        uit.append(v)
    return uit



# --------------------------------------------------------------------------
# Meerdelige vragen
# --------------------------------------------------------------------------
#
# Twee of drie vragen in één beurt, met en zonder subletters. Dat is hoe iemand
# het echt vraagt ("wie is X, wanneer leefde hij, en waar kwam hij vandaan?")
# en het is de vorm waarin een model het makkelijkst een deelvraag laat vallen.
#
# Ze worden hier gebouwd en niet in `bouw_meerkeuze.py`, en daar is een reden
# voor: twee meerkeuzevragen bundelen levert een beurt op waarin de
# subvraagletter botst met de optieletter van elke deelvraag, en het antwoord
# wordt dan "2 / a / c". Korte open vragen hebben dat probleem niet, want die
# hebben geen eigen nummering.

_MEERDELIG_KOP = [
    "Ik heb een paar vragen.", "Beantwoord beide vragen.",
    "Twee dingen wil ik weten.", "Kun je deze vragen beantwoorden?",
    "Graag antwoord op het volgende.", "Een paar vragen achter elkaar.",
    "Beantwoord alle vragen hieronder.", "Mag ik je een paar dingen vragen?",
]

_DENK_MEERDELIG = [
    "Er staan {n} vragen. Ik loop ze een voor een langs.",
    "{n} deelvragen; ik beantwoord ze in volgorde en sla er geen over.",
    "Ik tel {n} vragen. Elk krijgt een eigen antwoord.",
    "Even opsplitsen: {n} vragen, {n} antwoorden.",
]


def meerdelige_vragen(paren: list[tuple[str, str]], doel: int,
                      rng: random.Random, denkkans: float = 0.5) -> list[dict]:
    """Bundelt korte vraag-antwoordparen tot beurten met twee of drie vragen."""
    kort = [(v, a) for v, a in paren if len(a) <= 220 and len(v) <= 200]
    uit: list[dict] = []
    if len(kort) < 6:
        return uit
    while len(uit) < doel:
        n = rng.choice([2, 2, 3])
        groep = rng.sample(kort, n)
        met_letters = rng.random() < 0.5
        vragen, antwoorden = [], []
        for i, (vraag, antwoord) in enumerate(groep):
            merk = f"{chr(97 + i)}. " if met_letters else ""
            vragen.append(f"{merk}{vraag}")
            antwoorden.append(f"{merk}{antwoord}")
        # Met letters onder elkaar, zonder letters achter elkaar in één alinea:
        # allebei komen ze zo voor, en het verschil bepaalt of het model de
        # deelvragen aan hun nummering of aan hun inhoud herkent.
        scheider = "\n" if met_letters else " "
        kop = rng.choice(_MEERDELIG_KOP)
        denken = (rng.choice(_DENK_MEERDELIG).format(n=n)
                  if rng.random() < denkkans else None)
        v = dialoog(f"{kop}\n\n{scheider.join(vragen)}",
                    "\n".join(antwoorden), denken=denken)
        # Een bundel trekt zijn deelvragen uit verschillende documenten en
        # sinds 19-08 ook uit verschillende bronnen, dus er is geen enkele bron
        # om hem aan toe te schrijven. "kamervragen" stond hier hard, en dat
        # was onwaar zodra `_PAREN_UIT` er twee bronnen bij kreeg.
        v.update(taak="meerdelig", onderwerp="meerdelig", bron="gemengd")
        uit.append(v)
    return uit

def bouw(doel_open: int = 40_000, doel_geenkennis: int = 25_000,
         doel_onthouding: int = 15_000, seed: int = 20260818,
         uit_pad: Path | None = None, shards: list[Path] | None = None,
         wiki_deel: float = 0.0, doel_onzin: int = 3_000,
         denkkans: float = 0.5, doel_meerdelig: int = 8_000) -> Path:
    """Bouwt de drie soorten. `wiki_deel` van de kale vragen komt uit Wikipedia.

    `wiki_deel` staat sinds 18-08-2026 op 0.
    Een vraag over een Wikipedia-onderwerp hoort een antwoord te krijgen en
    geen onthouding: het model moet die feiten juist leren, en in productie
    komt de zoekindex eroverheen. Zie `src/data/bouw_wikifeiten.py`. De
    knop blijft bestaan omdat de omgekeerde keuze verdedigbaar is voor een
    model dat alleen met RAG gebruikt wordt, maar hij staat uit.
    """
    rng = random.Random(seed)
    shards = shards if shards is not None else sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}.")

    doel_wiki = int(doel_geenkennis * wiki_deel)
    doel_geenkennis -= doel_wiki

    stat: Counter = Counter()
    alle: list[tuple[str, str, list[tuple[str, str]]]] = []   # (bron, docid, paren)
    nodig = doel_open + doel_geenkennis + doel_onthouding

    for shard in shards:
        for doc in read_jsonl(shard):
            bron = doc.get("source", "")
            haler = _PAREN_UIT.get(bron)
            if haler is None:
                continue
            stat[f"documenten/{bron}"] += 1
            paren = [(v, a) for v, a in haler(doc) if bruikbaar(v, a)]
            if not paren:
                stat["niets bruikbaars"] += 1
                continue
            stat["bruikbare documenten"] += 1
            stat["paren"] += len(paren)
            stat[f"paren/{bron}"] += len(paren)
            alle.append((bron, doc.get("id", ""), paren))
        if stat["paren"] >= nodig * 1.2:
            break

    if not alle:
        raise SystemExit("Geen bruikbare vraag-antwoordparen gevonden.")
    rng.shuffle(alle)

    voorbeelden: list[dict] = []
    n_open = n_geen = n_onth = 0

    for k, (bron, docid, paren) in enumerate(alle):
        for i, (vraag, antwoord) in enumerate(paren):
            # 1. Met de goede context: antwoorden.
            context = _context(paren, i)
            if n_open < doel_open and context is not None:
                sjabloon, _ = qa_variant(rng, antwoord)
                denken = (rng.choice(_DENK_OPEN).format(kern=_kern(vraag))
                          if rng.random() < denkkans else None)
                v = dialoog(sjabloon.format(context=context, vraag=vraag),
                            antwoord, denken=denken)
                v.update(taak="openvraag", onderwerp=bron,
                         bron=f"{bron}:{docid}", groep=f"{bron}:{docid}")
                voorbeelden.append(v)
                n_open += 1

            # 2. Zonder enige context: zeggen dat je het niet weet.
            if n_geen < doel_geenkennis:
                v = dialoog(_kale_vraag(vraag, rng), rng.choice(GEEN_KENNIS),
                            denken=(_denk_geenkennis(rng)
                                    if rng.random() < denkkans else None))
                v.update(taak="geenkennis", onderwerp=bron,
                         bron=f"{bron}:{docid}", groep=f"{bron}:{docid}")
                voorbeelden.append(v)
                n_geen += 1

            # 3. Met de context van een ander document: ook zwijgen.
            #
            # Dit is het harde negatief dat nog ontbrak. De bestaande
            # onthoudingsnegatieven zijn te makkelijk: de vraag noemt zijn eigen
            # soort ("welke datum"), dus het model hoeft alleen te scannen of er
            # ergens een datum staat. Hier is de vraag specifiek en staat de
            # context vól tekst waarin het antwoord niet voorkomt, precies zoals
            # SQuAD-nl het doet.
            if n_onth < doel_onthouding and len(alle) > 1:
                ander = alle[(k + 1 + rng.randrange(len(alle) - 1)) % len(alle)][2]
                vreemd = _context(ander, rng.randrange(len(ander)))
                # Controle: het antwoord mag er niet toch in staan. Zonder deze
                # poort schrijf je voorbeelden weg die het model leren zwijgen
                # terwijl het antwoord er wel degelijk staat, en dat is de
                # duurste fout op SQuAD-nl.
                kern = _woorden(antwoord)
                if vreemd and kern and len(kern & _woorden(vreemd)) / len(kern) < 0.4:
                    # Het doel is hier de onthoudingszin en die is altijd
                    # kort, dus een lengte-eis mag.
                    sjabloon, letterlijk = qa_variant(rng, "kort")
                    from src.prompt import WEET_NIET, WEET_NIET_VARIANTEN
                    doel = WEET_NIET if letterlijk else rng.choice(WEET_NIET_VARIANTEN)
                    v = dialoog(
                        sjabloon.format(context=vreemd, vraag=vraag), doel,
                        denken=(rng.choice(_DENK_VREEMD).format(kern=_kern(vraag))
                                if rng.random() < denkkans else None))
                    v.update(taak="onthouding", onderwerp=bron,
                             bron=f"{bron}:{docid}", groep=f"{bron}:{docid}")
                    voorbeelden.append(v)
                    n_onth += 1
                else:
                    stat["negatief afgekeurd: te veel overlap"] += 1

        if n_open >= doel_open and n_geen >= doel_geenkennis and n_onth >= doel_onthouding:
            break

    # De kennisvragen die het model wél moet beantwoorden mogen hier niet als
    # onthouding terugkomen: dan staan er twee tegenstrijdige voorbeelden in de
    # set en leert het model over zichzelf te twijfelen.
    verboden = set()
    try:
        from src.data.bouw_kennis import lees_feiten
        for feit in lees_feiten():
            for vraag in [feit["vraag"]] + list(feit.get("aliassen") or []):
                for woord in re.findall(r"[A-ZÀ-ÖØ-Þ][\wà-öø-ÿ]{2,}", vraag):
                    verboden.add(woord.casefold())
    except SystemExit:
        pass

    wiki = wiki_vragen(shards, doel_wiki, rng, verboden)
    stat["encyclopedische kale vragen"] = len(wiki)
    voorbeelden.extend(wiki)

    if doel_meerdelig:
        korte = [paar for _, _, paren in alle for paar in paren]
        bundels = meerdelige_vragen(korte, doel_meerdelig, rng, denkkans)
        stat["meerdelige vragen"] = len(bundels)
        voorbeelden.extend(bundels)

    onzin = onzin_invoer(doel_onzin, rng)
    stat["invoer die geen vraag is"] = len(onzin)
    voorbeelden.extend(onzin)

    rng.shuffle(voorbeelden)
    uit_pad = uit_pad or (UIT_DIR / "vragen.jsonl.gz")
    uit_pad.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(uit_pad, "wt", encoding="utf-8") as f:
        for v in voorbeelden:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")

    print("\n[vragen] uit " + ", ".join(sorted(_PAREN_UIT)))
    for sleutel, n in stat.most_common():
        print(f"  {sleutel:<34}{n:>9,}")
    print(f"  {'openvraag (met context)':<34}{n_open:>9,}")
    print(f"  {'geenkennis (zonder context)':<34}{n_geen + len(wiki):>9,}")
    print(f"  {'onthouding (vreemde context)':<34}{n_onth:>9,}")
    print(f"  {'totaal':<34}{len(voorbeelden):>9,}   in {uit_pad.name}")
    return uit_pad


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--open", type=int, default=40_000)
    p.add_argument("--geenkennis", type=int, default=25_000)
    p.add_argument("--onthouding", type=int, default=15_000)
    p.add_argument("--seed", type=int, default=20260818)
    # Op 0 sinds 14-09-2026. Een steekproef van 12 uit de 8.000 bundels: alle
    # twaalf zijn kamervragen zonder de brief eromheen ("Welke gemeenten
    # hanteren nog meer zo'n constructie?" -> "Voor zover mij bekend komt een
    # dergelijke constructie niet in andere gemeenten voor."). Het model kan dat
    # niet weten en leert het toch stellig te zeggen, en dat is precies het
    # hallucineren dat dit project eruit wil hebben. Pas terug met paren die
    # zonder context te beantwoorden zijn.
    p.add_argument("--meerdelig", type=int, default=0,
                   help="beurten met twee of drie vragen tegelijk")
    p.add_argument("--denkkans", type=float, default=0.5)
    p.add_argument("--onzin", type=int, default=3_000,
                   help="invoer die geen vraag is (toetsenbordgeram)")
    p.add_argument("--wiki-deel", type=float, default=0.0,
                   help="dit deel van de kale vragen komt uit Wikipedia-titels; 0 sinds bouw_wikifeiten.py ze beantwoordt")
    p.add_argument("--uit", default=None)
    a = p.parse_args()
    bouw(a.open, a.geenkennis, a.onthouding, a.seed,
         Path(a.uit) if a.uit else None, wiki_deel=a.wiki_deel,
         doel_onzin=a.onzin, denkkans=a.denkkans,
         doel_meerdelig=a.meerdelig)
