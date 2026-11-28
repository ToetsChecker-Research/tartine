"""Bouwt finetuning-data uit ons eigen corpus, voor drie taken.

Geen vertaalde Engelse sets, geen data die uit een ander model gedestilleerd is,
geen webcrawl. Alles komt uit materiaal dat we zelf rechtmatig hebben opgehaald,
en het is al geschoond, geredigeerd, gedecontamineerd en ontdubbeld voordat het
hier binnenkomt.

Drie taken, elk gericht op iets concreets:

  samenvatten   Elke rechtspraak-uitspraak opent met een inhoudsindicatie: een
                door de rechtbank zelf geschreven samenvatting. Dat zijn
                honderdduizenden gratis samenvattingsparen in publiek domein,
                precies de taak van WikiLingua-nl.

  extractief    Vraag plus context, antwoord is een letterlijke passage uit die
                context. Dat is de taak van SQuAD-nl, en het is
                een leestaak: een klein model kan dit, want er is geen kennis
                voor nodig, alleen begrip van de tekst die erbij staat.

  onthouding    Dezelfde vraagvorm, maar de helft van de keren staat het
                antwoord er niet in en is "Ik weet dit niet." het goede
                antwoord. Dit is de enige taak die niet uit een benchmark komt
                maar uit het doel: hallucinaties naar nul.

Waarom onthouding zo werkt: elk paar heeft dezelfde vraag, even moeilijk en
even Nederlands, en verschilt alleen in of het antwoord in de context staat.
Zo leert het model niet "vragen over bedragen beantwoord je met een bedrag",
maar "kijk eerst of het er wel staat". Een model dat geen enkele reden heeft om
te zwijgen verzint altijd iets plausibels.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import collectie_van, read_jsonl, write_jsonl  # noqa: E402
from src.data.meervoud import is_telbaar_meervoud  # noqa: E402
from src.prompt import (AANTAL_QA_VORMEN, AANTAL_SAMENVAT_VORMEN,  # noqa: E402
                        EINDE, EINDE_DENKEN, QA_VARIANTEN, SAMENVAT_VRAGEN,
                        WEET_NIET,
                        WEET_NIET_VARIANTEN, dialoog, qa_variant,
                        samenvat_variant)

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
UIT_DIR = ROOT / "data" / "instructie"
# Waar de uitkomst van de onthoudingscontrole heen gaat; scripts/ronde.py
# leest hem daar en beslist erop.
CONTROLE = ROOT / "data" / "state" / "onthouding_controle.json"

# Het promptformaat staat in src/prompt.py. finetune.py en evalueer.py lezen
# daar hetzelfde uit, zodat de data, de training en de meting het over dezelfde
# tekst hebben.


# --------------------------------------------------------------------------
# 1. Samenvatten
# --------------------------------------------------------------------------

# Wat er op 18-08-2026 mis bleek met deze taak
# --------------------------------------------
# `samenvatten` was met loss 1,824 veruit de slechtst geleerde taak van de
# zeven, tegen 0,059 voor extractief en 0,168 voor de sommen. Dat komt niet
# doordat samenvatten moeilijk is. Gemeten op de uitvoer van 18-08:
#
#   12,4% van de doelen stond letterlijk in de context      zie _knip_kop
#   13,3% van de doelen was geen samenvatting maar een      zie _leest_als_proza
#          trefwoordenlijst ("Arbeidsrecht. Ontslag op
#          staande voet. Motivering.")
#   47%   van de uitspraken had helemaal geen               zie _samenvatting_uit
#          inhoudsindicatie en kreeg de eerste alinea als
#          doel, wat het procesverloop is en geen samenvatting
#   85%   van de contexten liep tegen de 6.000-tekengrens   zie _venster
#          aan en werd middenin een woord afgekapt
#
# Drie van die vier leren het model iets anders dan samenvatten: overschrijven,
# trefwoorden opsommen, of de openingszin herhalen. De vierde maakt een deel
# van de doelen onvoorspelbaar, want de beslissing staat achteraan en die was
# weggeknipt.
#
# Wat het niet is: te weinig materiaal. Over het hele corpus zijn er 159.944
# uitspraken die na alle filters hieronder overblijven, en we hebben er 60.000
# nodig. Strenger filteren kost hier dus niets.

_ZINSGRENS = re.compile(r"(?<=[.!?])\s+")


def _leest_als_proza(s: str) -> bool:
    """Is dit een geschreven samenvatting of een lijstje trefwoorden?

    De inhoudsindicatie van een uitspraak is soms echt een samenvatting en soms
    de trefwoorden van de griffier: "Arbeidsrecht. Ontslag op staande voet.
    Geen dringende reden in de zin van art. 7:677 BW. Motivering." Dat tweede
    is niet na te maken zonder de conventies van de rechtspraak te kennen, en
    het is niet de taak die WikiLingua-nl meet. 13,3% van de doelen zag er zo
    uit.

    De maat is de gemiddelde zinslengte: een lopende zin heeft een onderwerp,
    een persoonsvorm en een aanvulling, en komt niet onder de zes woorden.
    """
    zinnen = [z for z in _ZINSGRENS.split(s) if z.strip()]
    if not zinnen:
        return False
    return sum(len(z.split()) for z in zinnen) / len(zinnen) >= 6.0


def _inhoudswoorden(tekst: str) -> set[str]:
    """Woorden van vier letters of meer, kleingeschreven.

    Vier is de grens omdat daaronder vrijwel alleen functiewoorden staan ("de",
    "een", "van", "dat"), en die matchen overal en meten dus niets.
    """
    return set(re.findall(r"[a-zà-ÿ0-9]{4,}", tekst.lower()))


def _samenvatting_uit(doc: dict) -> str | None:
    """De inhoudsindicatie uit meta, of niets.

    De terugval op de eerste alinea is er sinds 18-08-2026 uit. Die was er voor
    documenten van voor het meta-veld, en de aanname was dat de eerste alinea
    dan de inhoudsindicatie is. Dat klopt niet: bij een uitspraak zonder
    inhoudsindicatie is de eerste alinea het procesverloop ("Bij besluit van 15
    juli 2013 heeft het college het verzoek ... afgewezen."), en dat is de
    openingszin van het stuk en geen samenvatting ervan. Het model leerde er
    "herhaal de eerste zin" van.

    Dat kost 47% van de uitspraken, en dat mag: er blijven er 159.944 over en
    we hebben er 60.000 nodig.
    """
    s = (doc.get("meta") or {}).get("inhoudsindicatie")
    if not s:
        return None
    s = s.strip()
    if not (80 <= len(s) <= 2000) or len(s) > len(doc["text"]) * 0.4:
        return None
    if not _leest_als_proza(s):
        return None
    return s


def _knip_kop(tekst: str, samenvatting: str) -> str | None:
    """Haalt de samenvatting uit de body, of geeft None als dat niet lukt.

    Dit stond als `tekst[len(samenvatting):]`, en dat gaat goed zolang de
    inhoudsindicatie letterlijk vooraan staat. Bij 4% van de uitspraken is dat
    niet zo (7.525 van 193.959): de meta staat dan ergens verderop, of in een
    andere spelling. Op die documenten sneed het lengte-argument een even lang
    maar willekeurig stuk van de kop af, en bleef de samenvatting gewoon in de
    tekst staan. Uitkomst: 12,4% van alle samenvatvoorbeelden had het antwoord
    letterlijk in de opdracht. Dat is geen samenvatten meer maar overschrijven,
    en het is de makkelijkste sluiproute die een model kan vinden.
    """
    if tekst.startswith(samenvatting):
        return tekst[len(samenvatting):].strip()
    i = tekst.find(samenvatting)
    if i >= 0:
        return (tekst[:i] + " " + tekst[i + len(samenvatting):]).strip()
    return None


# Staartsecties van een encyclopedie-artikel. Ze staan onderaan en bevatten
# geen inhoud die in een samenvatting hoort: verwijzingen, literatuuropgaven en
# externe links. Voor een vonnis geldt het omgekeerde, daar staat de beslissing
# juist achteraan.
_STAARTSECTIE = re.compile(
    r"\n\s*(?:Zie ook|Literatuur|Externe links?|Bronnen|Noten|Referenties|"
    r"Voetnoten|Bibliografie|Verder lezen)\s*\n", re.I)


def _venster(body: str, max_context: int, staart: bool = True) -> str:
    """Kop plus staart, allebei op een zinsgrens.

    `staart=False` neemt alleen de kop. Dat is voor de bronnen waar de
    samenvatting uit de lead komt: daar draagt het einde van het document geen
    conclusie maar de literatuurlijst, en "Alles was ich weiß, 1999. Postume
    getuigenis van Speer." in de context leert het model dat een samenvatting
    over bibliografie mag gaan.

    De mediane uitspraak is 11.893 tekens lang en past dus niet in het venster;
    85% van de contexten liep tegen de grens aan. Alleen de kop tonen betekent
    dat de beslissing wegvalt, en de inhoudsindicatie noemt juist de uitkomst
    ("... onvoldoende terughoudendheid betracht"). Dan is dat deel van het doel
    niet af te leiden uit wat het model ziet, en dat is loss die met geen
    enkele hoeveelheid training weggaat.

    Kop en staart samen dekken allebei: de kop draagt het geschil, de staart de
    beslissing. Dat is dezelfde ingreep als `_knip` in finetune.py doet voor
    lange prompts, en om dezelfde reden. Het afkappen gebeurt op een zinsgrens,
    want een context die middenin een woord ophoudt ("De werkneme") leert het
    model dat teksten zo eindigen.
    """
    if not staart:
        gesneden = _STAARTSECTIE.split(body, maxsplit=1)[0].strip()
        # Alleen gebruiken als er iets overblijft: bij een kort artikel kan de
        # eerste kop al "Zie ook" zijn.
        if len(gesneden) >= 600:
            body = gesneden
        if len(body) <= max_context:
            return body
        kop = body[:max_context]
        grens = max(kop.rfind(". "), kop.rfind(".\n"))
        return kop[:grens + 1] if grens > max_context // 2 else kop

    if len(body) <= max_context:
        return body
    kop_ruimte = int(max_context * 0.65)
    staart_ruimte = max_context - kop_ruimte

    kop = body[:kop_ruimte]
    grens = max(kop.rfind(". "), kop.rfind(".\n"))
    if grens > kop_ruimte // 2:
        kop = kop[:grens + 1]

    staart = body[-staart_ruimte:]
    grens = staart.find(". ")
    if 0 <= grens < staart_ruimte // 2:
        staart = staart[grens + 2:]

    return f"{kop}\n\n[...]\n\n{staart}"


# --------------------------------------------------------------------------
# De redenering bij een leesvraag
# --------------------------------------------------------------------------
#
# Tot 18-08-2026 hadden extractief, onthouding en samenvatten geen denkstap,
# terwijl som, grammatica, meerkeuze en kennis er wel een hadden. Dat is de
# slechtste van de drie mogelijke keuzes: het denktoken werd daardoor een
# aanwijzing voor wélke taak het is, en het model schakelde erop over naar
# grammaticamodus zodra het begon te denken.
#
# Wat hier kán, en wat niet. Bij een leesvraag mag de redenering geen feiten
# noemen die niet uit de vraag of het antwoord volgen; anders traint hij het
# model om onderbouwingen te verzinnen. Wat wél mag is de *werkwijze*: welke
# soort ding gezocht wordt, en of het gevonden is. Die twee weet de generator
# zeker, want hij heeft de vraag zelf gebouwd en het antwoord zelf gevonden.
#
# Alle vormen staan meervoudig in de lijst en worden willekeurig getrokken, en
# de helft van de voorbeelden krijgt er geen. Eén vaste zin zou het model de
# zin laten leren in plaats van de gewoonte.

_SOORTNAAM = {
    "datum": "een datum", "bedrag": "een bedrag", "artikel": "een artikelnummer",
    "aantal": "een aantal", "jaar": "een jaartal", "instantie": "een instantie",
    # Stond er niet, en de terugval in `_denk_leesvraag` is "het gevraagde".
    # Alle 99 percentagevragen kregen dus een denkstap die luidde "De vraag gaat
    # om het gevraagde", en dat is geen Nederlands.
    "percentage": "een percentage",
}

_DENK_GEVONDEN = [
    "De vraag gaat om {soort}. Ik zoek dat op in de tekst en vind {antwoord}.",
    "Ik lees de tekst en let op {soort}. Daar staat {antwoord}.",
    "Gezocht: {soort}. In de tekst staat {antwoord}.",
    "Ik loop de tekst na op {soort} en kom uit bij {antwoord}.",
    "Even zoeken naar {soort}. Het staat er: {antwoord}.",
    "De tekst noemt {soort}, namelijk {antwoord}. Dat is het antwoord.",
    "Ik moet {soort} uit de tekst halen. Dat is {antwoord}.",
]

_DENK_NIET_GEVONDEN = [
    "De vraag gaat om {soort}. Ik lees de tekst door en kom het niet tegen.",
    "Ik zoek {soort} in de tekst. Er staat niets van dien aard.",
    "Gezocht: {soort}. De tekst noemt het nergens, dus ik kan het niet geven.",
    "Ik loop de tekst na op {soort} en vind niets dat past.",
    "Even kijken of er {soort} in staat. Nee, dus dit weet ik niet.",
    "De tekst gaat hier niet over. {soort} staat er niet in.",
    "Ik kan {soort} in deze tekst niet vinden, dus gokken doe ik niet.",
]

# Samenvatten in twee delen: eerst wat ik ga doen, dan waar ik op let. Dat is
# geen opsmuk maar rekenwerk. Acht vaste zinnen over 40.000 voorbeelden komt
# neer op 2.500 keer dezelfde zin, en dan leert het model het denkblok uit zijn
# hoofd in plaats van de taak. Veertien maal veertien is 196 combinaties, en met
# de helft die geen denkblok krijgt zit elke combinatie nog ongeveer honderd
# keer in de set. Dat is genoeg om de vórm te leren en te weinig om hem te
# reciteren.
#
# Wat geen van beide helften doet, is iets over de inhoud beweren. De generator
# weet niet waar de tekst over gaat, dus alles wat hier staat gaat over de
# werkwijze. Een denkstap die "dit gaat over een huurgeschil" zegt zou in een
# deel van de gevallen liegen, en een model dat leert dat het in het denkblok
# mag gokken is erger af dan een model zonder denkblok.
_DENK_SAMENVAT_AANLOOP = [
    "Ik lees de tekst door",
    "Even de tekst doornemen",
    "Ik neem de tekst van boven naar beneden door",
    "Eerst lezen wat er staat",
    "Ik ga de tekst langs",
    "Even kijken wat hier staat",
    "Ik lees dit rustig door",
    "Eerst de tekst zelf",
    "Ik neem het geheel even door",
    "Even overzien wat er staat",
    "Ik werk de tekst door",
    "Eerst kijken hoe dit is opgebouwd",
    "Ik lees het stuk helemaal uit",
    "Even de tekst in zijn geheel bekijken",
]

_DENK_SAMENVAT_WERKWIJZE = [
    "en zoek de hoofdlijn.",
    "en houd alleen over wat er echt toe doet.",
    "en laat de details liggen.",
    "en pak de kern eruit.",
    "en let op waar het naartoe gaat.",
    "en schrijf daarna kort op waar het over gaat.",
    "en vat samen wat er staat, zonder er iets bij te bedenken.",
    "en zoek wat de lezer moet weten.",
    "en laat de opsommingen weg.",
    "en houd het bij de hoofdzaak.",
    "en geef daarna de kern in een paar zinnen.",
    "en kijk wat de uitkomst is.",
    "en bewaar alleen wat nodig is om het te begrijpen.",
    "en zet daarna kort neer wat er speelt.",
]


def _denk_samenvat(rng: random.Random) -> str:
    """Een denkstap voor samenvatten, uit twee helften samengesteld."""
    return (f"{rng.choice(_DENK_SAMENVAT_AANLOOP)} "
            f"{rng.choice(_DENK_SAMENVAT_WERKWIJZE)}")


def _denk_leesvraag(soort: str, antwoord: str, gevonden: bool,
                    rng: random.Random) -> str:
    naam = _SOORTNAAM.get(soort, "het gevraagde")
    lijst = _DENK_GEVONDEN if gevonden else _DENK_NIET_GEVONDEN
    return rng.choice(lijst).format(soort=naam, antwoord=antwoord.rstrip("."))



# --------------------------------------------------------------------------
# Samenvatparen uit andere bronnen dan rechtspraak
# --------------------------------------------------------------------------
#
# Waarom dit erbij moest, gemeten op 19-08-2026: alle 40.000 samenvatvoorbeelden
# kwamen uit rechtspraak, want `samenvatten()` sloeg elke andere bron over. Dat
# filter was er met reden. Een uitspraak heeft een inhoudsindicatie van de
# griffier: een door een mens geschreven samenvatting, gratis, in publiek
# domein. Geen andere bron in dit corpus heeft dat veld.
#
# Het probleem is wat er daardoor geleerd wordt. WikiLingua-nl bestaat uit
# instructieve en encyclopedische tekst en niet uit jurisprudentie, en dat is
# precies de benchmark waar GPT-NL het hoogst scoort (61,00) en waar wij het
# meeste in te halen hebben. Een model dat alleen vonnissen heeft samengevat
# heeft geleerd om over een geschil en een beslissing te schrijven, en dat is
# een genre en geen vaardigheid.
#
# Wat we daar tot 20-08-2026 tegenover zetten was de *lead*: de eerste alinea
# van een Wikipedia-artikel, een Wikinews-bericht of een Wikibooks-hoofdstuk,
# met de rest van het stuk als opdracht. Dat is eruit, en niet omdat de filters
# te ruim stonden maar omdat de constructie zelf niet klopt.
#
# Een lead is geen samenvatting van de body. Hij is een *definitie van het
# onderwerp*, geschreven naast de body en niet eruit afgeleid. Zodra je de lead
# eruit knipt en de rest als opdracht meegeeft, staat het doel niet meer in
# verhouding "korter dan" tot de opdracht maar in verhouding "iets anders dan".
# Het duidelijkste geval uit de set van 19-08, "Brian Gay":
#
#   opdracht: de loopbaan, vanaf "Brians vader was onderofficier in het
#             Amerikaanse leger ..." tot de lijst met overwinningen
#   doel:     "Brian Gay (14 december 1971) is een professioneel golfer uit de
#              Verenigde Staten. Hij speelt op de Amerikaanse PGA Tour."
#
# De geboortedatum, "professioneel golfer" en "PGA Tour" staan nergens in de
# opdracht. Het model kan ze niet afleiden, dus het leert ze erbij te verzinnen,
# en het leert bovendien dat "samenvatten" betekent: schrijf op wie of wat het
# onderwerp is. Dat is precies het tegenovergestelde van de taak.
#
# Er is geen drempel die dat repareert. Gemeten over de dekking van de
# inhoudswoorden van het doel in de opdracht, zonder de woorden uit de titel die
# gratis matchen omdat elk artikel zijn onderwerp herhaalt:
#
#   bron          wat het doel is                           mediane dekking
#   rechtspraak   inhoudsindicatie, als samenvatting         0,67
#                 geschreven door de rechtbank zelf
#   wikipedia     lead: definitie van het onderwerp          0,39
#   wikibooks     hoofdstukinleiding                         0,35
#   wikinews      lead van een kort bericht                  0,25
#
# Wikinews stond erin op de gedachte dat een nieuwsbericht een omgekeerde
# piramide is en de lead dus wél een samenvatting. Dat is hier gemeten en het
# klopt niet: de berichten zijn kort, de lead draagt de unieke inhoud en de body
# herhaalt hem niet.
#
# Wat dit kost, en dat blijft staan: samenvatten is nu één genre. Een tweede
# samenvatbron ontbreekt nog. De gezochte vorm is een tekst met een
# samenvatting die iemand er bewust bij geschreven heeft, zoals een abstract bij
# een artikel. Een conventie is niet genoeg gebleken.


def _samenvat_rechtspraak(doc: dict, afgekeurd: Counter):
    samenvatting = _samenvatting_uit(doc)
    if not samenvatting:
        afgekeurd["rechtspraak: geen bruikbare inhoudsindicatie"] += 1
        return None
    # De samenvatting staat vooraan in de body; die eruit halen, anders is de
    # opdracht "herhaal de eerste alinea" in plaats van "vat samen".
    body = _knip_kop(doc["text"], samenvatting)
    if body is None:
        afgekeurd["rechtspraak: samenvatting niet in de tekst"] += 1
        return None
    return samenvatting, body


_SAMENVATTERS = {
    "rechtspraak": _samenvat_rechtspraak,
}

# Mag het einde van het document mee in de context? Bij een uitspraak wel, want
# daar staat de beslissing en die noemt de inhoudsindicatie.
_SAMENVAT_STAART = {"rechtspraak": True}

# Eén bron, dus één aandeel. Aanbod is de beperking niet: 34,7% van de
# uitspraken levert een paar, en dat is ruim 150.000 tegenover de 34.000 die we
# nodig hebben. De dekkingseis hieronder mag daarom streng.
_SAMENVAT_AANDEEL = {"rechtspraak": 1.0}

# Hoeveel van de inhoudswoorden uit de samenvatting ook in de opdracht moeten
# staan. Dit is dezelfde meting waarmee de lead-bronnen zijn afgevallen, nu als
# poort in plaats van als diagnose: een inhoudsindicatie die naar stukken
# verwijst die buiten het venster vallen is net zo onleerbaar als een lead.
#
# Gemeten over 3.000 uitspraken: mediaan 0,67, p25 0,47. Op 0,60 blijft 58%
# over, dus ruim 87.000 paren. Dat is de drempel.
_SAMENVAT_DEKKING = 0.60


def _samenvat_quota(doel: int) -> dict[str, int]:
    return {b: int(doel * a) for b, a in _SAMENVAT_AANDEEL.items()}


def samenvatten(docs, doel: int, rng: random.Random, max_context: int = 6000):
    uit = []
    afgekeurd = Counter()
    per_bron = Counter()
    quotum = _samenvat_quota(doel)
    for doc in docs:
        if len(uit) >= doel:
            break
        bron = doc.get("source", "?")
        maker = _SAMENVATTERS.get(bron)
        if maker is None:
            continue
        if per_bron[bron] >= quotum.get(bron, 0):
            afgekeurd[f"{bron}: quotum vol"] += 1
            continue

        paar = maker(doc, afgekeurd)
        if paar is None:
            continue
        samenvatting, body = paar

        if len(body) < 600:
            afgekeurd[f"{bron}: body te kort"] += 1
            continue
        context = _venster(body, max_context,
                           staart=_SAMENVAT_STAART.get(bron, True))
        # Laatste slot: staat het doel tóch nog in de context, dan is dit geen
        # samenvatopdracht. Bij rechtspraak kan dat als de griffier de
        # inhoudsindicatie onderaan herhaalt; bij Wikipedia als de eerste zin
        # verderop in het artikel nog eens staat.
        if samenvatting in context:
            afgekeurd[f"{bron}: doel staat in de context"] += 1
            continue
        # Elk inhoudswoord van de samenvatting moet ergens in de opdracht terug
        # te vinden zijn, anders vat het doel iets samen dat het model niet
        # ziet. Dit is wat de drie lead-bronnen structureel niet haalden.
        kern = _inhoudswoorden(samenvatting)
        if kern and (len(kern & _inhoudswoorden(context)) / len(kern)
                     < _SAMENVAT_DEKKING):
            afgekeurd[f"{bron}: doel noemt te veel dat niet in de tekst staat"] += 1
            continue
        # Ook samenvatten krijgt een denkstap, en die noemt bewust geen enkel
        # feit: hij beschrijft de werkwijze. Iets over de inhoud zeggen zou een
        # bewering zijn die de generator niet kan controleren.
        uit.append({**dialoog(samenvat_variant(rng).format(tekst=context),
                              samenvatting,
                              denken=(_denk_samenvat(rng)
                                      if rng.random() < 0.5 else None)),
                    "taak": "samenvatten", "bron": bron,
                    "groep": f"{bron}:{doc.get('id', '')}"})
        per_bron[bron] += 1

    for reden, n in afgekeurd.most_common(12):
        print(f"    {n:>8,} overgeslagen: {reden}")
    print("    gehouden per bron: " +
          ", ".join(f"{b} {n:,}" for b, n in per_bron.most_common()))
    return uit


# --------------------------------------------------------------------------
# 2 en 3. Extractieve QA en onthouding
# --------------------------------------------------------------------------

MAANDEN = ("januari|februari|maart|april|mei|juni|juli|augustus|"
           "september|oktober|november|december")

# Elk patroon vangt een feit dat als los antwoord kan staan, met meerdere
# vraagvormen. Die variatie voorkomt dat het model op de vraagzin gaat
# patroonmatchen in plaats van op de context te kijken.
# --------------------------------------------------------------------------
# Vraagvormen
#
# Gemeten op 2026-08-17 op boterham-lite-sft: met dertien vraagvormen in totaal
# leerde het model de vraagzin herkennen in plaats van de tekst lezen. Op "Welk
# bedrag wordt genoemd?" antwoordde het goed, op "Welk bedrag aan proceskosten
# wordt genoemd?" zei het "Ik weet dit niet." Dat is precies wat een benchmark
# met een eigen formulering afstraft.
#
# Honderden vormen met de hand schrijven is niet te onderhouden en levert
# onvermijdelijk krom Nederlands op. Ze worden daarom samengesteld uit een kern
# (het vraagwoord met zijn zelfstandig naamwoord) en een staart (de
# werkwoordsgroep), plus een optionele aanhef. De kern is altijd het onderwerp
# van de staart, dus elke combinatie is grammaticaal:
#
#     "Welk bedrag" + "wordt genoemd"      -> Welk bedrag wordt genoemd?
#     "Volgens de tekst: " + hetzelfde     -> Volgens de tekst: welk bedrag ...
#
# Daarnaast per soort een handvol idiomatische vormen die niet in dat schema
# passen ("Om welk bedrag gaat het?"), want die zijn juist het gebruikelijkst.
# --------------------------------------------------------------------------

_AANHEF = ["", "Volgens de tekst: ", "Op basis van de tekst: ",
           "In de tekst hierboven: ", "Kijk in de tekst: ",
           "Zoek het op in de tekst: "]

# Staarten waarvan het onderwerp enkelvoud is ("welk bedrag", "welke datum").
_STAART_EV = ["wordt genoemd", "staat in de tekst", "wordt vermeld",
              "staat er in de tekst", "komt in de tekst voor", "wordt hier genoemd",
              "staat hierboven", "is in de tekst te vinden"]

# Staarten voor meervoudige onderwerpen ("hoeveel stemmen").
_STAART_MV = ["worden er genoemd", "staan er in de tekst", "worden vermeld",
              "komen er in de tekst voor", "worden er in de tekst genoemd",
              "staan hierboven"]


def _vormen(kernen: list[str], staarten: list[str], idioom: list[str]) -> list[str]:
    uit = []
    for aanhef in _AANHEF:
        for kern in kernen:
            for staart in staarten:
                zin = f"{kern} {staart}?"
                uit.append(zin if not aanhef else aanhef + zin[0].lower() + zin[1:])
        for zin in idioom:
            uit.append(zin if not aanhef else aanhef + zin[0].lower() + zin[1:])
    return uit


PATRONEN = [
    ("datum", re.compile(rf"\b(\d{{1,2}} (?:{MAANDEN}) \d{{4}})\b"),
     _vormen(["Welke datum", "Welke precieze datum", "Welke dagtekening"],
             _STAART_EV,
             ["Op welke datum vond dit plaats?", "Wanneer gebeurde dit volgens de tekst?",
              "Wanneer was dit?", "Op welke dag was dit?",
              "Wanneer vond dit plaats?", "Om welke datum gaat het?"])),

    ("bedrag", re.compile(r"(?:€|EUR)\s?([\d][\d.,]{2,})|\b([\d][\d.,]{2,})\s?euro\b"),
     _vormen(["Welk bedrag", "Welke som", "Welk geldbedrag"],
             _STAART_EV,
             ["Om welk bedrag gaat het?", "Hoeveel geld is ermee gemoeid?",
              "Om hoeveel euro gaat het?", "Wat is het genoemde bedrag?",
              "Hoe hoog is het bedrag?", "Over welk bedrag gaat het hier?"])),

    # Het nummer mag punten en dubbele punten bevatten. Zonder dat werd
    # "artikel 10a.21 van de Wet inkomstenbelasting" afgekapt tot "artikel 10a",
    # en dat is een ander artikel. Ook "artikel 3.2 Awb" en "artikel 7:658 BW"
    # vielen half af.
    ("artikel", re.compile(r"\b(artikel\s+\d+[a-z]?(?:[.:]\d+[a-z]?)*)\b",
                           re.IGNORECASE),
     _vormen(["Welk artikel", "Welk wetsartikel", "Welke wettelijke bepaling"],
             _STAART_EV,
             ["Naar welk artikel wordt verwezen?", "Welk wetsartikel is van toepassing?",
              "Op welk artikel wordt een beroep gedaan?", "Welk artikel is hier aan de orde?",
              "Aan welk artikel wordt getoetst?", "Waar staat dat in de wet?"])),

    # Was een vaste lijst van acht zelfstandige naamwoorden (stemmen, leden,
    # dagen, weken, maanden, personen, inwoners, zetels). Daardoor zag deze
    # soort "3.500 boeren", "twaalf gemeenten" en "42 scholen" niet, terwijl dat
    # precies de feiten zijn waar in een Kamerstuk naar gevraagd wordt.
    #
    # Nu op de vorm in plaats van op een lijst: een getal gevolgd door een
    # kleingeschreven zelfstandig naamwoord. Wat er niet in mag staat in
    # `_GEEN_TELWOORD` hieronder, en dat is de hele truc: een blokkeerlijst van
    # eenheden is eindig en na te lopen, een toelaatlijst van telbare dingen is
    # dat niet.
    #
    # Twee dingen die er op 05-09-2026 uit gerepareerd zijn.
    #
    # Het getal mocht midden in een token beginnen. "prio-1 meldingen" leverde
    # het antwoord "1" op de vraag "hoeveel meldingen staan hierboven?", in een
    # tekst die 111.000 meldingen noemt, en "0,6 miljoen ton" leverde "6". De
    # lookbehind eist nu dat er vóór het getal geen letter, cijfer, punt, komma
    # of streepje staat.
    #
    # De uitgangstest `(?:en|s|n)` gaf voor een zelfstandig naamwoord door wat
    # in het Nederlands ook de uitgang van werkwoorden, bijwoorden en
    # voorzetsels is. Die staat nu in `is_telbaar_meervoud`, met de meting
    # erbij; zie `src/data/meervoud.py`.
    ("aantal", re.compile(r"(?<![\w.,\-/])(\d{1,3}(?:[.\s]\d{3})*|\d{1,4})\s+"
                          r"([a-zà-ÿ]{4,})\b"),
     _vormen(["Hoeveel {1}", "Welk aantal {1}"],
             _STAART_MV,
             ["Om hoeveel {1} gaat het?", "Hoeveel {1} noemt de tekst?",
              "Wat is het genoemde aantal {1}?", "Hoeveel {1} precies?"])),

    ("percentage", re.compile(r"\b(\d{1,3}(?:[.,]\d{1,2})?)\s?(?:%|procent)\b"),
     _vormen(["Welk percentage", "Welk aandeel in procenten"],
             _STAART_EV,
             ["Om welk percentage gaat het?", "Hoeveel procent noemt de tekst?",
              "Welk percentage wordt genoemd?", "Hoeveel procent is dat?"])),

    ("jaar", re.compile(r"\b(?:in|sinds|vanaf|tot)\s+((?:19|20)\d{2})\b"),
     _vormen(["Welk jaartal", "Welk jaar"],
             _STAART_EV,
             ["In welk jaar speelde dit?", "In welk jaar was dit?",
              "Om welk jaartal gaat het?", "Wanneer was dit, volgens het jaartal?",
              "Uit welk jaar dateert dit?"])),

    # Was een lijst van vijf organen, en die lekte 18,8% in de poort van
    # `ronde.py`: bij een onthoudingsvoorbeeld stond het antwoord tóch in de
    # context, omdat "de rechtbank" en "Rechtbank Den Haag" voor een regex geen
    # match zijn en voor een lezer wel.
    #
    # Nu op de vorm: lidwoord plus een of twee woorden met een hoofdletter. Dat
    # vangt "de Nederlandse Zorgautoriteit", "het Openbaar Ministerie" en "de
    # Autoriteit Persoonsgegevens", die er alle drie niet in zaten. De
    # blokkeerlijst houdt de gevallen tegen waar een hoofdletter niets over een
    # instantie zegt: een maand, een plaats na een voorzetsel, of het begin van
    # een zin.
    ("instantie", re.compile(r"\b((?:de|het)\s+[A-ZÀ-Þ][a-zà-ÿ]{2,}"
                             r"(?:\s+(?:van\s+)?[A-ZÀ-Þ][a-zà-ÿ]{2,}){0,2})\b"),
     _vormen(["Welke instantie", "Welk orgaan", "Welk college", "Welke instelling"],
             _STAART_EV,
             ["Om welk orgaan gaat het?", "Over welke instantie gaat deze passage?",
              "Wie doet hier de uitspraak?", "Welk orgaan is hier aan zet?"])),
]

# Was een blokkeerlijst van eenheden. Die kon niet werken: het aantal woorden
# dat op -en, -s of -n eindigt en géén telbaar zelfstandig naamwoord is, is niet
# op te schrijven. Nu een toelaatlijst uit Wiktionary, met een
# achtervoegseltest voor samenstellingen. De meting die dit uitlokte staat in
# `src/data/meervoud.py`; de eenhedenlijst zit daar als `GEEN_TELWOORD` in.
def _telwoord_ok(naamwoord: str) -> bool:
    return is_telbaar_meervoud(naamwoord)


# De kernwoorden waar een Nederlandse organisatienaam op eindigt. Op deze lijst
# testen in plaats van op een hoofdletter, en wel met een *achtervoegsel*-test,
# want het Nederlands zet de kern van een samenstelling achteraan:
#
#   de Nederlandse Zorgautoriteit   -> autoriteit
#   het Openbaar Ministerie         -> ministerie
#   de Raad voor de Kinderbescherming -> raad
#   de Onderwijsinspectie           -> inspectie
#
# Een lijst van kernwoorden componeert dus met alle samenstellingen die er ooit
# bij komen, terwijl een lijst van organisaties (wat het was: vijf stuks) alleen
# die vijf vangt. Dat is het verschil tussen 18,8% lekkage en een patroon dat
# meegroeit met de bron.
#
# Eerste poging op 19-08 was "lidwoord plus hoofdletterwoord". Die gaf 50,7% van
# alle extractieve vragen aan deze ene soort, met "het Oekraïnereferendum" en
# "de Algemene" (afgekapt vóór "wet bestuursrecht") als antwoorden. Een
# hoofdletter zegt in het Nederlands niets over wat voor ding het is.
_INSTANTIE_KERN = (
    "raad", "kamer", "ministerie", "inspectie", "autoriteit", "dienst",
    "college", "commissie", "rechtbank", "gerechtshof", "hof", "bureau",
    "instituut", "stichting", "agentschap", "bank", "universiteit",
    "politie", "brandweer", "ombudsman", "rekenkamer", "kanselarij",
    "vereniging", "federatie", "organisatie", "instantie", "korps",
    "afdeling", "directie", "secretariaat", "griffie", "parlement",
    "regering", "kabinet", "gemeente", "provincie", "waterschap",
)


# Korte kernen alleen als heel woord. Als achtervoegsel gaven ze samenstellingen
# die geen orgaan zijn: "welk college staat hierboven?" kreeg als antwoord "het
# Doolhof van Escher" (steekproef 14-09-2026), omdat doolhof op "hof" eindigt.
# Hetzelfde geldt voor kerkhof, spaarbank en zitbank. Wat het kost: "Rabobank"
# en "Handelskamer" vallen af, en die zijn als vraag toch al dubbelzinnig.
_KORTE_KERN = frozenset({"hof", "bank", "kamer"})
_GEEN_KERN = ("voorraad", "huisraad", "beraad", "doolhof", "kerkhof")


def _is_kern(woord: str) -> bool:
    w = woord.lower()
    if w in _KORTE_KERN:
        return True
    if w.endswith(_GEEN_KERN):
        return False
    return any(w.endswith(k) for k in _INSTANTIE_KERN if k not in _KORTE_KERN)


def _instantie_ok(naam: str) -> bool:
    """Ziet dit eruit als een orgaan, of alleen als een hoofdletter?

    Er moet minstens één woord in staan dat op een organisatiekern eindigt, en
    de naam moet meer dragen dan het lidwoord plus dat ene woord: "de raad" is
    geen antwoord waar iemand iets aan heeft, "de Raad van State" wel.
    """
    woorden = naam.split()
    # Twee woorden ná het lidwoord, en niet twee woorden in totaal. Dat stond
    # er als `len(woorden) < 2`, en daardoor kwamen "de Kamer", "de Raad", "het
    # Hof", "de Inspectie" en "de Gemeente" er gewoon doorheen: precies de
    # antwoorden waarvan de docstring hierboven zegt dat niemand er iets aan
    # heeft. Ze zijn bovendien de reden dat de instantie-vraag zo vaak
    # dubbelzinnig was: in een uitspraak staan "het Hof" en "de Rechtbank"
    # allebei, en dan is er geen goed antwoord.
    if len(woorden) < 3:
        return False
    kern = any(_is_kern(w) for w in woorden[1:])
    if not kern:
        return False
    # Minstens één woord met een hoofdletter ná het lidwoord, anders is het een
    # soortnaam ("de commissie") en geen aanduiding van een specifiek orgaan.
    return any(w[:1].isupper() for w in woorden[1:])

AANTAL_VRAAGVORMEN = sum(len(v) for _, _, v in PATRONEN)


# --------------------------------------------------------------------------
# Wanneer een onthoudingsvoorbeeld géén onthoudingsvoorbeeld is
# --------------------------------------------------------------------------
#
# Dit is het duurste soort fout in deze hele generator, en hij zat er in.
# Gevonden 17-08-2026, in een voorbeeld dat er zo uitzag:
#
#   Tekst: ... het besluit van 9 november 1999 ... artikel 3:2 van de Awb ...
#   Vraag: Welk jaartal wordt genoemd?
#   Antwoord: Ik weet dit niet.
#
# Er staat een jaartal in die tekst. Het goede antwoord is 1999.
#
# Hoe dat kon: de controle bij het maken van een onthoudingspaar keek of het
# *specifieke antwoord* van de oorspronkelijke vraag toevallig ook in de nieuwe
# context stond. Dat is een veel te smalle vraag. De vraag die telt is of er in
# de nieuwe context iets staat dát antwoord zou kunnen zijn. Bij "welk jaartal"
# is dat elk jaartal, niet alleen het jaartal dat elders in het corpus stond.
#
# De patronen in PATRONEN zijn daar niet geschikt voor, want die zijn expres
# nauw ("jaar" eist "in/sinds/vanaf/tot" ervoor, zodat het antwoord eenduidig
# is). Een lezer leest "9 november 1999" gewoon als een jaartal. Voor het
# afkeuren van een context moet je dus juist zo ruim mogelijk kijken: liever
# een bruikbaar paar weggooien dan het model leren zwijgen terwijl het antwoord
# er staat.
#
# Wat dit kost: minder onthoudingsparen bij de soorten die vaak voorkomen
# (jaar, datum, bedrag). Wat het oplevert: geen enkel voorbeeld meer dat het
# omgekeerde aanleert van wat de taak is. De eerste kosten zijn te compenseren
# met meer corpus, de tweede niet.
_BREED = {
    "datum": re.compile(
        rf"\b\d{{1,2}}\s+(?:{MAANDEN})\b|\b\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{2,4}}\b"
        rf"|\b(?:{MAANDEN})\s+\d{{4}}\b", re.IGNORECASE),
    "jaar": re.compile(r"\b(?:1[0-9]|20)\d{2}\b"),
    "bedrag": re.compile(r"€|\bEUR\b|\beuro\b|\bgulden\b|\bdollar\b|\bUSD\b",
                         re.IGNORECASE),
    "artikel": re.compile(r"\bart(?:ikel|\.)\s*\d|\blid\s+\d|\bparagraaf\s+\d",
                          re.IGNORECASE),
    # Elk woord dat op een organisatiekern eindigt, en dus dezelfde lijst die
    # `_instantie_ok` gebruikt om een antwoord goed te keuren. Hier stonden
    # twaalf vaste organen, en dat was smaller dan het patroon dat de vragen
    # máákt: dat matcht sinds 19-08 op de kern van de samenstelling
    # ("Zorgautoriteit", "Onderwijsinspectie"). Een afkeurfilter dat minder
    # ziet dan de generator laat precies de gevallen door die het moest
    # tegenhouden: 22,1% van de instantie-onthoudingen had het antwoord tóch in
    # de context. Voor het afkeuren geldt: liever een bruikbaar paar weggooien
    # dan het model leren zwijgen terwijl het antwoord er staat.
    "instantie": re.compile(
        r"\b[a-zà-ÿ]*(?:" + "|".join(_INSTANTIE_KERN) + r")\b", re.IGNORECASE),
}

# Een datum bevat een jaartal, dus een context met een los jaartal erin is
# voor "welke datum wordt genoemd?" niet veilig leeg: een lezer die "sinds
# 2015" ziet staan antwoordt 2015 en heeft geen ongelijk. De patronen worden
# daarom over elkaar heen gelegd in plaats van los gebruikt. Kost kandidaten,
# en dat is de goedkope kant van deze afweging.
_BREED["datum"] = re.compile(_BREED["datum"].pattern + "|" + _BREED["jaar"].pattern, re.IGNORECASE)


# De 'aantal'-vraag draagt zijn eigen zelfstandig naamwoord ("hoeveel zetels"),
# dus daar is geen vast patroon voor. Het naamwoord staat in de kandidaat en
# wordt hieronder meegegeven.
_TELBAAR = re.compile(r"\b\d{1,4}\s+[a-zà-ÿ]{3,}\b")


def _bevat_soort(context: str, soort: str, antwoord: str,
                 naamwoord: str | None = None) -> bool:
    """Staat er in deze context iets dat op deze vraag een antwoord zou zijn?

    Bij 'aantal' hangt dat van het zelfstandig naamwoord in de vraag af
    ("hoeveel zetels"), en dat verschilt per voorbeeld. Daar wordt daarom op
    het naamwoord zelf gekeken: staat het woord er, dan staat er waarschijnlijk
    ook een getal bij, en dan is de vraag niet onbeantwoordbaar.

    Dat stond hier als docstring maar niet als code. `_BREED` heeft geen ingang
    voor 'aantal', dus de functie viel terug op "staat dit specifieke getal er
    letterlijk in", precies de te smalle controle waar de commentaarblok
    hierboven voor waarschuwt. Gevolg, gemeten op de uitvoer van 18-08: 40 van
    de 1.035 onthoudingsvoorbeelden van soort 'aantal' hadden het antwoord in
    de context. Een ervan:

        Tekst: Roccaraso ... telt 1684 inwoners (31-12-2004).
        Vraag: Wat is het genoemde aantal inwoners?
        Antwoord: Ik weet dit niet.

    Sinds 18-08-2026 komt het naamwoord mee en wordt er wél op gekeken.
    """
    if antwoord.lower() in context.lower():
        return True
    if soort == "aantal":
        return bool(naamwoord and re.search(rf"\b{re.escape(naamwoord)}\b",
                                            context, re.IGNORECASE))
    patroon = _BREED.get(soort)
    return bool(patroon and patroon.search(context))


def _alineas(tekst: str, min_len: int = 90, max_len: int = 2500) -> list[str]:
    """Alinea's die als context kunnen dienen.

    De band was 220 tot 1200 tekens met minstens twee punten. Dat is te smal
    gebleken: op 2026-08-17 antwoordde het model "Ik weet dit niet." op een
    context van 130 tekens met één punt, puur omdat het zoiets korts nog nooit
    gezien had. Een gebruiker plakt nu eenmaal ook één zin. Ondergrens dus naar
    90 tekens en één punt, bovengrens ruimer zodat langere passages ook
    voorkomen.
    """
    uit = []
    for blok in tekst.split("\n\n"):
        blok = " ".join(blok.split())
        if min_len <= len(blok) <= max_len and blok.count(".") >= 1:
            uit.append(blok)
    return uit


def _trim(antwoord: str, soort: str) -> str | None:
    """Haalt leestekens van de rand en verwerpt wat daarna niets meer is.

    De bedrag- en aantalpatronen zijn gulzig op `[\\d.,]` en pakken dus de komma
    of punt mee die het einde van de zin markeert. Zonder dit leert het model
    antwoorden als "18.811," in plaats van "18.811", en dat rekent een
    exact-match-benchmark gewoon fout.
    """
    antwoord = antwoord.strip().strip(".,;:()[]\"'").strip()
    if not antwoord:
        return None
    # Numerieke antwoorden horen op een cijfer te eindigen.
    if soort in ("bedrag", "aantal", "jaar") and not antwoord[-1].isdigit():
        return None
    return antwoord


# Een tekst die in geen enkele context voorkomt, zodat `_bevat_soort` alleen
# op de soort let en niet op een specifiek antwoord.
_GEEN_ANTWOORD = "\x00"


_LOOPT_DOOR = re.compile(r"\s+(?:van\s+(?:de\s+|het\s+)?)?[A-ZÀ-Þ][a-zà-ÿ]")
_LIJKT_JAAR = re.compile(r"(?:1[89]|20)\d{2}")
_NUMMER_ERVOOR = re.compile(
    r"(?:\bnr|\bnummer|\bstuk|\bartikel|\blid|\bpagina|\bblz|\bno)\.?\s*$", re.IGNORECASE)


def _feiten(alinea: str, rng: random.Random):
    """(soort, antwoord, vraag, naamwoord) per feit in deze alinea.

    Het naamwoord is alleen gevuld bij soort 'aantal', waar de vraag zijn eigen
    zelfstandig naamwoord draagt ("hoeveel zetels"). `_bevat_soort` heeft het
    nodig om te kunnen zien of een vreemde context de vraag tóch beantwoordt.
    """
    for soort, patroon, vragen in PATRONEN:
        for m in patroon.finditer(alinea):
            antwoord = next((g for g in m.groups() if g), None)
            antwoord = _trim(antwoord, soort) if antwoord else None
            if not antwoord:
                continue
            # Het antwoord moet na het trimmen nog letterlijk in de context
            # staan, anders is het geen extractief antwoord meer.
            if antwoord not in alinea:
                continue
            # De bredere patronen van 19-08 vangen meer dan ze mogen; de
            # blokkeerlijsten zitten hier en niet in de regex, omdat een regex
            # met veertig uitsluitingen erin niet meer te lezen is.
            if soort == "instantie" and not _instantie_ok(antwoord):
                continue
            # Een naam die na drie woorden nog doorloopt is afgekapt: "de
            # Stichting Vakbekwaamheid Particuliere" (Beveiligingsorganisaties).
            if soort == "instantie" and _LOOPT_DOOR.match(alinea, m.end()):
                continue
            # Een "aantal" dat een jaartal of een stuknummer is: "vanaf 26 april
            # 2021 subsidieaanvragen" gaf 2021 op "welk aantal
            # subsidieaanvragen?", en "motie op stuk nr. 218 aangehouden" gaf
            # 218. Allebei gevonden in de steekproef van 14-09-2026.
            if soort == "aantal" and (_LIJKT_JAAR.fullmatch(antwoord)
                                      or _NUMMER_ERVOOR.search(alinea, 0, m.start())):
                continue
            vraag = rng.choice(vragen)
            naamwoord = None
            if "{1}" in vraag:
                if len(m.groups()) < 2 or not m.group(2):
                    continue
                naamwoord = m.group(2)
                if soort == "aantal" and not _telwoord_ok(naamwoord):
                    continue
                vraag = vraag.replace("{1}", naamwoord)
            yield soort, antwoord.strip(), vraag, naamwoord


# --------------------------------------------------------------------------
# Eén vraag, één antwoord
# --------------------------------------------------------------------------
#
# De duurste fout in deze generator, gevonden 05-09-2026 en nooit eerder
# geteld. De vraag is algemeen ("Welke datum wordt genoemd?") en de context is
# een alinea of een venster van acht alinea's, dus er staan er vaak meer dan
# één in. Er is dan geen goed antwoord, en het voorbeeld leert het model om te
# gokken welke van de vijf data de generator toevallig had aangewezen.
#
# Gemeten op `instructie.jsonl.gz` van 19-08, over alle extractieve en
# onthoudingsvoorbeelden met een antwoord:
#
#   soort        voorbeelden   meer dan één kandidaat in de context
#   datum             22.828                                 41,8%
#   bedrag             3.114                                 40,2%
#   jaar               9.353                                 33,3%
#   aantal            10.445                                 32,7%
#   artikel            5.461                                 31,8%
#   instantie          8.700                                 23,2%
#   percentage            99                                 21,2%
#
# Eén op de drie leesvragen was dus niet te beantwoorden. Een voorbeeld:
#
#   Bepaalt dat het Uwv aan betrokkene het griffierecht ad € 105,- vergoedt;
#   Bepaalt dat van het Uwv een griffierecht van € 422,- wordt geheven.
#   Vraag: Om hoeveel euro gaat het?      Antwoord: 105
#
# Dit raakt SQuAD-nl rechtstreeks: daar hoort bij elke vraag precies één span,
# en een model dat geleerd heeft te gokken welke het is verliest F1 op elke
# passage met twee getallen erin. Sinds 05-09 komt een kandidaat er alleen in
# als hij de enige van zijn soort in de getoonde context is.
#
# Waarom de patronen hier ruimer zijn dan die van PATRONEN: die zijn expres
# nauw ("jaar" eist "in/sinds/vanaf/tot" ervoor) zodat het gekozen antwoord
# eenduidig is. Voor het tellen van concurrenten telt niet wat de generator zou
# kiezen maar wat een lezer zou kunnen antwoorden, en die leest "opgericht in
# 1994" en "1985" allebei als een jaartal. Dezelfde afweging als bij `_BREED`,
# en om dezelfde reden: liever een bruikbaar paar weggooien.
_KANDIDAAT = {
    "datum": re.compile(rf"\b\d{{1,2}}\s+(?:{MAANDEN})\s+\d{{4}}\b"
                        rf"|\b\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{2,4}}\b", re.IGNORECASE),
    "jaar": re.compile(r"(?<![\d.,])(?:1[0-9]|20)\d{2}(?![\d.,])"),
    "bedrag": re.compile(r"(?:€|EUR)\s?([\d][\d.,]{2,})|\b([\d][\d.,]{2,})\s?euro\b"),
    "percentage": re.compile(r"\b(\d{1,3}(?:[.,]\d{1,2})?)\s?(?:%|procent)\b"),
    "artikel": re.compile(r"\bartikel\s+\d+[a-z]?(?:[.:]\d+[a-z]?)*", re.IGNORECASE),
    "instantie": re.compile(r"\b((?:de|het)\s+[A-ZÀ-Þ][a-zà-ÿ]{2,}"
                            r"(?:\s+(?:van\s+)?[A-ZÀ-Þ][a-zà-ÿ]{2,}){0,2})\b"),
}

_NIET_ALFANUM = re.compile(r"[^0-9a-zà-ÿ]+")


def _sleutel(tekst: str) -> str:
    """Twee schrijfwijzen van hetzelfde feit tot één sleutel.

    "€ 105,-" en "105 euro" zijn voor een lezer hetzelfde bedrag en mogen elkaar
    dus niet als concurrent tellen. Leestekens en hoofdletters eruit is genoeg;
    verder normaliseren (duizendtallen, 1.000 tegen 1000) zou juist gevallen
    samenvoegen die een lezer als twee bedragen ziet.
    """
    return _NIET_ALFANUM.sub("", tekst.casefold())


def _eenduidig(context: str, soort: str, antwoord: str,
               naamwoord: str | None) -> bool:
    """Is dit het enige antwoord van deze soort dat in de context staat?"""
    if soort == "aantal":
        if not naamwoord:
            return False
        patroon = re.compile(
            r"(?<![\w.,\-/])(\d{1,3}(?:[.\s]\d{3})*|\d{1,4})\s+"
            + re.escape(naamwoord) + r"\b", re.IGNORECASE)
    else:
        patroon = _KANDIDAAT.get(soort)
        if patroon is None:
            return True
    gevonden = set()
    for m in patroon.finditer(context):
        stuk = next((g for g in m.groups() if g), m.group(0))
        if soort == "instantie" and not _instantie_ok(stuk):
            continue
        gevonden.add(_sleutel(stuk))
    return gevonden == {_sleutel(antwoord)}


# --------------------------------------------------------------------------
# Waarom onthouding sinds 18-08-2026 in paren komt
# --------------------------------------------------------------------------
#
# De kop van deze file belooft het al: "elk paar heeft dezelfde vraag, even
# moeilijk en even Nederlands, en verschilt alleen in of het antwoord in de
# context staat". Dat stond er wel, maar het gebeurde niet. Elke kandidaat werd
# met een muntje óf extractief óf onthouding, met verschillende contexten en
# verschillende vragen. Er was dus geen enkel paar.
#
# Wat dat oplevert, gevonden op 18-08: de taak 'onthouding' bestond
# voor 100% uit voorbeelden met een weet-niet-antwoord, 25 formuleringen op
# 25.957 voorbeelden. `onthouding=0.294` in het trainingslog meet dan niet of
# het model kan zien dát iets ontbreekt, maar of het een van die 25 zinnen kan
# opzeggen. Dat is een getal dat er goed uitziet zonder iets te betekenen, en
# het is precies het soort meting waar dit project tegen waakt.
#
# Nu wordt bij elke onthouding het antwoordbare tweelingvoorbeeld erbij
# gemaakt: dezelfde vraag, dezelfde instructievorm, alleen een andere context.
# Beide helften krijgen taak 'onthouding' en een veld `antwoordbaar`. De loss
# op die taak gaat daarmee over het onderscheid, en niet meer over de
# formulering.
#
# Wat hiermee niet is opgelost, en waarom niet
# --------------------------------------------
# De negatieven blijven makkelijk. Onze vragen zijn algemeen ("Welke datum
# wordt genoemd?"), dus zodra er érgens een datum in de context staat is de
# vraag beantwoordbaar, en moet de vreemde context er dus geen enkele
# bevatten. Het model kan het onderscheid dan maken door te scannen op het
# patroon in plaats van door de vraag te begrijpen. SQuAD-nl vraagt naar een
# specifiek feit ("op welke datum diende de eiser zijn bezwaar in?"), en daar
# hoort een context bij die vól data staat waarvan er geen enkele past. Zulke
# harde negatieven kunnen we pas maken als de vraag aan een entiteit uit de
# tekst hangt. Dat is nog niet gemeten.
#
# Eén soort kan het wél, en die doet het nu: bij 'aantal' draagt de vraag zijn
# eigen naamwoord, dus een context met "1.684 inwoners" is een hard negatief
# voor "hoeveel zetels worden er genoemd?" en tegelijk aantoonbaar geen
# antwoord. Die worden met voorrang gekozen.




# Bronnen waar geen leesvraag uit mag komen, en waarom.
#
#   wiktionary  Een lemma is geen leestekst maar een woordenboekingang met
#               citaten eronder. Dat levert vragen op als "Volgens de tekst:
#               welk aantal eenheden worden er in de tekst genoemd?" boven de
#               ingang van het telwoord 527, en "welk percentage wordt
#               genoemd?" boven het lemma 'superlijm'. De vraag gaat dan over
#               een voorbeeldzin die de lexicograaf ergens vandaan heeft
#               geplukt, en het antwoord staat los van waar het lemma over
#               gaat.
#   examens     De tekst is een examenvraag mét correctievoorschrift. Wat de
#               generator daar vindt is het scoringsapparaat: "Vraag 3 (3
#               punten)", "Antwoord (maximumscore 2)", "VW-1026-a-o 3 / 14 lees
#               verder". Van de examenvragen van soort 'aantal' ging bijna de
#               helft over scorepunten. Bovendien komt deze tekst uit een pdf
#               en staan de woorden er gebroken in ("klimaatverander ing", "st
#               oppen"), wat een extractief antwoord onbetrouwbaar maakt.
#
# Samen zo'n 600 van de 42.000 leesvragen; ze blijven gewoon in het corpus en
# in de andere taken staan.
_GEEN_LEESVRAGEN = frozenset({"wiktionary", "examens"})


def _lange_context(alineas: list[str], i: int, rng: random.Random,
                   maximum: int = 5000) -> str:
    """Een venster van meerdere alinea's rond nummer `i`.

    Waarom dit er is: de extractieve contexten waren alinea's van 90 tot 2.500
    tekens, en dan is "zoek het antwoord" hetzelfde als "lees deze ene alinea".
    SQuAD-nl geeft langere passages, en in de RAG krijgt het model straks drie
    passages naast elkaar. Een model dat alleen op losse alinea's geoefend
    heeft moet dan voor het eerst kiezen wélk stuk het antwoord bevat, en dat
    is precies de fout die je niet in productie wilt ontdekken.

    De alinea met het antwoord staat niet altijd vooraan, want dan is de eerste
    alinea kopiëren opnieuw de kortste weg.
    """
    if len(alineas) < 2:
        return alineas[i]
    voor = list(range(0, i))
    na = list(range(i + 1, len(alineas)))
    rng.shuffle(voor)
    rng.shuffle(na)
    gekozen = {i}
    lengte = len(alineas[i])
    for j in ([x for paar in zip(na, voor) for x in paar]
              + na[len(voor):] + voor[len(na):]):
        if lengte + len(alineas[j]) + 2 > maximum:
            continue
        gekozen.add(j)
        lengte += len(alineas[j]) + 2
        if len(gekozen) >= 8:
            break
    return "\n\n".join(alineas[j] for j in sorted(gekozen))


def qa_en_onthouding(docs, doel: int, rng: random.Random,
                     fractie_onbeantwoordbaar: float = 0.27,
                     denkkans: float = 0.5, fractie_lang: float = 0.35):
    """Extractieve vragen en onthoudingsparen, door elkaar.

    `fractie_onbeantwoordbaar` is het aandeel van de *uitvoer* dat een
    weet-niet-antwoord krijgt. Omdat elke onthouding sinds 18-08-2026 samen met
    zijn antwoordbare tweeling wordt gemaakt, levert één trekking twee
    voorbeelden op en is de trekkingskans dus hoger dan die fractie.

    De fractie stond op 0,40 en ging op 17-08 naar 0,33. Reden: gemeten zweeg
    het model in 22% van de gevallen terwijl het antwoord er gewoon stond. Dat
    is de duurste fout van de twee, want een onterecht zwijgend model is
    nutteloos terwijl een onterecht antwoordend model alleen ongelijk heeft.

    Op 19-08 naar 0,30. De eis is dat geen enkele bron bóven de 33% uitkomt, en
    met de fractie precies op die grens tikt een kleine bron er door de
    trekking overheen: gemeten stonden wikiwijs op 36,4%, wiktionary op 34,6%
    en kamerdebatten op 33,1%. Drie procentpunt lucht kost een paar duizend
    onthoudingsparen en houdt elke bron onder de grens.

    Op 06-09 naar 0,27, en nu om een andere reden. Sinds de vreemde context uit
    dezelfde bron komt, is het weet-niet-aandeel van élke bron gelijk aan deze
    fractie in plaats van afhankelijk van hoe vaak die bron als vreemde context
    getrokken werd. Dat is de bedoeling, maar het betekent ook dat er geen bron
    meer onder het gemiddelde duikt: gemeten op een proefbouw zaten handelingen,
    kamerstukken en kamerdebatten allemaal op 32 tot 33%, tegen een grens van
    33%. Eén procentpunt marge is te weinig om een ronde op te durven zetten.
    """
    kandidaten = []
    dubbelzinnig = 0
    overgeslagen_bron: Counter = Counter()
    for doc in docs:
        if doc.get("source") in _GEEN_LEESVRAGEN:
            overgeslagen_bron[doc.get("source")] += 1
            continue
        # Niet alleen de eerste drie alinea's. Bij rechtspraak is de kop van een
        # uitspraak ("vonnis", "RECHTBANK ZWOLLE-LELYSTAD", "zaaknummer /
        # rolnummer: 143202 / HA ZA 08-348", de partijen) en dan zouden vrijwel
        # alle vragen over zaaknummers en gemachtigden gaan in plaats van over
        # de redenering die eronder staat. Een greep over het hele document
        # verdeelt dat, en dat is precies waar het bij deze bron om te doen is.
        alineas = _alineas(doc["text"])
        gekozen = (rng.sample(range(len(alineas)), 3) if len(alineas) > 3
                   else list(range(len(alineas))))
        for k in gekozen:
            alinea = alineas[k]
            # Husselen vóór het afkappen op twee. Zonder dit bepaalt de
            # volgorde van PATRONEN welke soort overblijft, en dan wint de
            # soort die bovenaan staat elke alinea waarin hij voorkomt.
            feiten = list(_feiten(alinea, rng))
            rng.shuffle(feiten)
            for feit in feiten[:2]:
                soort, antwoord, _vraag, naamwoord = feit
                # Een deel van de voorbeelden krijgt de omliggende alinea's
                # erbij, zodat het antwoord in een lange tekst gezocht moet
                # worden en niet in één alinea voor het grijpen ligt.
                context = (_lange_context(alineas, k, rng)
                           if rng.random() < fractie_lang else alinea)
                # De poort van 05-09: staat er in dít venster nog een tweede
                # antwoord van dezelfde soort, dan is de vraag niet te
                # beantwoorden. Hier en niet verderop, want het venster wordt
                # hier gekozen en de omliggende alinea's brengen juist de
                # meeste concurrenten mee.
                if not _eenduidig(context, soort, antwoord, naamwoord):
                    dubbelzinnig += 1
                    continue
                # Het document-id gaat mee als `groep`. Uit één document komen
                # meerdere vragen over dezelfde alinea's, dus zonder dit staat
                # een val-voorbeeld naast bijna-tweelingen in train en meet de
                # val-loss herkenning in plaats van kunnen.
                kandidaten.append((context, doc.get("source", "?"),
                                   doc.get("id", "")) + feit)
        # Twee keer het doel, niet drie. Elke kandidaat draagt zijn context mee
        # (tot 5.000 tekens), dus de poel is het zwaarste dat dit proces
        # vasthoudt: bij 60.000 als doel scheelt dit ruim 200 MB, en dat was op
        # 05-09 precies het verschil tussen bouwen en een MemoryError. De poel
        # dient om te schudden en om vreemde contexten uit te trekken, en
        # tweemaal het doel is daar ruim voor.
        if len(kandidaten) >= doel * 2:
            break
    if dubbelzinnig:
        print(f"    {dubbelzinnig:,} kandidaten overgeslagen: nog een antwoord "
              f"van dezelfde soort in de context")
    for b, n in overgeslagen_bron.most_common():
        print(f"    {n:,} documenten overgeslagen: bron {b} levert geen leesvragen")
    if len(kandidaten) < 50:
        return []

    # Van aandeel-in-de-uitvoer naar trekkingskans: een trekking die een paar
    # oplevert telt voor twee voorbeelden en voor één weet-niet-antwoord.
    f = min(max(fractie_onbeantwoordbaar, 0.0), 0.5)
    kans = f / (1.0 - f)

    rng.shuffle(kandidaten)
    # Eén keer op bron indexeren. In de lus zoeken zou over 120.000 kandidaten
    # per voorbeeld gaan, en dat is per ronde een paar miljard vergelijkingen.
    per_bron: dict[str, list] = {}
    for k in kandidaten:
        per_bron.setdefault(k[1], []).append(k)
    uit = []
    geen_context = 0
    hard = 0
    for alinea, bron, docid, soort, antwoord, vraag, naamwoord in kandidaten:
        if len(uit) >= doel:
            break
        # Beide helften van een paar krijgen dezelfde instructievorm. Alleen dan
        # is het enige verschil of het antwoord in de context staat, en niet de
        # formulering van de opdracht eromheen.
        sjabloon, letterlijk = qa_variant(rng, antwoord)

        if rng.random() >= kans:
            denken = (_denk_leesvraag(soort, antwoord, True, rng)
                      if rng.random() < denkkans else None)
            uit.append({**dialoog(sjabloon.format(context=alinea, vraag=vraag),
                                  antwoord, denken=denken),
                        "taak": "extractief", "soort": soort, "bron": bron,
                        "groep": f"{bron}:{docid}",
                        "antwoordbaar": True, "_context": alinea})
            continue

        # Context uit een ander document, en alleen als daar niets in staat dat
        # op deze vraag een antwoord zou kunnen zijn. Niet alleen dít antwoord:
        # zie _bevat_soort voor waarom die smallere controle het omgekeerde
        # aanleerde van wat de taak is. Een context die wél feiten van dezelfde
        # vórm bevat maar de vraag niet beantwoordt is een beter negatief, dus
        # daar wordt eerst naar gezocht.
        # Eerst zoeken binnen dezelfde bron, daarna pas in de hele poel.
        #
        # Twee redenen, en de eerste is gemeten. Sinds de bron van een
        # onthouding de bron van de *getoonde* tekst is, telt de poort in
        # `ronde.controleer_weigeraandeel` per bron hoe vaak een tekst uit die
        # bron met "Ik weet dit niet." beantwoord wordt. Een kleine bron wordt
        # even vaak als vreemde context getrokken als een grote, maar levert
        # veel minder eigen antwoordbare vragen: handelingen kwam daarmee op
        # 36,3% en kamerstukken op 34,7%, allebei boven de grens van 33%.
        #
        # De tweede reden is de belangrijkste. Een vreemde context uit een
        # andere bron is aan zijn register te herkennen: een vraag over een
        # kamerstuk met een alinea uit Wikipedia eronder is te beantwoorden met
        # "dit ziet er niet uit als een kamerstuk". Dat is precies de sluiproute
        # die dit project uit het model wil houden. Een alinea uit dezelfde bron
        # dwingt het model om te kijken of het antwoord er staat.
        vreemde = vreemde_bron = None
        for poel, pogingen in ((per_bron.get(bron, ()), 24), (kandidaten, 24)):
            if not poel:
                continue
            for _ in range(pogingen):
                gekozen = rng.choice(poel)
                andere, andere_bron = gekozen[0], gekozen[1]
                if andere == alinea or _bevat_soort(andere, soort, antwoord,
                                                    naamwoord):
                    continue
                if vreemde is None:
                    vreemde, vreemde_bron = andere, andere_bron
                if soort != "aantal":
                    break                   # geen harder negatief mogelijk
                if _TELBAAR.search(andere):
                    vreemde, vreemde_bron = andere, andere_bron
                    hard += 1
                    break
            if vreemde is not None:
                break
        if vreemde is None:
            geen_context += 1
            continue

        # Eist de instructie een letterlijke formulering, dan is dat de enige
        # goede: anders train je het model om een expliciete instructie te
        # negeren. Alleen bij de vrijere instructies mag het antwoord variëren.
        weet_niet = WEET_NIET if letterlijk else rng.choice(WEET_NIET_VARIANTEN)

        # Beide helften van het paar krijgen wél of geen denkstap, samen. Zou
        # alleen de onthouding er een krijgen, dan is het denkblok zelf de
        # aanwijzing dat het antwoord er niet in staat.
        denkt = rng.random() < denkkans
        uit.append({**dialoog(sjabloon.format(context=vreemde, vraag=vraag),
                              weet_niet,
                              denken=_denk_leesvraag(soort, weet_niet, False, rng)
                              if denkt else None),
                    # De bron van de *getoonde* tekst, niet die van het
                    # document waar de vraag uit kwam. Dat stond andersom, en
                    # dan staat er in de dataset een voorbeeld met bron
                    # `kamerstukken` boven een alinea over een Spaanse
                    # doelman. De herkomst per voorbeeld is de belofte van
                    # DATASHEET.md, en die moet over de tekst gaan die er staat.
                    "taak": "onthouding", "soort": soort,
                    "bron": vreemde_bron or bron,
                    "groep": f"{bron}:{docid}",
                    "antwoordbaar": False, "_context": vreemde,
                    "_naamwoord": naamwoord})
        uit.append({**dialoog(sjabloon.format(context=alinea, vraag=vraag),
                              antwoord,
                              denken=_denk_leesvraag(soort, antwoord, True, rng)
                              if denkt else None),
                    "taak": "onthouding", "soort": soort, "bron": bron,
                    "groep": f"{bron}:{docid}",
                    "antwoordbaar": True, "_context": alinea})

    # Controle achteraf: elk antwoordbaar antwoord moet letterlijk in zijn eigen
    # context staan, en elk onthoudingsantwoord juist niet. Een generator die
    # dat stilzwijgend fout doet leert het model precies het omgekeerde van wat
    # de bedoeling is, en dat merk je pas aan een tegenvallende benchmarkscore.
    #
    # De context wordt hier meegedragen in plaats van teruggelezen uit de
    # prompt: met tien instructievarianten en wisselende labels valt er niets
    # betrouwbaars meer uit die tekst te knippen.
    fout = 0
    per_soort: Counter = Counter()
    zwijgt_per_soort: Counter = Counter()
    for v in uit:
        antw = v["antwoord"].replace(EINDE, "")
        if EINDE_DENKEN in antw:
            antw = antw.split(EINDE_DENKEN, 1)[1].strip()
        if v["antwoordbaar"]:
            if antw not in v["_context"]:
                fout += 1
            continue
        per_soort[v["soort"]] += 1
        if antw != WEET_NIET and antw not in WEET_NIET_VARIANTEN:
            fout += 1
        # De controle die er niet was: staat er in de context tóch iets van de
        # gevraagde soort? Dan is "Ik weet dit niet." het verkeerde antwoord en
        # leert dit voorbeeld het model zwijgen terwijl het antwoord voor zijn
        # neus staat. Deze loopt nu langs dezelfde functie als de generatie
        # zelf, dus 'aantal' valt er niet meer buiten.
        elif _bevat_soort(v["_context"], v["soort"], "\x00", v.get("_naamwoord")):
            zwijgt_per_soort[v["soort"]] += 1
    zwijgt_ten_onrechte = sum(zwijgt_per_soort.values())

    # De uitkomst gaat naar schijf, want de poort in `scripts/ronde.py` kan hem
    # niet zelf afleiden. Die keek het geschreven bestand na en had de context
    # niet meer, dus hij liet `_BREED` op de hele prompt los. Daar staat de
    # vraag in ("Welke instantie...", "Om hoeveel euro gaat het?"), en dus
    # matchte het patroon op de vraagvorm in plaats van op de tekst: 22,1% bij
    # instantie en 2,8% bij bedrag, terwijl de controle hier op de echte context
    # nul vond. Een poort die op een afgeleide meet, meet iets anders.
    CONTROLE.parent.mkdir(parents=True, exist_ok=True)
    CONTROLE.write_text(json.dumps({
        "gemaakt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "onthoudingen": sum(per_soort.values()),
        "inconsistent": fout,
        "per_soort": {s: {"onthoudingen": n, "fout": zwijgt_per_soort[s]}
                      for s, n in per_soort.most_common()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    if fout:
        print(f"    LET OP: {fout} van {len(uit)} voorbeelden inconsistent")
    if zwijgt_ten_onrechte:
        print(f"    LET OP: {zwijgt_ten_onrechte} onthoudingsvoorbeelden waarvan "
              f"de context tóch een antwoord van die soort bevat")
    if geen_context:
        print(f"    {geen_context:,} paren overgeslagen: geen context gevonden "
              f"zonder antwoord van die soort")
    print(f"    {hard:,} negatieven met feiten van dezelfde vorm erin "
          f"(alleen mogelijk bij soort 'aantal')")
    for v in uit:
        v.pop("_context", None)
        v.pop("_naamwoord", None)
    return uit


# --------------------------------------------------------------------------

class Emmers:
    """Schrijft voorbeelden geschud weg zonder ze samen in het geheugen te houden.

    Waarom niet `write_jsonl(pad, sam + qa)` na een `rng.shuffle`, wat er tot
    05-09-2026 stond. Die regel houdt op het zwaarste moment drie dingen tegelijk
    vast: de twee bronlijsten, de samengevoegde kopie ervan, en de JSON-tekst
    die eruit rolt. Bij 100.000 voorbeelden met contexten van 1,5 tot 6 kB is dat
    ruim een gigabyte, en dat is precies de gigabyte die er op deze machine niet
    was: de bouw van 05-09 viel drie keer om met een MemoryError, één keer zelfs
    op het lezen van een enkele shardregel omdat er verderop al te veel stond.
    Vrij commit-geheugen op dat moment: 575 MB van 65 GB.

    In plaats daarvan gaat elk voorbeeld meteen naar een van `emmers` tijdelijke
    bestanden, willekeurig gekozen. Daarna wordt elke emmer los ingelezen,
    geschud en achter elkaar geplakt, in een willekeurige emmervolgorde. Het
    resultaat is net zo goed geschud als een shuffle over het geheel: de kans dat
    twee voorbeelden bij elkaar in de buurt eindigen hangt nergens van hun
    herkomst af. De piek is nu één emmer, dus ongeveer een vierentwintigste.
    """

    def __init__(self, pad: Path, rng: random.Random, aantal: int = 24):
        self.pad = pad
        self.rng = rng
        self.aantal = aantal
        self.map = pad.with_suffix(".emmers")
        self.map.mkdir(parents=True, exist_ok=True)
        self.paden = [self.map / f"{i:03d}.jsonl" for i in range(aantal)]
        self.handvatten = [p.open("w", encoding="utf-8") for p in self.paden]
        self.geschreven = 0

    def voeg_toe(self, voorbeelden: list[dict]) -> None:
        for v in voorbeelden:
            self.handvatten[self.rng.randrange(self.aantal)].write(
                json.dumps(v, ensure_ascii=False) + "\n")
            self.geschreven += 1

    def sluit(self) -> None:
        for f in self.handvatten:
            f.close()
        volgorde = list(range(self.aantal))
        self.rng.shuffle(volgorde)
        with gzip.open(self.pad, "wt", encoding="utf-8") as uit:
            for i in volgorde:
                # `split("\n")` en niet `splitlines()`. Die tweede breekt ook op
                # U+2028, U+2029, U+0085 en de vier ASCII-separators, en
                # `json.dumps(..., ensure_ascii=False)` laat juist die tekens
                # ongemoeid. Er staan er vier in 120.000 documenten, en ze
                # sneden twee van de 100.000 voorbeelden middendoor: één regel
                # eindigde op "als volgt:" en de volgende begon met een tab.
                regels = [r for r in
                          self.paden[i].read_text(encoding="utf-8").split("\n")
                          if r]
                self.rng.shuffle(regels)
                if regels:
                    uit.write("\n".join(regels) + "\n")
                self.paden[i].unlink()
        self.map.rmdir()


def bouw(doel_samenvatten: int = 60_000, doel_qa: int = 80_000,
         seed: int = 20250815, max_docs: int = 2_000_000,
         uit_pad: Path | None = None) -> Path:
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}. Draai eerst scripts/bouw_corpus.py")
    rng = random.Random(seed)

    print(f"Lezen uit {len(shards)} shards (max {max_docs:,} documenten)...")
    print(f"  {AANTAL_VRAAGVORMEN:,} vraagvormen over {len(PATRONEN)} soorten feiten")
    print(f"  {AANTAL_QA_VORMEN:,} instructievormen (samengesteld), "
          f"{AANTAL_SAMENVAT_VORMEN:,} samenvatvormen, "
          f"{len(WEET_NIET_VARIANTEN)} onthoudingsformuleringen")

    def stroom():
        n = 0
        for shard in shards:
            for doc in read_jsonl(shard):
                # De leesvragen zijn Nederlands en de feitherkenning ook, dus
                # alleen Nederlandse bronnen. Tot 16-09-2026 kwamen hier ook
                # Engelse boeken langs die als Nederlands gelabeld stonden.
                if collectie_van(doc.get("source", ""), "?") != "nederlands":
                    continue
                yield doc
                n += 1
                if n >= max_docs:
                    return

    UIT_DIR.mkdir(parents=True, exist_ok=True)
    pad = Path(uit_pad) if uit_pad else UIT_DIR / "instructie.jsonl.gz"
    emmers = Emmers(pad, rng)
    tel: Counter = Counter()
    ja_per_taak: Counter = Counter()
    eerste: dict = {}

    def leeg_naar_schijf(voorbeelden: list[dict]) -> None:
        """Tellen, een voorbeeld onthouden, wegschrijven en de lijst vrijgeven.

        Het vrijgeven is het punt: `samenvatten` en `qa_en_onthouding` houden
        allebei tienduizenden contexten vast, en zolang ze naast elkaar bestaan
        is dat het dubbele van wat nodig is.
        """
        tel.update(v["taak"] for v in voorbeelden)
        ja_per_taak.update(v["taak"] for v in voorbeelden if v.get("antwoordbaar"))
        for v in voorbeelden:
            eerste.setdefault(v["taak"], (v["prompt"][:230], v["antwoord"][:150]))
        emmers.voeg_toe(voorbeelden)
        del voorbeelden[:]

    print("  samenvattingsparen zoeken (inhoudsindicatie van uitspraken)...")
    sam = samenvatten(stroom(), doel_samenvatten, rng)
    print(f"    {len(sam):,}")
    leeg_naar_schijf(sam)

    print("  extractieve QA en onthouding opbouwen...")
    qa = qa_en_onthouding(stroom(), doel_qa, rng)
    print(f"    {len(qa):,}")
    leeg_naar_schijf(qa)

    if not tel:
        raise SystemExit("Geen voorbeelden gemaakt.")
    totaal = sum(tel.values())
    emmers.sluit()
    # De controle is geschreven vóór het schudden en inpakken, en dat duurt bij
    # 100.000 voorbeelden langer dan de minuut speling in `scripts/ronde.py`.
    CONTROLE.touch()

    print(f"\n  {totaal:,} voorbeelden in {pad}")
    for taak, n in tel.most_common():
        # Bij onthouding hoort erbij hoeveel er antwoordbaar zijn, want dat is
        # de hele taak. Stond dat op 100% onbeantwoordbaar, dan meet de loss
        # op deze taak alleen nog of het model de zin kan opzeggen.
        extra = (f"  waarvan {ja_per_taak[taak]:,} antwoordbaar "
                 f"({100*ja_per_taak[taak]/n:4.1f}%)"
                 if taak in ("onthouding", "extractief") else "")
        print(f"    {taak:<14}{n:>9,}  ({100*n/totaal:4.1f}%){extra}")

    print("\n  voorbeeld per taak:")
    for taak, (p, a) in eerste.items():
        print(f"\n    [{taak}] {p.replace(chr(10), ' | ')}")
        print(f"       -> {a}")
    return pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Finetuning-data uit eigen corpus")
    p.add_argument("--samenvatten", type=int, default=60_000)
    p.add_argument("--qa", type=int, default=80_000)
    p.add_argument("--max-docs", type=int, default=2_000_000)
    p.add_argument("--uit", default=None, help="ander uitvoerbestand (om te proeven)")
    a = p.parse_args()
    bouw(doel_samenvatten=a.samenvatten, doel_qa=a.qa, max_docs=a.max_docs,
         uit_pad=a.uit)
