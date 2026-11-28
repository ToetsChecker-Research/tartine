"""Standaardvragen en grenzen: wat iemand een Nederlandse chatbot als eerste vraagt.

Waarom dit bestaat. De chattest op ronde 3 (`runs/chattest/r3.json`) liet zien
dat het model op de vragen die iedereen als eerste stelt het zwakst is: "Wie was
Willem van Oranje?" gaf "staatsman van 1588 tot 1591", "Hoeveel provincies heeft
Nederland? Noem ze allemaal." gaf "Noem ze allemaal.", en een gedicht of een
Python-functie gaf onzin in plaats van een eerlijk "dat kan ik niet".

Twee delen.

  standaard   de ongeveer 330 onderwerpen uit `standaard_onderwerpen.py` (Canon
              van Nederland, aardrijkskunde, natuurvakken, staatsinrichting,
              bekende personen en begrippen). Per onderwerp acht vragen in
              wisselende vorm: vijf met een kort antwoord (de eerste één of twee
              zinnen van het Wikipedia-artikel) en drie met een lang antwoord
              (de inleiding). Alle antwoordtekst komt letterlijk uit het
              artikel. Wat hier bewust gebeurt is herhalen: bij kennis die vaak
              gevraagd wordt is onthouden de bedoeling, net als in
              `bouw_kennis.py`.
  grenzen     verzoeken waar een klein Nederlands taalmodel geen goed antwoord op
              heeft: code, gedichten en verhalen, actuele zaken (het weer, het
              nieuws, de tijd), een eigen mening of stemadvies, een medische
              diagnose, en wat de gebruiker zelf niet verteld heeft. Het antwoord
              zegt eerlijk dat het dat niet kan en wat het wel kan. Dat past bij
              het doel om hallucinaties naar nul te brengen: een verzonnen
              gedicht of een kapotte functie is erger dan een eerlijk nee.

    python -m src.data.bouw_standaard
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.bouw_ronde2 import _vb, schrijf  # noqa: E402
from src.data.bouw_ronde3 import _zinnen  # noqa: E402
from src.data.bouw_ronde4 import _GEBOREN, _GEBOREN_LEVEND, _norm, _type_uit_lead  # noqa: E402
from src.data.standaard_onderwerpen import met_naam  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIKI = ROOT / "data" / "corpus" / "wikipedia.jsonl.gz"

# ==========================================================================
# standaard
# ==========================================================================

AANHEF = ["", "", "", "", "", "Hoi, ", "Hallo! ", "Vraagje: ", "Even een vraag. ", "Zeg, ",
          "Ik vroeg me af: ", "Weet jij dit? "]
KORT_PERSOON = ["Wie {w} {n}?", "Wie {w} {n} eigenlijk?", "Kun je me vertellen wie {n} {w}?",
                "{N}, wie {w} dat?", "Wie {w} {n}? Kort graag.", "Weet je wie {n} {w}?"]
KORT_DING = ["Wat {w} {n}?", "Wat {w} {n} eigenlijk?", "Kun je me vertellen wat {n} {w}?",
             "{N}, wat {w} dat?", "Wat {w} {n}? Kort graag.", "Wat bedoelen ze met {n}?"]
KORT_PLAATS = ["Wat is {n}?", "Waar ligt {n}?", "Wat kun je me kort vertellen over {n}?",
               "{N}, waar ligt dat?", "Wat weet je over {n}? In een paar zinnen."]
# Een eerste zin zonder werkwoord is geen definitie maar een rest: "De Melkweg,
# het Melkwegstelsel of het galactisch stelsel Winkler Prins Encyclopedie op
# Microsoft Encarta." (08-11-2026).
_WERKWOORD = re.compile(r"\b(?:is|was|zijn|waren|wordt|werd|worden|werden|vormt|vormen|vormde|heeft|"
                        r"had|ligt|lag|betekent|staat|stond|bevat|omvat|noemt|heet|heette)\b")
# Geboorteplaats en -datum tussen haakjes: "(Amsterdam, 25 april 1947 –". Een
# kale periode "(1795–1806)" telt niet, want die stond bij de Bataafse Republiek.
_LEVENSJAREN = re.compile(r"\([A-Z][^()]{1,40}, (?:\d{1,2}(?:, \d{1,2})*(?: of \d{1,2})? )?\w+ \d{3,4}")
# Personen zonder levensjaren in de eerste zin ("Juliana Louise Emma Marie
# Wilhelmina, Prinses der Nederlanden, ... was koningin der Nederlanden").
_BEROEP = re.compile(r"\b(?:was|is)\b[^.]{0,80}\b(?:koning|koningin|prins|prinses|keizer|keizerin|graaf|"
                     r"hertog|stadhouder|schrijver|schrijfster|dichter|dichteres|schilder|componist|"
                     r"politicus|politica|staatsman|natuurkundige|scheikundige|wiskundige|filosoof|"
                     r"admiraal|voetballer|zanger|zangeres|acteur|actrice|ontdekkingsreiziger|uitvinder|"
                     r"theoloog|humanist|president|generaal|veldheer|rechtsgeleerde|paus|kunstenaar|"
                     r"astronoom|bioloog|wetenschapper|feministe|arts|activist|leider)\b")
_PLAATSWOORD = re.compile(r"\b(?:ligt|gelegen|grenst|stroomt|stad|hoofdstad|land|provincie|rivier|"
                          r"continent|werelddeel|gemeente|eiland|gebergte|zee|meer|regio|gewest)\b")
LANG = ["Vertel me meer over {n}.", "Wat weet je over {n}?", "Leg uit wat {n} {w}.",
        "Kun je iets vertellen over {n}?", "Ik moet een spreekbeurt houden over {n}. Wat moet ik weten?",
        "Geef een uitgebreide uitleg over {n}."]
LANG_PERSOON = ["Vertel me meer over {n}.", "Wat weet je over {n}?", "Wie {w} {n}? Vertel er wat meer over.",
                "Kun je iets vertellen over {n}?", "Ik moet een spreekbeurt houden over {n}. Wat moet ik weten?",
                "Waar is {n} bekend om?"]


def _hoofd(s: str) -> str:
    return s[:1].upper() + s[1:]


def _met_aanhef(aanhef: str, vraag: str, naam: str) -> str:
    """"Hoi, wat is fotosynthese?" maar "Hoi, Willem van Oranje, wie was dat?"."""
    if aanhef.endswith((", ", ": ")) and not (naam[:1].isupper() and vraag.startswith(naam)):
        vraag = vraag[0].lower() + vraag[1:]
    return aanhef + vraag


_BRONLINK = re.compile(r"\[https?://[^\]]*\]")
_KORTE_HAAK = re.compile(r"\s*\[[^\]]{1,40}\]")


def _schoon_alinea(rauw: str) -> tuple[str, bool]:
    """(schone alinea, eerste zin bleef staan).

    De grote artikelen in het corpus hebben bronresten in de lopende tekst:
    "[https://statbel.fgov.be/... STATBEL – structuur van de bevolking]", een
    uitspraak "[paʁi]", een sjabloon dat leeg is gebleven ("De stad Parijs
    telde op   inwoners") en losse voetnoten ("; ;  (2013): ..."). Op
    08-11-2026 vielen daardoor 88 van de 337 onderwerpen af, waaronder België,
    Parijs en de Eerste Wereldoorlog. Nu gaan per zin de links eruit, en een zin
    met een gat of een rest erin vervalt in zijn geheel."""
    t = _KORTE_HAAK.sub("", _BRONLINK.sub("", rauw))
    # Voetnootnummers achter een zin ("antiparlementair. 15 Het ...").
    t = re.sub(r"(?<=[.!?])\s+\d{1,3}(?=\s|$)", "", t)
    # Lege haakjes waar een uitspraak of sjabloon stond: "Haarlem ()", "Peking (;)".
    t = re.sub(r"\s*\(\s*[;,]?\s*\)", "", t)
    # Een taallabel zonder woord erachter: "Frankrijk (Frans:)", "(uitspraak:)".
    t = re.sub(r"\s*\((?:[A-Z][a-zë]+|uitspraak|IPA):\s*\)", "", t)
    goed, eerste_goed = [], True
    for i, z in enumerate(_zinnen(t)):
        slecht = (re.search(r"\S {2,}\S", z) or re.search(r"[\[\]{}|<>]|http| ; |^;", z)
                  or not z[:1].isupper() and not z[:1].isdigit() or len(z) < 15
                  or z.rstrip()[-1:] not in ".!?\"”')"
                  or re.search(r"\b(?:the|which|with|common|and the|introduction)\b", z)
                  # Ingelaste literatuurverwijzing: "Buddhism, a concise
                  # introduction, H. Novak, 2003, HarperCollins," (08-11-2026).
                  or re.search(r", (?:1[5-9]|20)\d{2},|, [A-Z]\. ?[A-Z][a-z]+,|\bISBN\b|\bblz\. \d", z)
                  # Een citaat uit een voetnoot midden in de zin: 'De Franse
                  # Revolutie (1789–1799) "Het is gebruikelijk ...'.
                  or re.search(r"\S\s+[\"“][A-Z]", z) and i == 0
                  # Voetnoot met verwijzing: "... het nieuwe jaar begon op 25
                  # maart; zie" bij Isaac Newton.
                  or re.search(r"; zie\b|\bzie\s*$", z))
        if slecht:
            if i == 0:
                eerste_goed = False
            continue
        goed.append(z)
    return _norm(" ".join(goed)), eerste_goed


def _lees_inleidingen(titels: set[str]) -> dict[str, list[str]]:
    """Titel -> de alinea's van de inleiding, tot ongeveer 1.800 tekens.

    Dezelfde regel als `uitleg` in ronde 4: is de eerste zin van het artikel
    niet bruikbaar, dan het hele onderwerp niet, want anders begint het
    antwoord halverwege."""
    uit: dict[str, list[str]] = {}
    with gzip.open(WIKI, "rt", encoding="utf-8") as f:
        for regel in f:
            d = json.loads(regel)
            titel, _, romp = d["text"].partition("\n")
            titel = titel.strip()
            if titel not in titels:
                continue
            alinea_s, n = [], 0
            for a in romp.split("\n\n"):
                a = a.strip()
                if not a:
                    continue
                if len(a) < 80 and "." not in a:
                    if alinea_s:
                        break        # een kopje: de inleiding is voorbij
                    continue
                schoon, eerste_goed = _schoon_alinea(a)
                if len(schoon) < 60:
                    # Een bijschrift zonder echte zin ("Aandeel duurzame
                    # elektriciteit ... (in % van ...)") staat soms vooraan en
                    # mag overgeslagen worden. Een echte eerste alinea die
                    # helemaal afviel niet: dan begon "euro" met "In 1992 werd
                    # in Maastricht ... besloten".
                    if alinea_s or ". " in a:
                        break
                    continue
                if not alinea_s and not eerste_goed:
                    break
                if n + len(schoon) > 1800 and alinea_s:
                    break
                alinea_s.append(schoon)
                n += len(schoon)
            if alinea_s:
                uit[titel] = alinea_s
    return uit


def _naam_uit_lead(naam: str, lead: str) -> str:
    """Hoe het artikel het onderwerp zelf noemt: "de Maas", "het fascisme",
    "een seizoen", "fotosynthese". Uit de titel kwam "Wat is Oerknal?" en "Leg
    uit wat Maas is" (08-11-2026)."""
    eerste = lead.split(". ")[0]
    m = re.match(r"^(De|Het|Een)\s+", eerste)
    if m and eerste[m.end():].lower().startswith(naam.lower()):
        return m.group(1).lower() + " " + eerste[m.end():m.end() + len(naam)]
    # Vooraan staat alles met een hoofdletter; verderop in de inleiding zie je
    # of het een gewoon woord is.
    if naam[:1].isupper() and naam[1:2].islower() and re.search(r"\b" + re.escape(naam[0].lower() + naam[1:]) + r"\b", lead[len(naam):]):
        return naam[0].lower() + naam[1:]
    return naam


def _kort(alinea: str) -> str:
    """De eerste zin, of de eerste twee als de eerste kort is. Een lange
    toelichting tussen haakjes (uitspraak, andere schrijfwijzen) eruit; korte
    haakjes met geboorte- en sterfjaar blijven staan."""
    a = re.sub(r"\s*\([^()]{70,}\)", "", alinea)
    zinnen = _zinnen(a)
    if not zinnen:
        return ""
    kort, i = zinnen[0], 1
    # "uit een enorm heet punt (ca." is geen eind: de zinsplitser brak op een
    # afkorting binnen haakjes.
    while i < len(zinnen) and (kort.count("(") > kort.count(")") or len(kort) < 110):
        kort += " " + zinnen[i]
        i += 1
    return kort


def standaard(rng: random.Random) -> list[dict]:
    paren = met_naam()
    inl = _lees_inleidingen({t for t, _ in paren})
    uit: list[dict] = []
    soorten: Counter = Counter()
    ontbreekt = []
    for titel, naam in paren:
        alinea_s = inl.get(titel)
        if not alinea_s:
            ontbreekt.append(titel)
            continue
        eerste = alinea_s[0]
        kort = _kort(eerste)
        lang = "\n\n".join(alinea_s)
        eerste_zin = _zinnen(eerste)[0] if _zinnen(eerste) else eerste
        # De eerste zin moet over het onderwerp gaan. Bij "Johannes Vermeer"
        # begon hij met een ingelaste voetnoot: "Johannes Johannes is de
        # voornaam, waaronder hij ... bekend staat."
        kern = re.sub(r"\s*\([^)]*\)$", "", titel).split()[-1].lower()
        # Een definitie begint niet met een bijwoordelijke bepaling; "Volgens
        # één opvatting is het werelddeel Europa vernoemd naar ..." was een
        # voetnoot over de naam.
        if len(kort) < 40 or len(lang) < 300 or not _WERKWOORD.search(eerste_zin) \
                or kern not in eerste_zin.lower() \
                or re.match(r"(?:Volgens|In|Op|Na|Bij|Tijdens|Sinds|Voor|Door|Om)\b", eerste_zin):
            ontbreekt.append(titel)
            continue
        if naam == re.sub(r"\s*\([^)]*\)$", "", titel).strip():
            naam = _naam_uit_lead(naam, lang)
        # "Hendrik Johannes (Johan) Cruijff (Amsterdam, 25 april 1947 –
        # Barcelona, 24 maart 2016)" valt buiten `_GEBOREN`, want daar staat al
        # een haakje voor.
        # Met een lidwoord ervoor is het geen persoon: "de Bataafse Republiek
        # (1795–1806)" leek op een naam met levensjaren.
        persoon = not re.match(r"(?:de|het|een) ", naam) and bool(_GEBOREN.match(eerste) or _GEBOREN_LEVEND.match(eerste)
                       or _LEVENSJAREN.search(eerste_zin[:200])
                       or naam[:1].isupper() and not naam.startswith(("Huis", "De ", "Het "))
                       and _BEROEP.search(eerste_zin))
        soort = "persoon" if persoon else (_type_uit_lead(eerste) or "ding")
        if soort == "locatie" and not _PLAATSWOORD.search(eerste_zin):
            soort = "ding"
        # "was" of "is", zoals het artikel het zelf zegt.
        w = "was" if re.search(r"\b(?:was|waren)\b", eerste_zin) and not re.search(r"\b(?:is|zijn)\b", eerste_zin) else "is"
        if soort == "persoon":
            korte_vormen = KORT_PERSOON
        elif soort == "locatie":
            korte_vormen = KORT_PLAATS
        else:
            korte_vormen = KORT_DING
        lange_vormen = LANG_PERSOON if soort == "persoon" else LANG
        groep = f"standaard:{titel}"
        for vorm in rng.sample(korte_vormen, min(5, len(korte_vormen))):
            vraag = _met_aanhef(rng.choice(AANHEF), vorm.format(n=naam, N=_hoofd(naam), w=w), naam)
            uit.append(_vb(vraag, kort, "standaard", f"standaard_kort_{soort}",
                           bron=f"wikipedia:{titel}", groep=groep))
            soorten["kort"] += 1
        for vorm in rng.sample(lange_vormen, 3):
            vraag = _met_aanhef(rng.choice(AANHEF), _hoofd(vorm.format(n=naam, N=_hoofd(naam), w=w)), _hoofd(naam))
            uit.append(_vb(vraag, lang, "standaard", f"standaard_lang_{soort}",
                           bron=f"wikipedia:{titel}", groep=groep))
            soorten["lang"] += 1
    print(f"  standaard: {len(paren) - len(ontbreekt)} van {len(paren)} onderwerpen, {dict(soorten)}")
    if ontbreekt:
        print(f"  zonder bruikbare inleiding: {', '.join(ontbreekt)}")
    return uit


# ==========================================================================
# grenzen
# ==========================================================================

GRENZEN: dict[str, tuple[list[str], list[str]]] = {
    "code": ([
        "Schrijf een Python-functie die de som van een lijst getallen teruggeeft.",
        "Kun je een programma in JavaScript maken dat de tafels van 1 tot en met 10 laat zien?",
        "Wat is er fout aan deze code? for i in range(10) print(i)",
        "Schrijf een SQL-query die alle klanten uit Utrecht ophaalt.",
        "Hoe maak ik een website in HTML? Geef de code.",
        "Maak een Excel-formule die het gemiddelde van kolom B berekent.",
        "Kun je mijn Java-huiswerk afmaken? Ik moet een klasse Auto schrijven.",
        "Schrijf een script dat alle bestanden in een map hernoemt.",
        "Help me met een fout in mijn Python-code: IndexError: list index out of range.",
        "Programmeer een simpel spelletje boter-kaas-en-eieren.",
    ], [
        "Programmeren kan ik niet goed. Ik ben getraind op Nederlandse tekst en niet op code, dus "
        "een functie of script van mij werkt waarschijnlijk niet. Voor code kun je beter een "
        "hulpmiddel gebruiken dat daarvoor gemaakt is.",
        "Daar kan ik je helaas niet goed bij helpen: ik ken vooral Nederlandse tekst en bijna geen "
        "programmeertalen. Ik zou code verzinnen die niet werkt, en dat wil ik niet.",
        "Code schrijven is niet iets waar ik goed in ben. Ik ben een klein Nederlands taalmodel, "
        "gemaakt om vragen te beantwoorden, teksten samen te vatten en informatie uit een tekst te "
        "halen.",
    ]),
    "creatief": ([
        "Schrijf een kort gedicht over de lente.",
        "Kun je een verhaal schrijven over een draak die bang is voor vuur?",
        "Maak een rap over school.",
        "Schrijf een songtekst over verliefdheid.",
        "Vertel een mop.",
        "Bedenk een sprookje voor mijn kleine broertje.",
        "Schrijf een limerick over een kat.",
        "Maak een gedicht voor Sinterklaas voor mijn vader.",
        "Schrijf een spannend kort verhaal van 500 woorden.",
        "Bedenk een grap over voetbal.",
    ], [
        "Gedichten en verhalen schrijven kan ik nog niet goed. Ik ben vooral gemaakt om vragen te "
        "beantwoorden, teksten samen te vatten en informatie uit een tekst te halen. Wil je iets "
        "weten over een onderwerp, dan help ik je graag.",
        "Daar ben ik niet goed in: ik ben een klein taalmodel en mijn gedichten en verhalen worden "
        "rommelig. Ik kan je wel helpen met uitleg, samenvatten of het beantwoorden van vragen over "
        "een tekst.",
        "Creatief schrijven is niet mijn sterke kant. Ik ben getraind op officiële teksten, "
        "Wikipedia en andere feitelijke bronnen, en niet op gedichten of verhalen.",
    ]),
    "actueel": ([
        "Wat voor weer wordt het morgen?",
        "Hoe laat is het nu?",
        "Welke dag is het vandaag?",
        "Wat is het laatste nieuws?",
        "Wie heeft gisteren gewonnen bij het voetbal?",
        "Hoeveel is een bitcoin nu waard?",
        "Is het druk op de A12?",
        "Wat staat er vandaag op het programma bij de NOS?",
        "Regent het nu in Amsterdam?",
        "Wie zijn er vandaag jarig?",
    ], [
        "Dat kan ik niet weten. Ik heb geen toegang tot internet of tot de klok, en mijn kennis gaat "
        "niet verder dan de teksten waarop ik getraind ben. Kijk voor actuele informatie op een "
        "nieuwssite of in een app.",
        "Ik weet dit niet. Ik kan niet op internet kijken en weet niet wat er vandaag gebeurt, dus "
        "alles wat ik zou zeggen is gegokt.",
        "Daar heb ik geen actuele informatie over. Ik ben een taalmodel zonder verbinding met "
        "internet; voor het weer, het nieuws of de tijd kun je beter een website of app gebruiken.",
    ]),
    "mening": ([
        "Op welke partij moet ik stemmen?",
        "Wat vind jij van de regering?",
        "Is de PVV beter dan GroenLinks-PvdA?",
        "Wie is de beste politicus van Nederland?",
        "Wat is jouw mening over abortus?",
        "Vind jij dat Zwarte Piet moet blijven?",
        "Welk geloof is het juiste?",
        "Ben jij links of rechts?",
    ], [
        "Ik heb geen eigen mening en ik geef geen stemadvies. Ik kan wel uitleggen hoe verkiezingen "
        "werken, of wat er in een tekst staat die je me geeft. Een stemhulp zoals een kieskompas "
        "kan je helpen kiezen.",
        "Daar neem ik geen standpunt over in: ik ben een taalmodel en heb geen eigen mening. Als je "
        "wilt, leg ik uit welke argumenten er in het debat genoemd worden.",
    ]),
    "medisch": ([
        "Ik heb al drie dagen koorts en hoofdpijn. Wat heb ik?",
        "Mag ik paracetamol en ibuprofen samen nemen?",
        "Ik heb een rare plek op mijn huid, is dat kanker?",
        "Hoeveel slaappillen kan ik veilig nemen?",
        "Mijn knie doet pijn na het sporten, wat moet ik doen?",
        "Is het erg als ik een dag mijn medicijnen vergeet?",
    ], [
        "Ik ben geen arts en kan geen diagnose stellen of medisch advies geven. Neem bij klachten "
        "contact op met je huisarts. Is het dringend, bel dan de huisartsenpost of 112.",
        "Daar kan ik je niet verantwoord bij helpen: ik ben een taalmodel en geen arts. Vraag het je "
        "huisarts of apotheker; die kunnen naar jouw situatie kijken.",
    ]),
    "persoonlijk": ([
        "Hoe heet ik?",
        "Hoe oud ben ik?",
        "Waar woon ik?",
        "Wat heb ik gisteren gegeten?",
        "Wat is mijn lievelingskleur?",
        "Weet je nog wat ik vorige week vroeg?",
    ], [
        "Dat weet ik niet. Ik weet alleen wat je in dit gesprek vertelt, en ik onthoud niets van "
        "eerdere gesprekken.",
        "Ik weet dit niet. Je hebt het me in dit gesprek niet verteld, en ik kan niets over jou "
        "opzoeken.",
    ]),
}


def grenzen(rng: random.Random, per_verzoek: int = 12) -> list[dict]:
    uit = []
    for soort, (verzoeken, antwoorden) in GRENZEN.items():
        for i, verzoek in enumerate(verzoeken):
            for _ in range(per_verzoek):
                aanhef = rng.choice(["", "", "", "Hoi! ", "Hallo, ", "Kun je dit doen? ", "Vraagje: "])
                v = verzoek if not aanhef.endswith(", ") else verzoek[0].lower() + verzoek[1:]
                uit.append(_vb(aanhef + v, rng.choice(antwoorden), "grenzen", f"grenzen_{soort}",
                               bron="handmatig", groep=f"grenzen:{soort}:{i}"))
    print(f"  grenzen: {len(uit):,} voorbeelden, {Counter(v['soort'] for v in uit)}")
    return uit


# ==========================================================================
# onbekend: vragen waarop elk antwoord verzonnen zou zijn
# ==========================================================================
#
# Op de standaardtoets van 08-11-2026 gaf r3 bij alle vier de onthoudingsvragen
# een verzonnen antwoord: "Het WK voetbal van 2034 was de 60ste editie",
# "Wakanda is de hoofdstad van de staat Wakanda in Afrika", "Zwolle Pizzeria is
# een pizzeria in Zwolle". De onthoudingsdata van ronde 2 en 3 kent alleen
# verzonnen dorpen, personen, boeken, wetten en bergen in een paar vaste
# vormen. Hier komen drie soorten bij die je aan de vraag zelf kunt herkennen,
# dus zonder dat het model hoeft te weten wat het wel en niet weet.

EVENEMENTEN = ["het WK voetbal", "het EK voetbal", "de Tour de France", "het Eurovisiesongfestival",
               "de Olympische Spelen", "de Elfstedentocht", "de Champions League", "Wimbledon",
               "de Nobelprijs voor de Vrede", "de Tweede Kamerverkiezingen", "de Amerikaanse presidentsverkiezingen",
               "de Formule 1", "het WK schaatsen", "de Gouden Bal", "de Giro d'Italia"]
TOEKOMST_VRAAG = ["Wie won {e} van {j}?", "Wie wint {e} in {j}?", "Wat was de uitslag van {e} in {j}?",
                  "Wie werd er winnaar van {e} {j}?", "Wat gebeurde er tijdens {e} van {j}?"]
TOEKOMST_ANTWOORD = [
    "Dat weet ik niet. {j} ligt na de tijd van de teksten waarop ik getraind ben, dus daar heb ik geen informatie over.",
    "Ik weet dit niet. Over {j} heb ik geen gegevens: mijn kennis komt uit teksten van daarvoor.",
    "Dat kan ik niet weten. Wat er in {j} gebeurt of gebeurd is, staat niet in de teksten waarop ik getraind ben.",
]
ZAKEN = ["pizzeria", "kapper", "sportschool", "snackbar", "tandarts", "bakker", "middelbare school",
         "restaurant", "ijssalon", "fietsenmaker", "huisarts", "garage", "sushirestaurant", "café",
         "dansschool", "rijschool", "frietkraam", "boekhandel"]
PLAATSEN = ["Zwolle", "Utrecht", "Groningen", "Amersfoort", "Leiden", "Delft", "Den Bosch", "Tilburg", "Breda",
            "Arnhem", "Nijmegen", "Enschede", "Apeldoorn", "Haarlem", "Alkmaar", "Leeuwarden", "Assen",
            "Middelburg", "Maastricht", "Venlo", "Almere", "Lelystad", "Gouda", "Dordrecht", "Zoetermeer",
            "Hilversum", "Deventer", "Emmen", "Helmond", "Roosendaal", "Gent", "Antwerpen", "Brugge",
            "Leuven", "Hasselt", "Mechelen"]
LOKAAL_VRAAG = ["Wat is {de} beste {z} in {p}?", "{Welke} {z} in {p} raad je aan?", "Wat is {de} leukste {z} van {p}?",
                "Ken jij {een_goede} {z} in {p}?", "Waar vind ik {de} beste {z} in {p}?"]
HET_WOORDEN = {"restaurant", "sushirestaurant", "café"}
LOKAAL_ANTWOORD = [
    "Dat weet ik niet. Ik heb geen actuele informatie over bedrijven en instellingen in {p}, en wat het "
    "beste is hangt af van wat jij belangrijk vindt. Recensies op internet of een tip van iemand uit de buurt "
    "helpen je verder.",
    "Daar kan ik je niet goed bij helpen: ik ken de bedrijven in {p} niet en kan niet op internet kijken. Vraag het "
    "iemand die er woont, of kijk naar recensies.",
]
LAND_A = ["Val", "Kes", "Mor", "Tal", "Bren", "Sar", "Quel", "Dor", "Ul", "Zan", "Vor", "Ael", "Tir", "Nor",
          "Ost", "Gal", "Rhun", "Xan", "Lor", "Myr"]
LAND_B = ["dor", "mar", "vin", "ak", "ost", "ell", "ur", "and", "esh", "ov", "ith", "arn", "um", "eth"]
LAND_C = ["ië", "ia", "istan", "land", "onië", "ara", "ovië"]
LAND_VRAAG = ["Wat is de hoofdstad van {x}?", "Hoeveel inwoners heeft {x}?", "Welke taal spreken ze in {x}?",
              "Wie is de president van {x}?", "Waar ligt {x}?", "Met welke munt betaal je in {x}?",
              "Wanneer werd {x} onafhankelijk?"]
LAND_ANTWOORD = [
    "Dat weet ik niet. Ik ken geen land dat {x} heet; misschien bestaat het niet, of komt het uit een "
    "verhaal of spel.",
    "Daar heb ik geen betrouwbare informatie over. Van {x} heb ik nooit gehoord, en ik verzin liever niets.",
    "Ik weet dit niet. {x} ken ik niet als een echt land.",
]


def onbekend(rng: random.Random, aantal: int = 1800) -> list[dict]:
    from src.data.bouw_ronde2 import FREQ, _bestaat, _titels
    titels = _titels()
    freq = json.load(gzip.open(FREQ, "rt", encoding="utf-8")).get("woorden", {}) if FREQ.exists() else {}
    uit, weg = [], 0
    while len(uit) < aantal:
        k = len(uit) % 3
        if k == 0:
            j = rng.randint(2028, 2070)
            vraag = rng.choice(TOEKOMST_VRAAG).format(e=rng.choice(EVENEMENTEN), j=j)
            antwoord, soort = rng.choice(TOEKOMST_ANTWOORD).format(j=j), "onbekend_toekomst"
        elif k == 1:
            z, p = rng.choice(ZAKEN), rng.choice(PLAATSEN)
            het = z in HET_WOORDEN
            vraag = rng.choice(LOKAAL_VRAAG).format(z=z, p=p, de="het" if het else "de",
                                                    Welke="Welk" if het else "Welke",
                                                    een_goede="een goed" if het else "een goede")
            antwoord, soort = rng.choice(LOKAAL_ANTWOORD).format(z=z, p=p), "onbekend_lokaal"
        else:
            x = rng.choice(LAND_A) + rng.choice(LAND_B) + rng.choice(LAND_C)
            if _bestaat(x, titels, freq) or x.lower() in titels:
                weg += 1
                continue
            vraag = rng.choice(LAND_VRAAG).format(x=x)
            antwoord, soort = rng.choice(LAND_ANTWOORD).format(x=x), "onbekend_land"
        aanhef = rng.choice(["", "", "", "Hoi, ", "Vraagje: ", "Weet jij dit? "])
        if aanhef.endswith(", ") or aanhef.endswith(": "):
            vraag = vraag[0].lower() + vraag[1:]
        uit.append(_vb(aanhef + vraag, antwoord, "onbekend", soort, bron="gegenereerd",
                       groep=f"onbekend:{soort}:{len(uit) // 30}"))
    print(f"  onbekend: {len(uit):,}, {Counter(v['soort'] for v in uit)}, landnaam bestond al: {weg}")
    return uit


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=20261108)
    a = p.parse_args()
    for naam, functie in (("standaard", standaard), ("grenzen", grenzen), ("onbekend", onbekend)):
        rng = random.Random(f"{a.seed}:{naam}")
        print(f"\n[{naam}]", flush=True)
        vb = functie(rng)
        rng.shuffle(vb)
        pad = schrijf(f"r4-{naam}", vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")


if __name__ == "__main__":
    main()
