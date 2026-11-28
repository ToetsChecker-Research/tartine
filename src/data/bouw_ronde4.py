"""Taken voor de vierde finetuneronde: de taken van GPT-NL die nog ontbraken,
en de vormen waarin mensen een chatbot echt gebruiken.

Twee bevindingen van 07-11-2026 liggen hieronder.

1. Het technische rapport van TNO (GPTNL-DEL-4002, figuur 21 en pagina 47-48)
   meet GPT-NL op zeven Nederlandse EuroEval-taken, niet op vier: ook DBRD
   (sentiment), CoNLL-nl (namen herkennen) en HellaSwag-nl (gezond verstand).
   Voor die drie zat er niets in de trainingsdata van ronde 1 tot 3.
2. Een chattest (`scripts/chattest.py`) met 38 vragen zoals een gebruiker ze
   typt liet zien dat ronde 3 zijn taken alleen herkent in de opmaak waarop hij
   getraind is. Een tekst met een vraag eronder, zonder "Tekst:" en "Vraag:",
   gaf de eerste alinea terug in plaats van het antwoord. Documenten in een
   systeembericht deden niets, want er zat geen enkel systeembericht in de
   data. Uitleg, recepten en praktische vragen kregen een halve zin of een
   herhaallus, want bijna elk trainingsantwoord is kort.

De delen:

  ner         zinnen uit Wikipedia met de namen erin gelabeld als persoon,
              locatie, organisatie of diversen, in de JSON-vorm van EuroEval en
              in gewone taal. Het type komt uit de eerste zin van het artikel
              over die naam ("X is een gemeente", "X is een voetbalclub"). Een
              zin telt alleen als elk woord met een hoofdletter (behalve het
              eerste) bij een bekende naam hoort: in het Nederlands krijgen
              alleen namen en afgeleide bijvoeglijke naamwoorden een
              hoofdletter, dus dan is de lijst volledig.
  sentiment   uitspraken uit Kamerdebatten met een duidelijk oordeel
              ("teleurstellend", "ik ben er blij mee"), gelabeld op vaste
              woorden: alleen als er één richting in staat, geen ontkenning
              vlak ervoor en geen "maar". Neutraal komt uit wetteksten en
              Wikipedia zonder oordeelwoord.
  vervolg     een stuk tekst en vier mogelijke volgende zinnen, waarvan één de
              echte. De afleiders komen uit hetzelfde document (zelfde
              onderwerp, verkeerde plek) en uit een ander document. Dat is de
              vorm van HellaSwag-nl; recepten uit Wikibooks geven de
              stap-voor-stapvorm die HellaSwag uit WikiHow haalt.
  formaten    leesvragen en zoekresultaten in de opmaak waarin mensen ze
              geven: tekst en vraag zonder labels, de vraag boven de tekst,
              documenten in een systeembericht, een lange tekst met de vraag
              over een alinea halverwege, en eerst de tekst geven en daarna
              pas vragen. In een kwart staat het antwoord er niet in.
  uitleg      lange antwoorden uit echte tekst: burgervragen van
              Rijksoverheid (CC0) met het hele antwoord, recepten uit het
              Wikibooks-kookboek met ingrediënten en bereiding, en "leg uit wat
              X is" met de hele inleiding van een groot Wikipedia-artikel.
  doorvragen  twee of drie vragen achter elkaar in één gesprek, waarvan de
              laatste over iets anders gaat, zodat het model de laatste vraag
              beantwoordt en niet de eerste.
  systeem     een systeembericht met een rol of een regel ("antwoord in het
              Engels", "antwoord in één zin") bij bestaande vragen, zodat het
              model leert dat dat bericht ertoe doet.

Alles blijft controleerbaar: een naam staat letterlijk in de zin en heeft een
type uit Wikipedia, een oordeel volgt uit een vaste woordenlijst, de echte
volgende zin is de echte, een antwoord staat letterlijk in de tekst of is de
tekst van de bron zelf. Er zit geen woord uit een taalmodel in.

    python -m src.data.bouw_ronde4 --deel alles
    python -m src.data.bouw_ronde4 --deel mix
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.bouw_ronde2 import (UIT_DIR, _lees, _squad_rijen, _vb,  # noqa: E402
                                  _wiki, schrijf)
from src.data.bouw_ronde3 import (RAG_NIET, _ijkset_namen, _is_weigering,  # noqa: E402
                                  _zinnen, _zonder_haakjes)
from src.prompt import (ASSISTENT, EINDE, GEBRUIKER, SYSTEEM,  # noqa: E402
                        WEET_NIET_VARIANTEN)

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "data" / "corpus"


def _lees_corpus(naam: str):
    with gzip.open(CORPUS / f"{naam}.jsonl.gz", "rt", encoding="utf-8") as f:
        for regel in f:
            yield json.loads(regel)


def _norm(s: str) -> str:
    """Spaties gelijktrekken, en de spatie voor een leesteken weg: die blijft
    over waar bij het ophalen een link is weggehaald ("verplichtingen .")."""
    s = re.sub(r"[ \t]+", " ", s.replace("\xa0", " ")).strip()
    return re.sub(r" ([.,;:!?)])", r"\1", s)


# Een ingrediëntregel waar de link uit is weggevallen eindigt op een getal of
# een bijvoeglijk naamwoord ("1 rode", "500 g gedopte"). Gezien op 07-11-2026
# in de helft van de recepten; dan gaat de lijst er helemaal uit.
def _ingr_heel(regel: str) -> bool:
    laatste = re.sub(r"\([^)]*\)", "", regel).strip().rstrip(",.;")
    if not laatste or laatste[-1].isdigit():
        return False
    w = laatste.split()[-1].lower()
    return len(w) >= 3 and w not in {"rode", "verse", "groene", "gele", "witte", "zwarte", "grote",
                                     "kleine", "gehakte", "fijne", "droge", "zoete", "magere",
                                     "mager", "gedopte", "vastkokende", "geraspte", "gemalen",
                                     "halve", "hele", "zure", "zoute", "g", "kg", "dl", "ml", "l"}


def _met_systeem(systeem: str, v: dict) -> dict:
    """Zet een systeembericht voor de prompt van een voorbeeld."""
    v["prompt"] = f"{SYSTEEM}\n{systeem}\n" + v["prompt"]
    return v


# ==========================================================================
# ner: namen in Wikipedia-zinnen, met het type uit het artikel over die naam
# ==========================================================================

LOC = ("gemeente plaats stad dorp land rivier provincie eiland berg gebergte regio streek kanton "
       "departement arrondissement buurtschap gehucht wijk meer zee oceaan hoofdstad deelstaat staat "
       "republiek koninkrijk vulkaan baai kanaal kern deelgemeente eilandengroep schiereiland "
       "woonplaats stadsdeel district prefectuur oblast woiwodschap landstreek polder beek zijrivier "
       "kerkdorp havenstad vestingstad badplaats dal vallei woestijn werelddeel continent "
       "stadje plaatsje dorpje woonkern parochie hertogdom graafschap prinsdom emiraat sultanaat").split()
ORG = ("bedrijf onderneming voetbalclub sportclub club partij vereniging organisatie stichting omroep "
       "universiteit hogeschool krant dagblad tijdschrift weekblad bank ministerie vakbond wielerploeg "
       "luchtvaartmaatschappij uitgeverij platenlabel supermarktketen winkelketen brouwerij orkest "
       "koor popgroep band rockband muziekgroep televisiezender radiozender omroepvereniging "
       "autofabrikant fabrikant multinational concern beweging inlichtingendienst agentschap "
       "hockeyclub basketbalclub ijshockeyclub volleybalclub voetbalvereniging korfbalvereniging "
       "handbalclub waterpoloclub rugbyclub honkbalclub zwemvereniging studentenvereniging "
       "denktank nieuwsagentschap persbureau warenhuisketen spoorwegmaatschappij vervoerder "
       "telecombedrijf energiebedrijf oliemaatschappij verzekeraar scheepswerf rederij").split()
MISC = ("film televisieserie serie album studioalbum single nummer lied boek roman compositie opera "
        "musical schilderij hoorspel computerspel toernooi kampioenschap oorlog veldslag verdrag prijs "
        "festival competitie taal dialect strip stripreeks feestdag wielerwedstrijd voetbaltoernooi "
        "televisieprogramma speelfilm animatiefilm documentaire tekenfilm stripverhaal gedicht "
        "toneelstuk novelle kinderboek symfonie oratorium livealbum ep verzamelalbum").split()
TYPE_VAN = {**{w: "locatie" for w in LOC}, **{w: "organisatie" for w in ORG},
            **{w: "diversen" for w in MISC}}
SAMENSTELLING = [(s, "organisatie") for s in ("bedrijf", "club", "partij", "vereniging", "krant",
                                              "omroep", "maatschappij", "fabrikant", "concern",
                                              "ploeg", "label", "keten", "bond", "orkest")] + \
                [(s, "locatie") for s in ("stad", "dorp", "rivier", "eiland", "gemeente", "provincie",
                                          "gebergte", "meer")] + \
                [(s, "diversen") for s in ("film", "album", "roman", "serie", "toernooi", "festival",
                                           "single", "spel", "oorlog", "opera", "prijs")]
_KERN = re.compile(r"\b(?:is|was|zijn|waren) (?:een|de|het) ((?:[\wÀ-ÿ-]+[ ,]*){1,6})")

# Bijvoeglijke naamwoorden en inwonersnamen van landen en talen: in CoNLL-2002
# zijn die diversen ("de Belgische regering"), en ze zijn de meest voorkomende
# hoofdletterwoorden in een Nederlandse zin na namen.
_LANDEN = ("Nederlands Belgisch Vlaams Waals Duits Frans Engels Brits Amerikaans Europees Italiaans "
           "Spaans Portugees Pools Russisch Chinees Japans Turks Marokkaans Surinaams Indonesisch "
           "Zweeds Noors Deens Fins Oostenrijks Zwitsers Grieks Romeins Latijns Arabisch Afrikaans "
           "Aziatisch Canadees Australisch Iers Schots Fries Limburgs Brabants Hongaars Tsjechisch "
           "Oekraïens Roemeens Bulgaars Servisch Kroatisch Iraans Iraaks Syrisch Egyptisch Indiaas "
           "Mexicaans Braziliaans Argentijns Koreaans Israëlisch Luxemburgs Antilliaans Arubaans "
           "Zeeuws Gronings Drents Twents Hollands Joegoslavisch Sovjet Byzantijns Ottomaans "
           "Keltisch Germaans Frankisch Bourgondisch Habsburgs Scandinavisch Baltisch Slavisch").split()
NATIE = set()
for _w in _LANDEN:
    NATIE.add(_w)
    NATIE.add(_w[:-1] + "se" if _w.endswith("s") and _w[-2] in "aeiou" else _w + "e")
    NATIE.add(_w + "e")
NATIE |= {"Nederlander", "Nederlanders", "Belg", "Belgen", "Duitser", "Duitsers", "Fransman",
          "Fransen", "Engelsman", "Engelsen", "Brit", "Britten", "Amerikaan", "Amerikanen",
          "Europeaan", "Europeanen", "Vlaming", "Vlamingen", "Italiaan", "Italianen", "Spanjaard",
          "Spanjaarden", "Rus", "Russen", "Chinezen", "Japanner", "Japanners", "Turk", "Turken",
          "Marokkaan", "Marokkanen", "Surinamer", "Surinamers", "Fries", "Friezen", "Romeinen",
          "Europese", "Portugese", "Chinese", "Canadese", "Franse", "Engelse", "Nederlandse"}
# Afkortingen die vaak genoeg voorkomen om het type vast te leggen.
AFKORTING = {"EU": "organisatie", "VN": "organisatie", "NAVO": "organisatie", "KNVB": "organisatie",
             "NOS": "organisatie", "VS": "locatie", "VK": "locatie", "PvdA": "organisatie",
             "VVD": "organisatie", "CDA": "organisatie", "D66": "organisatie", "SP": "organisatie",
             "PVV": "organisatie", "NS": "organisatie", "KLM": "organisatie", "UEFA": "organisatie",
             "FIFA": "organisatie", "IOC": "organisatie", "BBC": "organisatie", "NASA": "organisatie",
             "UNESCO": "organisatie", "NATO": "organisatie", "USA": "locatie", "UK": "locatie",
             "BV": "organisatie", "RAI": "organisatie", "ANWB": "organisatie", "KNMI": "organisatie",
             "US": "locatie"}
# Een zin die op een afkorting eindigt is door de zinsplitser afgebroken ("een
# collectie van ca ."), gezien op 08-11-2026.
_AFGEBROKEN = re.compile(r"(?:\b(?:ca|bijv|resp|nl|enz|etc|mr|dr|prof|ir|ing|st|nr|vs|zgn|ong|o\.a|m\.a\.w|v|n|chr)"
                         r"|\b[A-Z])\s?\.$")
_TOKEN = re.compile(r"[\wÀ-ÿ]+(?:[-'’.][\wÀ-ÿ]+)*|[^\w\s]")
_TITEL_HAAKJES = re.compile(r"\s*\([^)]*\)\s*$")

NER_SLEUTELS = ["persoon", "locatie", "organisatie", "diversen"]
NER_LABELS_STR = "'locatie', 'organisatie', 'persoon' en 'diversen'"
NER_VORM = ("Zin: {z}\n\nIdentificeer de genoemde entiteiten in de zin. Je moet dit uitvoeren als "
            "een JSON-woordenboek met de sleutels " + NER_LABELS_STR + ". De waarden moeten lijsten "
            "zijn van de genoemde entiteiten van dat type, precies zoals ze voorkomen in de zin.")
NER_VRIJ = [
    ("Welke personen, plaatsen en organisaties worden in deze zin genoemd?\n\n{z}", "pl"),
    ("Haal alle namen uit deze zin en zeg per naam of het een persoon, een locatie, een "
     "organisatie of iets anders is.\n\n{z}", "lijst"),
    ("{z}\n\nWelke namen staan in deze zin?", "lijst"),
    ("Noem de personen die in deze zin voorkomen.\n\n{z}", "per"),
    ("Welke plaatsen of landen worden genoemd in: \"{z}\"", "loc"),
]
NER_NAAM = {"persoon": "persoon", "locatie": "locatie", "organisatie": "organisatie",
            "diversen": "overig"}


_GEBOREN = re.compile(r"^[^(]{2,80}\((?:[^()]*?, )?(?:\d{1,2} \w+ )?\d{3,4}\s*[–-]")
_GEBOREN_LEVEND = re.compile(r"^[^(]{2,80}\([A-Z][\w'. -]{1,40}, \d{1,2} \w+ \d{3,4}\)")
TUSSEN = {"van", "de", "der", "den", "ten", "ter", "te", "von", "du", "le", "la", "di", "da", "het", "'t"}


def _type_uit_lead(eerste: str) -> str | None:
    if _GEBOREN.match(eerste) or _GEBOREN_LEVEND.match(eerste):
        return "persoon"
    # Het eerste zelfstandig naamwoord uit de lijst na "is een": in "is een
    # Nederlandse politieke partij" is dat "partij", niet "Nederlandse".
    m = _KERN.search(_zonder_haakjes(eerste)[:220])
    if m:
        for w in m.group(1).replace(",", " ").split():
            w = w.lower()
            if w in TYPE_VAN:
                return TYPE_VAN[w]
            # Samenstellingen: "technologiebedrijf", "handelsstad", "debuutalbum".
            for staart, t in SAMENSTELLING:
                if w.endswith(staart) and len(w) > len(staart) + 2:
                    return t
    return None


def _scan_wikipedia(n_zinnen: int, verboden: set[str]):
    """Eén doorgang over Wikipedia: het type van elke titel uit de eerste zin
    van het artikel, hoe vaak elk woord met een kleine letter midden in een zin
    staat, en kandidaatzinnen uit elk derde artikel.

    Op 07-11-2026 typeerde de eerste versie uit `wiki_scan`, maar daar ontbreken
    grote artikelen als "Antwerpen", en dan werd "Antwerpen" via een achternaam
    ("Jan van Antwerpen") een persoon.
    """
    personen = {_TITEL_HAAKJES.sub("", d["titel"]).strip() for d in _wiki() if d.get("persoon")}
    typen: dict[str, set[str]] = defaultdict(set)
    klein: Counter = Counter()
    kandidaten: list[str] = []
    gezien = 0
    for d in _lees_corpus("wikipedia"):
        gezien += 1
        titel_rauw, _, romp = d["text"].partition("\n")
        titel = _TITEL_HAAKJES.sub("", titel_rauw).strip()
        regels = [r.strip() for r in romp.split("\n") if len(r.strip()) > 40 and not r.startswith(("=", "|", "{"))]
        if titel and titel[0].isupper() and len(titel.split()) <= 6 and len(titel) >= 2:
            t = _type_uit_lead(regels[0]) if regels else None
            # De persoonvlag van `wiki_scan` zit er soms naast: "Rijnwoude"
            # (een voormalige gemeente) stond als persoon (08-11-2026). Zegt de
            # eerste zin iets anders, dan is het type niet te vertrouwen.
            if titel in personen:
                t = "persoon" if t in (None, "persoon") else "?"
            typen[titel].add(t or "?")
        if gezien % 3 or len(kandidaten) >= n_zinnen:
            continue
        for regel in regels:
            if regel.startswith(("*", "-", "!")):
                continue
            for z in _zinnen(regel):
                if not (40 <= len(z) <= 260) or not z.endswith(".") or re.search(r"[\[\]{}|=<>/\_#@]|http", z):
                    continue
                w = z.split()
                klein.update(x for x in w[1:] if x[:1].islower())
                if w[0].lower() not in verboden:
                    kandidaten.append(z)
    uit = {n: next(iter(t)) for n, t in typen.items() if len(t) == 1 and "?" not in t}
    # Achternamen als losse naam ("Rutte zei"), maar alleen als die naam niet
    # zelf een artikel heeft, niet met een tussenvoegsel ervoor staat ("van
    # Antwerpen") en niet als gewoon woord voorkomt.
    achter: Counter = Counter()
    for n, t in uit.items():
        delen = n.split()
        if t == "persoon" and len(delen) >= 2 and delen[-2].lower() not in TUSSEN and len(delen[-1]) >= 4:
            achter[delen[-1]] += 1
    for a in achter:
        if a.isalpha() and a[0].isupper() and a not in typen and klein[a.lower()] == 0:
            uit[a] = "persoon"
        # Een titel die ook de achternaam van een bekend persoon is, is
        # dubbelzinnig: "Descartes" is een artikel over een Franse gemeente en
        # werd zo een locatie in "Zelf ontwierp Descartes een versie van het
        # interactionisme" (08-11-2026). Dan liever geen type.
        elif a in uit and uit[a] != "persoon" and achter[a] >= 1:
            del uit[a]
    for w in NATIE:
        uit.setdefault(w, "diversen")
    uit.update(AFKORTING)
    print(f"  ner: {gezien:,} artikelen, {len(uit):,} namen met een type, "
          f"{sum(1 for t in typen.values() if '?' in t or len(t) > 1):,} zonder", flush=True)
    return uit, set(typen), klein, kandidaten


def _label_zin(tokens: list[str], typen: dict[str, str], alle_titels: set[str],
               klein: Counter) -> list | None:
    """[(begin, eind, type)] als elke hoofdletter in de zin te verklaren is.

    Het eerste woord heeft altijd een hoofdletter. Is het een naam die bijna
    nooit klein geschreven wordt, dan is het een naam; komt het klein vaak voor
    ("Bank", "Zee", "Er"), dan is het een gewoon woord; daartussen is het niet
    te zeggen en telt de zin niet.
    """
    spans = []
    i = 0
    while i < len(tokens):
        gevonden = None
        if tokens[i][:1].isupper():
            for lengte in range(min(6, len(tokens) - i), 0, -1):
                stuk = " ".join(tokens[i:i + lengte])
                t = typen.get(stuk)
                if t and tokens[i + lengte - 1][:1] not in ",.;:":
                    gevonden = (i, i + lengte, t)
                    break
                # Een langere naam zonder bekend type ("US Open", "Continental
                # Congress"): dan niet terugvallen op een stuk ervan.
                if lengte >= 2 and stuk in alle_titels and tokens[i + lengte - 1][:1].isupper():
                    return None
        n_klein = klein[tokens[i].lower()]
        if gevonden and gevonden[0] == 0 and gevonden[1] == 1 and n_klein >= 3:
            if n_klein < 20:
                return None
            gevonden = None
        # Een langere titel die met een gewoon eerste woord begint: "De zee" en
        # "De wind" zijn titels van films of boeken, maar aan het begin van een
        # zin is het een lidwoord met een zelfstandig naamwoord (08-11-2026).
        if gevonden and gevonden[0] == 0 and gevonden[1] > 1 and n_klein >= 20:
            gevonden = None
        # Direct na een naam nog een hoofdletterwoord: dan is de naam langer
        # dan wat we kennen ("Stichting Lucebert" werd organisatie "Stichting"
        # plus persoon "Lucebert"). Niet te zeggen, dus de zin telt niet.
        if gevonden and gevonden[1] < len(tokens) and tokens[gevonden[1]][:1].isupper():
            return None
        if gevonden:
            spans.append(gevonden)
            i = gevonden[1]
            continue
        if tokens[i][:1].isupper() and not (i == 0 and n_klein >= 20):
            return None
        i += 1
    return spans


def ner(aantal: int, rng: random.Random) -> list[dict]:
    verboden = _ijkset_namen()
    typen, alle_titels, klein, kandidaten = _scan_wikipedia(aantal * 12, verboden)
    zinnen: list[tuple[list[str], list, str]] = []
    for z in kandidaten:
        tokens = _TOKEN.findall(z)
        if not (6 <= len(tokens) <= 45) or _AFGEBROKEN.search(z):
            continue
        spans = _label_zin(tokens, typen, alle_titels, klein)
        if spans is None or any(" ".join(tokens[b:e]).lower() in verboden for b, e, _ in spans):
            continue
        zinnen.append((tokens, spans, z))
    met = [x for x in zinnen if x[1]]
    zonder = [x for x in zinnen if not x[1]]
    rng.shuffle(met)
    rng.shuffle(zonder)
    # Zinnen met een organisatie zijn zeldzaam (2% van de namen in een proef),
    # terwijl CoNLL er veel heeft; die gaan er allemaal in.
    met_org = [x for x in met if any(t == "organisatie" for _, _, t in x[1])]
    rest = [x for x in met if x not in met_org] if len(met_org) < 50000 else met
    keuze = met_org[: int(aantal * 0.3)]
    keuze += rest[: int(aantal * 0.8) - len(keuze)]
    # CoNLL heeft ook zinnen zonder enige naam; "geen namen" is ook een antwoord.
    keuze += zonder[: int(aantal * 0.2)]
    rng.shuffle(keuze)
    print(f"  ner: {len(kandidaten):,} kandidaatzinnen, {len(zinnen):,} met elke hoofdletter verklaard "
          f"({len(met):,} met namen, {len(met_org):,} met een organisatie)", flush=True)

    def als_json(tokens, spans) -> str:
        d = {k: [] for k in NER_SLEUTELS}
        for b, e, t in spans:
            d[t].append(" ".join(tokens[b:e]))
        return json.dumps(d, ensure_ascii=False)

    vb_pool = [(" ".join(t), als_json(t, s)) for t, s, _ in keuze[:2000]]
    uit = []
    soorten: Counter = Counter()
    for tokens, spans, zin in keuze:
        soorten.update(t for _, _, t in spans)
        groep = f"ner:{hash(zin) & 0xffffffff:x}"
        if rng.random() < 0.7:
            eerder = [(NER_VORM.format(z=z), a) for z, a in rng.sample(vb_pool, rng.randint(0, 5))]
            uit.append(_vb(NER_VORM.format(z=" ".join(tokens)), als_json(tokens, spans), "ner",
                           "ner_json", eerder=eerder or None, bron="wikipedia", groep=groep))
            continue
        vorm, soort = rng.choice(NER_VRIJ)
        namen = [(" ".join(tokens[b:e]), t) for b, e, t in spans]
        if soort == "per":
            lijst = [n for n, t in namen if t == "persoon"]
            antwoord = (", ".join(lijst) + ".") if lijst else "Er wordt geen persoon genoemd."
        elif soort == "loc":
            lijst = [n for n, t in namen if t == "locatie"]
            antwoord = (", ".join(lijst) + ".") if lijst else "Er wordt geen plaats of land genoemd."
        elif soort == "pl":
            regels = []
            for t, kop in (("persoon", "Personen"), ("locatie", "Plaatsen"), ("organisatie", "Organisaties")):
                lijst = [n for n, tt in namen if tt == t]
                if lijst:
                    regels.append(f"{kop}: {', '.join(lijst)}")
            antwoord = "\n".join(regels) if regels else "Er worden geen personen, plaatsen of organisaties genoemd."
        else:
            antwoord = ("\n".join(f"- {n} ({NER_NAAM[t]})" for n, t in namen)
                        if namen else "Er staan geen namen in deze zin.")
        uit.append(_vb(vorm.format(z=zin), antwoord, "ner", f"ner_{soort}", bron="wikipedia", groep=groep))
    print(f"  ner: typen in de labels {dict(soorten)}")
    return uit


# ==========================================================================
# sentiment: oordelen uit Kamerdebatten, gelabeld op vaste woorden
# ==========================================================================

POSITIEF = ["blij", "verheugd", "trots", "dankbaar", "enthousiast", "uitstekend", "uitstekende",
            "prachtig", "prachtige", "geweldig", "geweldige", "fantastisch", "fantastische",
            "goed nieuws", "complimenten", "compliment", "een succes", "succesvol", "succesvolle",
            "waardering", "lovend", "tevreden", "positief over", "mooie stap", "een mooi resultaat",
            "heel goed", "erg goed", "zeer goed", "uitstekend werk", "een goede zaak",
            "verheugend", "waardevol", "waardevolle", "sterk punt"]
NEGATIEF = ["teleurgesteld", "teleurstellend", "teleurstelling", "schandalig", "schande",
            "onacceptabel", "onaanvaardbaar", "kwalijk", "zorgwekkend", "verontrustend", "boos",
            "woedend", "rampzalig", "dramatisch", "onbegrijpelijk", "absurd", "fiasco", "onzin",
            "belachelijk", "frustrerend", "triest", "pijnlijk", "negatief over", "verschrikkelijk",
            "betreur", "betreuren", "slecht nieuws", "een gemiste kans", "stuitend", "beschamend",
            "ontoelaatbaar", "onbehoorlijk", "slordig", "ergerlijk", "bedroevend", "zwak"]
_POS = re.compile(r"\b(" + "|".join(map(re.escape, POSITIEF)) + r")\b", re.I)
_NEG = re.compile(r"\b(" + "|".join(map(re.escape, NEGATIEF)) + r")\b", re.I)
_ONTKEN = re.compile(r"\b(niet|geen|nooit|allerminst|weinig|nauwelijks|onvoldoende|minder)\b", re.I)
_CONTRAST = re.compile(r"\b(maar|echter|hoewel|toch|ondanks|desondanks|alhoewel|enerzijds|anderzijds|andere kant)\b", re.I)
_SPREKER = re.compile(r"^(?:De heer|Mevrouw|Minister|Staatssecretaris|De voorzitter)\b.*:$")

# Precies wat EuroEval 18 voor DBRD vraagt. DBRD kent alleen `negative` en
# `positive`, en `get_labels_str` zet ze in die volgorde. Tot 08-11-2026 stond
# hier "'positief', 'neutraal' of 'negatief'", een vorm die DBRD nooit laat zien;
# neutrale teksten komen daarom alleen nog in de vrije vormen voor.
SENT_LABELS = "'negatief' of 'positief'"
SENT_VORM = ("Document: {t}\n\nClassificeer het sentiment in het document. Antwoord met "
             + SENT_LABELS + ", en verder niets.")
SENT_VRIJ = [
    ("Is deze uitspraak positief, negatief of neutraal?\n\n\"{t}\"", None),
    ("{t}\n\nWat is de toon van deze tekst: positief, negatief of neutraal?", None),
    ("Is de spreker tevreden of ontevreden?\n\n{t}", "tevreden"),
    ("Beoordeel het sentiment van deze tekst. Kies uit positief, negatief en neutraal.\n\n{t}", None),
]


_PARTIJEN = ("VVD|PvdA|CDA|D66|SP|PVV|GroenLinks|ChristenUnie|SGP|DENK|50PLUS|FvD|JA21|BBB|NSC|Volt|"
             "Partij voor de Dieren|PvdD|Forum voor Democratie")
_SPREKER_ZELF = re.compile(r"\b(?:ik|wij|we|mijn fractie|onze fractie|mijn partij|"
                           r"(?:de )?(?:" + _PARTIJEN + r"))\b", re.I)
_BIJZIN = re.compile(r"\b(?:dat|die|waarom|omdat|wie|wat|als|zodat|waardoor)\b", re.I)
_OORDEEL_VOORAAN = re.compile(r"^(?:Het|Dat|Dit) is\b|^Wat een\b|^(?:Heel|Zeer|Echt|Ronduit)\b")


def _van_spreker(zin: str, begin: int) -> bool:
    """Is het oordeel op `begin` dat van de spreker zelf?

    Op 08-11-2026 werd "ik zie dat Europa daar heel blij mee is" positief en
    "waarom patiënten heel begrijpelijk boos zijn" negatief: het oordeelwoord
    ging over iemand anders. Nu telt het alleen met de spreker of zijn partij
    als onderwerp ("ik ben blij", "de VVD is blij") zonder bijzin ertussen, of
    als het oordeel vooraan staat ("Het is schandalig dat ...")."""
    voor = zin[:begin]
    laatste = None
    for laatste in _SPREKER_ZELF.finditer(voor[-60:]):
        pass
    if laatste and not _BIJZIN.search(voor[-60:][laatste.end():]):
        return True
    return bool(_OORDEEL_VOORAAN.match(zin)) and begin < 40 and not _BIJZIN.search(voor[3:])


def _oordeel(zin: str) -> str | None:
    pos = list(_POS.finditer(zin))
    neg = list(_NEG.finditer(zin))
    if bool(pos) == bool(neg) or _CONTRAST.search(zin) or "?" in zin:
        return None
    for m in pos + neg:
        voor = zin[max(0, m.start() - 30):m.start()]
        if _ONTKEN.search(voor) or not _van_spreker(zin, m.start()):
            return None
    return "positief" if pos else "negatief"


def sentiment(aantal: int, rng: random.Random) -> list[dict]:
    kandidaten: dict[str, list[str]] = {"positief": [], "negatief": []}
    for d in _lees_corpus("kamerdebatten"):
        alinea_s = [a.strip() for a in d["text"].split("\n\n")]
        for a in alinea_s:
            if len(a) < 120 or len(a) > 1500 or _SPREKER.match(a) or a.startswith(("De Kamer,", "overwegende", "verzoekt")):
                continue
            zinnen = _zinnen(_norm(a))
            oordelen = [_oordeel(z) for z in zinnen]
            if any(_CONTRAST.search(z) for z in zinnen) or "?" in a:
                continue
            gezet = {o for o in oordelen if o}
            # Een alinea telt als alle zinnen met een oordeel dezelfde kant op
            # gaan en geen enkele zin een gemengd oordeel heeft.
            gemengd = any(_POS.search(z) and _NEG.search(z) for z in zinnen)
            if len(gezet) != 1 or gemengd:
                continue
            label = gezet.pop()
            # Alleen het stuk rond het oordeel, hooguit vier zinnen, zodat het
            # oordeel niet verdrinkt in een betoog over iets anders.
            idx = [i for i, o in enumerate(oordelen) if o]
            b = max(0, idx[0] - rng.randint(0, 2))
            e = min(len(zinnen), idx[-1] + 1 + rng.randint(0, 1))
            stuk = " ".join(zinnen[b:e])
            if 60 <= len(stuk) <= 900:
                kandidaten[label].append(stuk)
        if min(len(v) for v in kandidaten.values()) >= aantal:
            break
    neutraal: list[str] = []
    for bron in ("wetten", "wikipedia"):
        for d in _lees_corpus(bron):
            for z in _zinnen(_norm(d["text"].split("\n", 1)[-1][:3000])):
                if 60 <= len(z) <= 400 and not _POS.search(z) and not _NEG.search(z) \
                        and not re.search(r"[\[\]{}|=<>]|http", z):
                    neutraal.append(z)
                    break
            if len(neutraal) >= aantal // 2 * (1 if bron == "wetten" else 2):
                break
    print(f"  sentiment: positief {len(kandidaten['positief']):,}, negatief "
          f"{len(kandidaten['negatief']):,}, neutraal {len(neutraal):,} kandidaten", flush=True)
    # Even veel positief als negatief. Sinds de sprekersregel (08-11-2026) zijn
    # er veel minder negatieve kandidaten (1.987 tegen 11.189), en een scheve
    # verdeling leert het model vooral "positief" zeggen.
    n_pol = min(int(aantal * 0.42), len(kandidaten["positief"]), len(kandidaten["negatief"]))
    pool = ([(t, "positief") for t in rng.sample(kandidaten["positief"], min(n_pol, len(kandidaten["positief"])))]
            + [(t, "negatief") for t in rng.sample(kandidaten["negatief"], min(n_pol, len(kandidaten["negatief"])))]
            + [(t, "neutraal") for t in rng.sample(neutraal, min(n_pol // 2, len(neutraal)))])
    rng.shuffle(pool)
    voorbeelden = pool[:1500]
    uit = []
    for tekst, label in pool:
        groep = f"sent:{hash(tekst) & 0xffffffff:x}"
        if rng.random() < 0.7 and label != "neutraal":
            eerder = [(SENT_VORM.format(t=t), l) for t, l in rng.sample(voorbeelden, rng.randint(0, 4))
                      if l != "neutraal"]
            uit.append(_vb(SENT_VORM.format(t=tekst), label, "sentiment", f"sent_{label}",
                           eerder=eerder or None, bron="kamerdebatten" if label != "neutraal" else "wetten",
                           groep=groep))
            continue
        vorm, soort = rng.choice(SENT_VRIJ)
        if soort == "tevreden":
            if label == "neutraal":
                continue
            antwoord = "Tevreden." if label == "positief" else "Ontevreden."
        else:
            antwoord = label.capitalize() + "."
        uit.append(_vb(vorm.format(t=tekst), antwoord, "sentiment", f"sent_{label}_vrij",
                       bron="kamerdebatten" if label != "neutraal" else "wetten", groep=groep))
    print(f"  sentiment: {Counter(v['soort'] for v in uit).most_common()}")
    return uit


# ==========================================================================
# vervolg: welke zin komt hierna? (de vorm van HellaSwag-nl)
# ==========================================================================

MC_VORM = ("Vraag: {vraag}\nAntwoordopties:\n{opties}\n\nBeantwoord de bovenstaande vraag "
           "met 'a', 'b', 'c' of 'd', en niets anders.")
VERVOLG_INLEIDING = ["", "", "Wat komt er waarschijnlijk hierna?\n", "Hoe gaat deze tekst verder?\n"]


def _recepten() -> list[tuple[str, str, list[str], list[str]]]:
    """(titel, inleiding, ingrediënten, stappen) uit het Wikibooks-kookboek."""
    uit = []
    for d in _lees_corpus("wikibooks"):
        kop, _, tekst = d["text"].partition("\n")
        if not kop.startswith("Kookboek/") or "/" in kop[9:]:
            continue
        titel = kop[9:].strip()
        if titel.lower() in {"receptsjabloon", "inhoud", "index"}:
            continue
        ingr, stappen, inleiding, sectie = [], [], [], None
        for regel in tekst.split("\n"):
            r = _norm(regel)
            if not r or r.startswith(("__", "<!--", "{", "|")) or "&middot;" in r:
                continue
            kl = r.strip("= ").lower()
            if r.startswith("=") or (len(r) < 40 and kl in {"ingrediënten", "benodigdheden", "bereiding",
                                                          "werkwijze", "bereidingswijze", "recept"}):
                sectie = "ingr" if kl.startswith(("ingred", "benod")) else (
                    "stap" if kl.startswith(("bereid", "werkw", "recept")) else "anders")
                continue
            r = re.sub(r"^[-*#]+\s*|^\d+[.)]\s*", "", r).strip()
            if not r:
                continue
            if sectie == "ingr":
                ingr.append(r)
            elif sectie == "stap":
                stappen.extend(_zinnen(r))
            elif sectie is None and len(r) > 30:
                inleiding.append(r)
        if len(ingr) >= 2 and len(stappen) >= 3:
            uit.append((titel, " ".join(inleiding)[:600], ingr[:25], stappen[:30]))
    return uit


def vervolg(aantal: int, rng: random.Random) -> list[dict]:
    recepten = _recepten()
    # Per document de zinnen en per zin het stuk tekst waar hij in staat. De
    # echte volgende zin moet in hetzelfde stuk staan als de context. Op
    # 08-11-2026 bleek de "echte" volgende zin vaak uit een andere alinea of
    # sectie te komen ("De hoogte aan de kerk bedraagt 60 meter." gevolgd door
    # "Belangrijke natuurgebieden zijn:"), of kwam er een overgeslagen zin
    # tussen. Dat is niet te raden, dus het leert alleen gokken. Een zin die
    # wordt weggefilterd begint daarom een nieuw stuk.
    docs: list[tuple[list[str], list[int], str]] = [(st, [0] * len(st), "wikibooks")
                                                    for _, _, _, st in recepten]
    per_bron = Counter()
    for bron, nodig in (("wikipedia", aantal), ("wikinews", aantal // 4), ("wikibooks", aantal // 4)):
        for d in _lees_corpus(bron):
            if bron == "wikibooks" and d["text"].startswith("Kookboek"):
                continue
            tekst = d["text"].split("\n", 1)[-1]
            zinnen, stuk, nr = [], [], 0
            for regel in tekst.split("\n"):
                regel = _norm(regel)
                nr += 1
                if len(regel) < 80 or regel.startswith(("=", "|", "{", "*", "-")):
                    continue
                for z in _zinnen(regel):
                    if 25 <= len(z) <= 240 and not re.search(r"[\[\]{}|=<>]|http", z) \
                            and z[-1] in ".!?\"”'" and not _AFGEBROKEN.search(z):
                        zinnen.append(z)
                        stuk.append(nr)
                    else:
                        nr += 1
            if len(zinnen) >= 8:
                docs.append((zinnen, stuk, bron))
                per_bron[bron] += 1
            if per_bron[bron] >= nodig:
                break
    print(f"  vervolg: {len(recepten):,} recepten, documenten {dict(per_bron)}", flush=True)
    uit = []
    letters = "abcd"
    pogingen = 0
    while len(uit) < aantal and pogingen < aantal * 6:
        pogingen += 1
        recept = rng.random() < 0.2
        doc, stuk, doc_bron = rng.choice(docs[:len(recepten)] if recept else docs[len(recepten):])
        if len(doc) < 6:
            continue
        i = rng.randint(1, len(doc) - 4) if len(doc) > 5 else 1
        k = rng.randint(1, min(3, i))
        if len({stuk[j] for j in range(i - k, i + 1)}) != 1:
            continue
        context = " ".join(doc[i - k:i])
        goed = doc[i]
        # Twee afleiders uit hetzelfde document (zelfde onderwerp, verkeerde
        # plek: minstens twee zinnen verder of eerder) en een uit een ander.
        ver = [j for j in range(len(doc)) if abs(j - i) >= 4 and j not in range(i - k, i)]
        if len(ver) < 2:
            continue
        afl = [doc[j] for j in rng.sample(ver, 2)]
        ander = rng.choice(docs)[0]
        if ander is doc:
            continue
        afl.append(rng.choice(ander))
        opties = [goed] + afl
        if len({o.lower() for o in opties}) < 4 or any(o in context for o in afl):
            continue
        rng.shuffle(opties)
        juist = letters[opties.index(goed)]
        vraag = rng.choice(VERVOLG_INLEIDING) + context
        blok = "\n".join(f"{letters[n]}. {o}" for n, o in enumerate(opties))
        uit.append(_vb(MC_VORM.format(vraag=vraag, opties=blok), juist, "vervolg",
                       "vervolg_recept" if recept else "vervolg_tekst",
                       bron=doc_bron, groep=f"vervolg:{id(doc)}"))
    print(f"  vervolg: letters {Counter(v['antwoord'][0] for v in uit)}")
    return uit


# ==========================================================================
# formaten: lezen en zoeken in de opmaak waarin mensen het aanleveren
# ==========================================================================

NIET_IN_TEKST = ["Dat staat niet in de tekst.", "De tekst zegt daar niets over.",
                 "Dat wordt in de tekst niet genoemd.", "Die informatie staat niet in de tekst."]
SYSTEEM_DOC = [
    "Je bent een behulpzame assistent. Beantwoord vragen alleen met de informatie uit het "
    "document hieronder. Staat het er niet in, zeg dat dan.\n\n{doc}",
    "Gebruik de volgende documenten om de vraag van de gebruiker te beantwoorden.\n\n{doc}",
    "Je helpt klanten met vragen. Dit is de informatie die je mag gebruiken:\n\n{doc}",
    "Context:\n{doc}",
    "{doc}",
]


def _vrij_lezen(doc: str, vraag: str, rng: random.Random) -> tuple[str | None, str]:
    """(systeembericht of None, gebruikersbericht) in een willekeurige vorm."""
    k = rng.random()
    if k < 0.2:
        return None, f"{doc}\n\n{vraag}"
    if k < 0.32:
        return None, f"{vraag}\n\n{doc}"
    if k < 0.5:
        return rng.choice(SYSTEEM_DOC).format(doc=doc), vraag
    if k < 0.6:
        return None, f"### Document\n{doc}\n\n### Vraag\n{vraag}"
    if k < 0.7:
        return None, f"Context: {doc}\nVraag: {vraag}\nAntwoord:"
    if k < 0.8:
        return None, f"Lees dit even:\n\n\"{doc}\"\n\n{vraag}"
    if k < 0.9:
        return None, f"{doc}\n\nVraag: {vraag}"
    return None, f"Ik heb een vraag over deze tekst: {vraag}\n\n{doc}"


def _voorbeeld(systeem: str | None, vraag: str, antwoord: str, eerder=None, **meta) -> dict:
    v = _vb(vraag, antwoord, eerder=eerder, **meta)
    return _met_systeem(systeem, v) if systeem else v


def formaten(aantal: int, rng: random.Random) -> list[dict]:
    rijen = _squad_rijen()
    rng.shuffle(rijen)
    per_titel: dict[str, list] = defaultdict(list)
    for r in rijen:
        per_titel[r[3]].append(r)
    alinea_s = list({c for c, _, _, _ in rijen})
    uit: list[dict] = []
    soorten: Counter = Counter()
    i = 0
    while len(uit) < aantal and i < len(rijen):
        c, q, a, titel = rijen[i]
        i += 1
        k = rng.random()
        groep = f"formaat:{hash(c) & 0xffffffff:x}"
        if k < 0.3:
            # Lange tekst: de alinea met het antwoord tussen alinea's uit
            # andere artikelen, op een willekeurige plek, tot ~5.500 tekens.
            stukken = [c]
            while sum(map(len, stukken)) < rng.randint(2500, 5500):
                x = rng.choice(alinea_s)
                if x not in stukken and a not in x:
                    stukken.append(x)
            rng.shuffle(stukken)
            weg = rng.random() < 0.25
            if weg:
                stukken.remove(c)
                if q.split()[-1] in " ".join(stukken):
                    continue
            doc = "\n\n".join(stukken)
            systeem, vraag = _vrij_lezen(doc, q, rng)
            antwoord = rng.choice(NIET_IN_TEKST) if weg else a
            soort = "lang_niet" if weg else "lang"
        elif k < 0.45:
            # Eerst de tekst, dan pas de vraag, in twee beurten.
            anderen = [r for r in per_titel[titel] if r[0] == c and r[1] != q]
            eerste = rng.choice(["Hier is een tekst. Ik ga er straks vragen over stellen.\n\n{d}",
                                 "Lees deze tekst:\n\n{d}", "{d}"]).format(d=c)
            ok = rng.choice(["Ik heb de tekst gelezen. Wat wil je weten?",
                             "Goed, ik heb de tekst gelezen. Stel je vraag maar.",
                             "Begrepen. Waar gaat je vraag over?"])
            eerder = [(eerste, ok)]
            if anderen and rng.random() < 0.5:
                _, q2, a2, _ = rng.choice(anderen)
                eerder.append((q2, a2))
            uit.append(_vb(q, a, "formaat", "tweebeurt", eerder=eerder, bron="squad_nl", groep=groep))
            soorten["tweebeurt"] += 1
            continue
        else:
            weg = rng.random() < 0.25
            doc = c
            if weg:
                # Een vraag over een andere alinea uit hetzelfde artikel, zodat
                # het onderwerp klopt maar het antwoord ontbreekt.
                andere = [r for r in per_titel[titel] if r[0] != c and r[2] not in c]
                if not andere:
                    continue
                _, q, a, _ = rng.choice(andere)
                if a.lower() in c.lower():
                    continue
            systeem, vraag = _vrij_lezen(doc, q, rng)
            antwoord = rng.choice(NIET_IN_TEKST) if weg else a
            soort = "kort_niet" if weg else "kort"
        uit.append(_voorbeeld(systeem, vraag, antwoord, taak="formaat", soort=soort,
                              bron="squad_nl", groep=groep))
        soorten[soort + ("_systeem" if systeem else "")] += 1
    print(f"  formaten: {dict(soorten)}")
    uit += _rag_vrij(aantal // 4, rng)
    return uit


def _rag_vrij(aantal: int, rng: random.Random) -> list[dict]:
    """De RAG-voorbeelden van ronde 3 in andere opmaak: bronnen in het
    systeembericht, met titels, of als opsomming."""
    pad = UIT_DIR / "r3-rag.jsonl.gz"
    rijen = list(_lees(pad))
    rng.shuffle(rijen)
    uit = []
    for v in rijen[:aantal]:
        p = v["prompt"]
        if p.count(GEBRUIKER) != 1:
            continue
        blok_m = re.findall(r"^\[(\d+)\] (.+)$", p, re.M)
        vraag_m = re.search(r"Vraag: (.+?)\n" + re.escape(ASSISTENT), p, re.S)
        if len(blok_m) < 2 or not vraag_m:
            continue
        vraag = vraag_m.group(1).strip()
        k = rng.random()
        if k < 0.5:
            bronnen = "\n\n".join(f"Bron {n}: {t.strip()}" for n, t in blok_m)
            systeem = rng.choice(["Je beantwoordt vragen met de bronnen hieronder en noemt de bron "
                                  "waar het antwoord vandaan komt.\n\n{b}",
                                  "Zoekresultaten:\n\n{b}"]).format(b=bronnen)
            antwoord = re.sub(r"\[(\d+)\]", r"(bron \1)", v["antwoord"].replace(EINDE, ""))
            antwoord = antwoord.replace("passage", "bron")
            nv = _voorbeeld(systeem, vraag, antwoord, taak="rag", soort="rag_systeem",
                            bron=v.get("bron", "wikipedia"), groep=v.get("groep"))
        else:
            bronnen = "\n\n".join(f"[{n}] {t.strip()}" for n, t in blok_m)
            nv = _voorbeeld(None, f"{vraag}\n\nGebruik deze zoekresultaten:\n\n{bronnen}",
                            v["antwoord"].replace(EINDE, ""), taak="rag", soort="rag_vraag_eerst",
                            bron=v.get("bron", "wikipedia"), groep=v.get("groep"))
        uit.append(nv)
    return uit


# ==========================================================================
# uitleg: lange antwoorden uit echte tekst
# ==========================================================================

RECEPT_VRAAG = ["Hoe maak ik {t}?", "Geef me een recept voor {t}.", "Wat heb ik nodig voor {t} en "
                "hoe maak ik het?", "Recept voor {t} graag, met ingrediënten en stappen.",
                "Ik wil {t} maken. Hoe pak ik dat aan?"]
UITLEG_VRAAG = ["Leg uit wat {t} is.", "Vertel me meer over {t}.", "Wat weet je over {t}?",
                "Wie of wat is {t}? Geef een uitgebreid antwoord.", "Kun je iets vertellen over {t}?",
                "Schrijf een uitleg over {t}."]


def uitleg(aantal: int, rng: random.Random) -> list[dict]:
    uit: list[dict] = []
    # 1. Burgervragen van Rijksoverheid, met het hele antwoord (CC0).
    n_ro = 0
    for d in _lees_corpus("rijksoverheid"):
        m = d.get("meta") or {}
        vraag, antwoord = m.get("vraag"), m.get("antwoord")
        if not vraag or not antwoord or m.get("soort") != "vraag-en-antwoord":
            continue
        # "Lees voor" en "Bekijk ..." zijn knoppen en links van de site, geen
        # tekst (gezien op 08-11-2026: "**Lees voor Informatie over cao**").
        alinea_s = [_norm(a) for a in antwoord.split("\n") if _norm(a)
                    and not (len(_norm(a)) < 120 and not _norm(a).endswith(".")
                             and _norm(a).startswith(("Lees voor", "Bekijk ", "Ga naar ", "Download ",
                                                      "Bereken ", "Doe de ", "Zoek ", "Check ")))]
        tekst, n = [], 0
        for a in alinea_s:
            if n + len(a) > 1800:
                break
            # Een tussenkop zonder punt wordt een vetgedrukte kop, zoals op de site.
            tekst.append(f"**{a}**" if len(a) < 90 and not a.endswith((".", "?", ":", ";")) else a)
            n += len(a)
        # Afgekapt op 1.800 tekens: een kop zonder tekst eronder hoort er niet
        # aan te hangen ("**Veilig zwemmen**", "Inhoudelijke vragen over
        # cao-bepalingen?" als laatste regel).
        while tekst and len(tekst[-1]) < 90 and (tekst[-1].startswith("**") or tekst[-1].endswith(("?", ":"))):
            n -= len(tekst.pop())
        if len(tekst) < 2 or n < 250:
            continue
        vraag = _norm(vraag)
        if rng.random() < 0.3:
            vraag = rng.choice(["Weet jij: ", "Vraagje: ", "Hoi, ", ""]) + vraag[0].lower() + vraag[1:]
        uit.append(_vb(vraag, "\n\n".join(tekst), "uitleg", "rijksoverheid", bron="rijksoverheid",
                       groep=f"ro:{d['id']}"))
        n_ro += 1
        # Samenvatten: de eerste alinea van een Rijksoverheid-antwoord is een
        # korte samenvatting van de rest van de pagina, door de redactie zelf
        # geschreven. Telt alleen als de rest lang genoeg is en de
        # samenvatting er grotendeels uit volgt (inhoudswoorden komen terug).
        kort, rest = alinea_s[0], "\n".join(alinea_s[1:])
        woorden = {w for w in re.findall(r"[a-zà-ÿ]{6,}", kort.lower())}
        if 1 <= len(_zinnen(kort)) <= 3 and 800 <= len(rest) <= 5000 and woorden and \
                sum(w in rest.lower() for w in woorden) / len(woorden) >= 0.6:
            opdracht = rng.choice(["Vat deze tekst samen in een paar zinnen.\n\n{t}",
                                   "{t}\n\nWat is de kern van deze tekst? Kort graag.",
                                   "Geef een korte samenvatting:\n\n{t}",
                                   "Samenvatting van deze tekst in maximaal drie zinnen?\n\n{t}"])
            uit.append(_vb(opdracht.format(t=rest), kort, "samenvatten", "ro_samenvatting",
                           bron="rijksoverheid", groep=f"ro:{d['id']}"))
            n_ro += 1
    # 2. Recepten uit het Wikibooks-kookboek.
    n_rec = 0
    for titel, inl, ingr, stappen in _recepten():
        naam = titel.lower() if not titel.isupper() else titel
        stap_deel = ["Bereiding:", *[f"{n}. {s}" for n, s in enumerate(stappen, 1)]]
        if all(_ingr_heel(x) for x in ingr):
            deel = ["Ingrediënten:", *[f"- {x}" for x in ingr], "", *stap_deel]
        else:
            deel = stap_deel
        antwoord = (inl + "\n\n" if inl and rng.random() < 0.5 else "") + "\n".join(deel)
        for _ in range(2):
            uit.append(_vb(rng.choice(RECEPT_VRAAG).format(t=naam), antwoord, "uitleg", "recept",
                           bron="wikibooks", groep=f"recept:{titel}"))
            n_rec += 1
    # 3. "Leg uit wat X is" met de hele inleiding van een groot artikel. Alleen
    # grote artikelen: daarover staat genoeg in het corpus dat het model het
    # bij het voortrainen heeft gezien, en daar mag het uitgebreid over zijn.
    verboden = _ijkset_namen()
    n_wiki = 0
    doel = max(0, aantal - len(uit))
    for d in _lees_corpus("wikipedia"):
        if n_wiki >= doel:
            break
        tekst = d["text"]
        titel, _, romp = tekst.partition("\n")
        if len(romp) < 12000 or titel.lower() in verboden:
            continue
        # Het corpus heeft geen kopjes meer, alleen alinea's: neem de eerste
        # alinea's tot ongeveer 1.800 tekens, zonder een alinea af te breken.
        # De eerste echte alinea moet erbij zitten. Op 08-11-2026 begon "Schrijf
        # een korte uitleg over Maurits Cornelis Escher" met "Zijn gravures
        # verbeelden ...", omdat de eerste alinea een haak bevatte en werd
        # overgeslagen; dan liever het hele artikel niet.
        alinea_s, n, overgeslagen = [], 0, False
        for a in romp.split("\n\n"):
            a = _norm(a)
            if len(a) < 80 or re.search(r"[\[\]{}|<>]|http", a):
                if alinea_s:
                    break
                overgeslagen = overgeslagen or len(a) >= 80
                continue
            if n + len(a) > 1800 and alinea_s:
                break
            alinea_s.append(a)
            n += len(a)
        lead = "\n\n".join(alinea_s)
        if overgeslagen or not (500 <= len(lead) <= 2400):
            continue
        uit.append(_vb(rng.choice(UITLEG_VRAAG).format(t=_TITEL_HAAKJES.sub("", titel)), lead,
                       "uitleg", "wiki_lang", bron="wikipedia", groep=f"wikilang:{titel}"))
        n_wiki += 1
    print(f"  uitleg: rijksoverheid {n_ro:,}, recepten {n_rec:,}, wikipedia {n_wiki:,}")
    return uit


# ==========================================================================
# doorvragen: het laatste bericht telt
# ==========================================================================

def doorvragen(aantal: int, rng: random.Random) -> list[dict]:
    """Twee of drie korte kennisvragen in één gesprek; alleen de laatste krijgt
    loss. De vragen komen uit `bekend` en `makers` van ronde 3 en de wikifeiten
    van ronde 2, met hun echte antwoorden."""
    paren = []
    for naam in ("r3-bekend", "r3-makers"):
        for v in _lees(UIT_DIR / f"{naam}.jsonl.gz"):
            p = v["prompt"]
            if p.count(GEBRUIKER) != 1 or SYSTEEM in p:
                continue
            vraag = p.split(GEBRUIKER + "\n", 1)[1].rsplit("\n" + ASSISTENT, 1)[0].strip()
            antwoord = v["antwoord"].replace(EINDE, "").strip()
            if "<|denken|>" in antwoord or len(vraag) > 200 or _is_weigering(antwoord):
                continue
            paren.append((vraag, antwoord, v.get("groep")))
    rng.shuffle(paren)
    uit = []
    for _ in range(aantal):
        k = rng.choice([2, 2, 3])
        gekozen = rng.sample(paren, k)
        eerder = [(q, a) for q, a, _ in gekozen[:-1]]
        q, a, g = gekozen[-1]
        if rng.random() < 0.3:
            voor = rng.choice(["En ", "Nog een vraag: ", "Andere vraag: ", "Oké. "])
            q = voor + (q if voor.endswith(". ") else q[0].lower() + q[1:])
        uit.append(_vb(q, a, "doorvragen", f"doorvragen_{k}", eerder=eerder, bron="wikipedia", groep=g))
    return uit


# ==========================================================================
# systeem: een systeembericht dat iets vraagt, en het antwoord dat zich eraan houdt
# ==========================================================================

ROLLEN = ["Je bent Boterham, een behulpzame Nederlandstalige assistent.",
          "Je bent een vriendelijke assistent die korte, duidelijke antwoorden geeft.",
          "Je bent een assistent voor een gemeente en helpt inwoners met hun vragen.",
          "Je helpt leerlingen met hun huiswerk.",
          "Beantwoord vragen eerlijk. Zeg het als je iets niet weet."]


def systeem(aantal: int, rng: random.Random) -> list[dict]:
    """Bestaande voorbeelden met een systeembericht ervoor.

    Twee soorten. Een rol die het antwoord niet verandert, zodat een
    systeembericht het model niet van zijn stuk brengt; dat is wat een
    chatinterface standaard meestuurt. En een regel die wel iets verandert en
    die we kunnen controleren: "zo min mogelijk woorden" bij een extractieve
    vraag met een antwoord van één woord.
    """
    rijen = [v for v in _lees(UIT_DIR / "ronde3-schoon.jsonl.gz")
             if v["prompt"].count(GEBRUIKER) == 1 and SYSTEEM not in v["prompt"]]
    rng.shuffle(rijen)
    uit = []
    for v in rijen:
        if len(uit) >= aantal:
            break
        nv = dict(v)
        if v.get("taak") == "extractief" and len(v["antwoord"].replace(EINDE, "").split()) == 1 \
                and rng.random() < 0.5:
            nv = _met_systeem("Antwoord altijd met zo min mogelijk woorden.", nv)
            nv["soort"] = "systeem_kort"
        else:
            nv = _met_systeem(rng.choice(ROLLEN), nv)
            nv["soort"] = "systeem_rol"
        nv["taak"] = v.get("taak")
        uit.append(nv)
    return uit


# ==========================================================================
# mix
# ==========================================================================

# Herhaling uit ronde 3, zodat wat daar goed ging niet wegzakt. Lezen weer
# omhoog (ronde 3 ging op de ijkset van 17 naar 13 van de 18 met 20.000).
HERHALING = {"extractief": 30000, "meerkeuze": 12000, "grammatica": 14000, "som": 8000,
             "rag": 10000, "samenvatten": 16000, "wikifeit": 8000, "taal": 6000,
             "onthouding": 3000, "vertalen": 4000, "openvraag": 4000, "gesprek": 8000,
             "onbestaand": 2500, "opdracht": 3000, "geenkennis": 1000, "kennis": 1500,
             "onbegrepen": 800}
NIEUW = ["ner", "sentiment", "vervolg", "formaten", "uitleg", "doorvragen", "systeem"]

# De finale ronde (`--deel mix --finale`). Drie delen uit `bouw_standaard.py`
# erbij, en de handgeschreven kennis en de onbestaande namen vaker: op de
# standaardtoets van 08-11-2026 haalde r3 bij identiteit 3 van 5 en bij
# onthouding 0 van 4. "Hoeveel provincies heeft Nederland?" stond in de data,
# maar met "Noem ze allemaal." erachter gaf r3 alleen die laatste zin terug,
# dus de vraagvormen van `kennis` moeten vaker langskomen.
HERHALING_FINALE = {**HERHALING, "kennis": 6000, "onbestaand": 3500, "som": 10000,
                    "onthouding": 11000, "geenkennis": 1500}
# Onthouding terug op het niveau van ronde 3. In de proef van 08-11-2026 stond
# het op 3.000 (ronde 3 had 11.235) en ging het in alle drie de metingen
# achteruit: ijkset 6 naar 4 van 14, standaardtoets 0 van 4, val-loss op
# onthouding 0,339 naar 0,437. Weet-niet over het geheel zakte van 8,9% naar
# 6,5%; met deze aantallen komt het weer rond het niveau van ronde 3.
# "kennis" is hier een verse bouw van `bouw_kennis.py --uit r4-kennis`: de
# identiteitsvragen kregen op 08-11-2026 aliassen erbij ("Waar komt jouw kennis
# vandaan?", "Spreek je ook Engels?"), want r3 antwoordde op zulke vragen dat het
# ook Engels en Frans sprak.
NIEUW_FINALE = NIEUW + ["standaard", "grenzen", "onbekend", "kennis"]


def _toetsvragen() -> set[str]:
    """De vragen van de chattest en de standaardtoets, genormaliseerd. Die
    mogen letterlijk niet in de trainingsdata staan, anders meet de toets
    geheugen."""
    import importlib.util
    uit: set[str] = set()
    for naam in ("chattest", "standaardtest"):
        spec = importlib.util.spec_from_file_location(naam, ROOT / "scripts" / f"{naam}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for item in mod.VRAGEN:
            tekst = item[2][-1][1] if naam == "chattest" else item[2]
            uit.add(re.sub(r"\W+", " ", tekst.lower()).strip())
    return uit


def _laatste_vraag(v: dict) -> str:
    p = v.get("prompt", "").rsplit(GEBRUIKER, 1)[-1].split(ASSISTENT, 1)[0]
    return re.sub(r"\W+", " ", p.lower()).strip()


def mix(rng: random.Random, finale: bool = False) -> list[dict]:
    from src.data.decontaminate import Decontaminator
    decon = Decontaminator.uit_schijf()
    uit: list[dict] = []
    herkomst: Counter = Counter()
    for naam in (NIEUW_FINALE if finale else NIEUW):
        pad = UIT_DIR / f"r4-{naam}.jsonl.gz"
        if not pad.exists():
            raise SystemExit(f"Ontbreekt: {pad}")
        for v in _lees(pad):
            uit.append(v)
            herkomst[naam] += 1
    per_taak: dict[str, list] = defaultdict(list)
    for v in _lees(UIT_DIR / "ronde3-schoon.jsonl.gz"):
        per_taak[v.get("taak")].append(v)
    print("  taken in ronde 3: " + ", ".join(f"{t} {len(x):,}" for t, x in per_taak.items()))
    for taak, n in (HERHALING_FINALE if finale else HERHALING).items():
        rng.shuffle(per_taak[taak])
        uit += per_taak[taak][:n]
        herkomst[f"herhaling:{taak}"] += min(n, len(per_taak[taak]))
    schoon = [v for v in uit if decon.schoon(f"{v.get('prompt', '')} {v.get('antwoord', '')}")]
    print(f"  besmet en weggelaten: {len(uit) - len(schoon):,}")
    toets = _toetsvragen()
    voor = len(schoon)
    schoon = [v for v in schoon if _laatste_vraag(v) not in toets]
    print(f"  letterlijk een toetsvraag en weggelaten: {voor - len(schoon):,}")
    for k, n in herkomst.most_common():
        print(f"    {k:<34}{n:>8,}")
    weg = Counter(v.get("taak") for v in schoon if _is_weigering(v["antwoord"]))
    tot = Counter(v.get("taak") for v in schoon)
    print("  weet-niet per taak: " + ", ".join(f"{t} {100 * weg[t] / tot[t]:.0f}%" for t in tot if weg[t]))
    print(f"  weet-niet over het geheel: {100 * sum(weg.values()) / len(schoon):.1f}%")
    return schoon


DELEN = {
    "ner": (ner, 16000),
    "sentiment": (sentiment, 12000),
    "vervolg": (vervolg, 16000),
    "formaten": (formaten, 24000),
    "uitleg": (uitleg, 9000),
    "doorvragen": (doorvragen, 6000),
    "systeem": (systeem, 8000),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deel", default="alles", choices=["alles", "mix", *DELEN])
    p.add_argument("--aantal", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261107)
    p.add_argument("--finale", action="store_true",
                   help="met standaard, grenzen en onbekend; schrijft ronde4-finale(-schoon)")
    a = p.parse_args()
    if a.deel == "mix":
        vb = mix(random.Random(f"{a.seed}:mix"), finale=a.finale)
        random.Random(a.seed).shuffle(vb)
        naam = "ronde4-finale" if a.finale else "ronde4"
        pad = schrijf(naam, vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")
        from src.data.schoon_ronde import schoon
        schone, rapport = schoon(vb)
        pad = schrijf(f"{naam}-schoon", schone)
        print(f"  {len(schone):,} over na schoonmaak in {pad.name}: "
              + ", ".join(f"{k} {n:,}" for k, n in rapport["weg_totaal"].items()))
        return
    delen = list(DELEN) if a.deel == "alles" else [a.deel]
    for naam in delen:
        functie, standaard = DELEN[naam]
        rng = random.Random(f"{a.seed}:{naam}")
        print(f"\n[{naam}]", flush=True)
        vb = functie(a.aantal or standaard, rng)
        rng.shuffle(vb)
        pad = schrijf(f"r4-{naam}", vb)
        soorten = Counter(v["soort"] for v in vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")
        print("  " + ", ".join(f"{k} {n:,}" for k, n in soorten.most_common(12)))


if __name__ == "__main__":
    main()
