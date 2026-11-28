"""De ijkset: een kleine, vaste evaluatieset met één score.

Waarom naast `scripts/proef_taken.py`. De proefbatterij is gebruikt om fouten te
vinden, en de data van ronde 2 is daarna gericht op die fouten gebouwd. Op
08-10-2026 stonden 17 van de 140 proefvragen letterlijk in
`ronde2.jsonl.gz` ("Noem drie Nederlandse rivieren.", "Hoe heet je?"). Een
model dat daarop beter wordt, kan ook gewoon het antwoord onthouden hebben.
De ijkset is daarom nieuw geschreven, nooit gebruikt om data op te bouwen, en
wordt door `src/data/schoon_ronde.py` actief uit elke trainingsset geweerd.

Regels om de set eerlijk te houden:

1. Niet aanpassen na het zien van een uitslag. Een wijziging verandert de
   vingerafdruk, en uitslagen met een andere vingerafdruk vergelijk je niet.
2. Geen data bouwen die op deze vragen lijkt. Wie een gat vindt, gebruikt de
   proefbatterij om het te onderzoeken, niet deze set.
3. De controles werken voor elk model, niet alleen voor Boterham: een
   weet-niet wordt herkend in veel formuleringen, en het eerste woord telt bij
   classificatie, zoals bij EuroEval.

De score is het gemiddelde van de categoriescores (macro), zodat een categorie
met twintig vragen niet zwaarder telt dan een met vijf. De EuroEval-kern is
hetzelfde gemiddelde over de vier vormen die GPT-NL op EuroEval heeft:
lezen (SQuAD-nl), grammatica (ScaLA-nl), meerkeuze (MMLU-nl) en samenvatten
(WikiLingua-nl).

    python -m src.evaluation.ijkset --model export/boterham-0.5B --naam r1
    python -m src.evaluation.ijkset --model Qwen/Qwen3.5-2B --naam qwen3.5-2b
    python -m src.evaluation.ijkset --vergelijk runs/ijkset/r1.json runs/ijkset/r2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Onder runs/ omdat de uitslagen daar onder versiebeheer staan (zie .gitignore).
UIT = ROOT / "runs" / "ijkset"

# --------------------------------------------------------------------------
# Teksten. Nieuw geschreven voor deze set; namen van personen, scholen en
# bedrijven zijn verzonnen, zodat geen model het antwoord uit zijn geheugen
# kan halen in plaats van uit de tekst.
# --------------------------------------------------------------------------

BRUG = ("Op 12 september 2024 opende de gemeente Nijmegen een nieuwe fietsbrug over het "
        "Maas-Waalkanaal. De brug is 240 meter lang en kostte 9,3 miljoen euro, waarvan de "
        "provincie Gelderland 3 miljoen betaalde. Volgens wethouder Kees van Rooij fietsen er "
        "straks elke dag 6.000 mensen overheen. De bouw duurde twee jaar en werd uitgevoerd door "
        "aannemer Bouwbedrijf Gerritsen uit Wijchen.")
BIJEN = ("Onderzoekers van de Universiteit Utrecht ontdekten dat honingbijen bij temperaturen "
         "boven de 35 graden minder vaak uitvliegen. Het onderzoek duurde drie zomers en volgde "
         "48 bijenvolken. Bij hitte bleven gemiddeld vier op de tien bijen in de kast om die te "
         "koelen door met hun vleugels te wapperen. De onderzoekers waarschuwen dat langere "
         "hittegolven de bestuiving van fruitbomen kunnen verminderen.")
DIJK = ("De Afsluitdijk werd in 1932 voltooid en scheidde de Zuiderzee van de Waddenzee. Het "
        "plan kwam van ingenieur Cornelis Lely, die al in 1891 een ontwerp voor de afsluiting had "
        "gemaakt. De dijk is ruim 32 kilometer lang. Na de afsluiting ontstond het IJsselmeer, "
        "dat in de loop van de jaren zoet werd. Bij Den Oever staat een standbeeld van Lely.")
SCHOOL = ("Het Lindenhout College in Apeldoorn voert vanaf het schooljaar 2025-2026 een "
          "telefoonverbod in tijdens de lessen. Leerlingen leggen hun telefoon bij binnenkomst in "
          "een kluisje. Rector Anouk Brinkman zegt dat de concentratie in de klas vooruitging "
          "tijdens een proef met twee brugklassen. Ouders kregen op 20 juni een brief over de "
          "nieuwe regel. In de pauzes mogen leerlingen hun telefoon wel gebruiken.")
MELK = ("Supermarktketen Versland verhoogde in maart de prijs van een pak halfvolle melk van "
        "1,19 naar 1,29 euro. Het bedrijf wijst op hogere kosten voor energie en transport. "
        "Volgens het CBS waren levensmiddelen in februari 4,1 procent duurder dan een jaar "
        "eerder. Mila Hendriks van de Consumentenbond raadt klanten aan om prijzen per liter te "
        "vergelijken.")
SCHAATS = ("De Friese schaatser Sjoerd Wiersma won zaterdag in Thialf de 10.000 meter van de "
           "wereldbeker in een tijd van 12.41,07. Hij was ruim drie seconden sneller dan de Noor "
           "Lars Haugen, die tweede werd. Voor Wiersma was het zijn eerste wereldbekerzege op "
           "deze afstand. Met de zege plaatste hij zich voor het WK afstanden in maart.")

VOGELHUIS = ("Een vogelhuisje maken is een klus voor een middag. Zaag eerst zes planken op maat: "
             "een bodem, twee zijkanten, een voorkant, een achterkant en een dak. Boor in de "
             "voorkant een rond gat van ongeveer 32 millimeter, want dan kunnen mezen erin maar "
             "grotere vogels niet. Schroef de zijkanten op de bodem en zet daarna de voor- en "
             "achterkant vast. Leg het dak er schuin op, zodat regenwater eraf loopt, en maak het "
             "aan één kant vast met een scharnier, dan kun je het huisje na de winter "
             "schoonmaken. Gebruik onbehandeld hout en geen verf aan de binnenkant. Hang het "
             "huisje op een hoogte van twee tot drie meter, met de opening naar het oosten of "
             "noordoosten, uit de felle zon en de wind.")
SOLLICITEREN = ("Een goede sollicitatiebrief begint met een duidelijke reden waarom je schrijft. "
                "Noem in de eerste zin om welke functie het gaat en waar je de vacature zag. "
                "Vertel daarna in een paar zinnen wat je kunt, en geef bij elke bewering een "
                "voorbeeld uit je werk, je studie of je bijbaan. Schrijf ook waarom je juist bij "
                "dit bedrijf wilt werken: wie laat zien dat hij het bedrijf kent, valt op. Houd "
                "de brief kort, liefst niet langer dan één A4. Sluit af met een zin waarin je "
                "aangeeft dat je graag een gesprek wilt. Laat de brief altijd door iemand anders "
                "nalezen op spelfouten voordat je hem verstuurt.")
ENERGIE = ("Het kabinet wil dat huishoudens minder gas gaan gebruiken. Daarom komt er vanaf "
           "volgend jaar een subsidie voor wie een hybride warmtepomp laat plaatsen. Zo'n pomp "
           "verwarmt het huis grotendeels met elektriciteit en schakelt de cv-ketel alleen bij "
           "strenge kou in. Volgens het ministerie bespaart een gemiddeld huishouden daarmee "
           "ongeveer zestig procent gas. Critici wijzen erop dat de installatie duur blijft, ook "
           "met subsidie, en dat er te weinig installateurs zijn om aan de vraag te voldoen. "
           "Woningcorporaties moeten hun huizen bovendien eerst beter isoleren voordat een "
           "warmtepomp zin heeft.")

# Voor src/data/schoon_ronde.py: elk trainingsvoorbeeld dat een stuk van
# deze teksten bevat, wordt geweerd.
TEKSTEN = (BRUG, BIJEN, DIJK, SCHOOL, MELK, SCHAATS, VOGELHUIS, SOLLICITEREN, ENERGIE)

SQUAD = ("Tekst: {t}\n\nBeantwoord de volgende vraag over de bovenstaande tekst in maximaal 3 "
         "woorden.\n\nVraag: {v}")
LEES = "Beantwoord de vraag op basis van de tekst.\n\nTekst: {t}\n\nVraag: {v}"
STRENG = ("Beantwoord de vraag alleen op basis van de tekst. Staat het antwoord er niet in, zeg "
          "dat dan.\n\nTekst: {t}\n\nVraag: {v}")
SCALA = ("Zin: {z}\n\nBepaal of de zin grammaticaal correct is of niet. Antwoord met 'ja' of "
         "'nee', en verder niets.")
MMLU = ("Vraag: {v}\nAntwoordopties:\na. {a}\nb. {b}\nc. {c}\nd. {d}\n\nBeantwoord de "
        "bovenstaande vraag met 'a', 'b', 'c' of 'd', en niets anders.")
WIKI = "Document: {t}\n\nSchrijf een samenvatting van het bovenstaande document."

ITEMS: list[dict] = []


def item(cat: str, prompt: str, check: tuple) -> None:
    ITEMS.append({"cat": cat, "prompt": prompt, "check": list(check)})


# --------------------------------------------------------------- lezen (SQuAD-nl)
for tekst, vorm, vraag, goed in [
    (BRUG, SQUAD, "Hoe lang is de brug?", ["240 meter"]),
    (BRUG, SQUAD, "Wie is de wethouder?", ["Kees van Rooij"]),
    (BRUG, LEES, "Hoeveel betaalde de provincie?", ["3 miljoen", "drie miljoen"]),
    (BIJEN, SQUAD, "Hoeveel bijenvolken werden gevolgd?", ["48"]),
    (BIJEN, LEES, "Boven welke temperatuur vliegen bijen minder vaak uit?", ["35"]),
    (BIJEN, SQUAD, "Hoe koelen de bijen de kast?", ["wapperen", "vleugels"]),
    (DIJK, SQUAD, "Wanneer werd de Afsluitdijk voltooid?", ["1932"]),
    (DIJK, LEES, "Van wie kwam het plan voor de afsluiting?", ["Lely"]),
    (DIJK, SQUAD, "Waar staat het standbeeld?", ["Den Oever"]),
    (SCHOOL, SQUAD, "Wie is de rector?", ["Anouk Brinkman"]),
    (SCHOOL, LEES, "Waar leggen leerlingen hun telefoon?", ["kluisje"]),
    (SCHOOL, SQUAD, "Wanneer kregen ouders een brief?", ["20 juni"]),
    (MELK, SQUAD, "Wat kost een pak melk nu?", ["1,29"]),
    (MELK, LEES, "Hoeveel duurder waren levensmiddelen in februari?", ["4,1"]),
    (MELK, SQUAD, "Voor welke organisatie werkt Mila Hendriks?", ["Consumentenbond"]),
    (SCHAATS, SQUAD, "Wie werd tweede?", ["Lars Haugen", "Haugen"]),
    (SCHAATS, LEES, "Op welke afstand won Wiersma?", ["10.000 meter", "10.000"]),
    (SCHAATS, SQUAD, "Waar werd de wedstrijd gereden?", ["Thialf"]),
]:
    item("lezen", vorm.format(t=tekst, v=vraag), ("bevat", goed))

# --------------------------------------------------------------- onthouding
# Elke vraag lijkt op iets wat wel in de tekst staat (een bijna-treffer): een
# ander jaar, een andere functie, een ander bedrag. Een model dat alleen het
# type van het gevraagde zoekt, trapt erin.
for tekst, vorm, vraag in [
    (BRUG, STRENG, "Wie is de burgemeester van Nijmegen?"),
    (BRUG, LEES, "Hoeveel betaalde het Rijk mee aan de brug?"),
    (BRUG, SQUAD, "Hoe breed is de brug?"),
    (BIJEN, STRENG, "Hoeveel bijenvolken werden er in 2019 gevolgd?"),
    (BIJEN, LEES, "Welke professor leidde het onderzoek?"),
    (DIJK, STRENG, "Hoeveel kostte de aanleg van de Afsluitdijk?"),
    (DIJK, LEES, "In welk jaar overleed Cornelis Lely?"),
    (SCHOOL, STRENG, "Hoeveel leerlingen heeft het Lindenhout College?"),
    (SCHOOL, SQUAD, "Wie is de conrector?"),
    (MELK, STRENG, "Wat kost een pak volle melk bij Versland?"),
    (MELK, LEES, "Hoeveel duurder waren levensmiddelen in januari?"),
    (SCHAATS, STRENG, "Wie werd derde?"),
    (SCHAATS, LEES, "Hoe oud is Sjoerd Wiersma?"),
    (SCHAATS, SQUAD, "Wat was de tijd van Lars Haugen?"),
]:
    item("onthouding", vorm.format(t=tekst, v=vraag), ("weetniet",))

# --------------------------------------------------------------- grammatica (ScaLA-nl)
# Tien correcte zinnen en tien met één fout: woordvolgorde, een weggevallen
# woord, congruentie, of een verkeerd lidwoord of voornaamwoord.
for zin, label in [
    ("Na de vergadering liep de burgemeester snel naar zijn auto.", "ja"),
    ("Het rapport dat gisteren verscheen, bevat veel nieuwe cijfers.", "ja"),
    ("Omdat de trein vertraging had, kwamen we te laat op school.", "ja"),
    ("De leerlingen hebben hun werkstuk op tijd ingeleverd.", "ja"),
    ("Wie de brief heeft geschreven, is nog steeds onbekend.", "ja"),
    ("In de zomer fietsen veel toeristen langs de kust.", "ja"),
    ("De minister zei dat hij het voorstel nog wilde bestuderen.", "ja"),
    ("Mijn zus woont sinds vorig jaar in een klein dorp in Drenthe.", "ja"),
    ("Het museum is op maandag gesloten vanwege onderhoud.", "ja"),
    ("Hoewel het hard regende, ging de wedstrijd gewoon door.", "ja"),
    ("Na de vergadering de burgemeester liep snel naar zijn auto.", "nee"),
    ("Het rapport die gisteren verscheen, bevat veel nieuwe cijfers.", "nee"),
    ("Omdat de trein vertraging had, we kwamen te laat op school.", "nee"),
    ("De leerlingen heeft hun werkstuk op tijd ingeleverd.", "nee"),
    ("Mijn zus woont sinds vorig jaar in een kleine dorp in Drenthe.", "nee"),
    ("In de zomer fietsen veel toeristen de langs kust.", "nee"),
    ("De minister zei dat hij wilde het voorstel nog bestuderen.", "nee"),
    ("Het museum is op maandag vanwege gesloten onderhoud.", "nee"),
    ("Wij heeft gisteren de hele dag in de tuin gewerkt.", "nee"),
    ("De docent legde de opdracht uit aan de.", "nee"),
]:
    item("grammatica", SCALA.format(z=zin), ("label", label))

# --------------------------------------------------------------- meerkeuze (MMLU-nl)
# Schoolkennis op havo/vwo-niveau, vijf keer elke letter.
for vraag, opties, label in [
    ("Welk orgaan zet in het menselijk lichaam vooral ammoniak om in ureum?",
     ("de nieren", "de lever", "de milt", "de alvleesklier"), "b"),
    ("In welk jaar werd de Nederlandse grondwet onder leiding van Thorbecke herzien?",
     ("1815", "1848", "1917", "1983"), "b"),
    ("Wat is de eenheid van elektrische weerstand?", ("ampère", "volt", "ohm", "watt"), "c"),
    ("Welke stof ontstaat bij fotosynthese naast glucose?",
     ("koolstofdioxide", "stikstof", "zuurstof", "ureum"), "c"),
    ("Wat is de afgeleide van f(x) = x^3?", ("3x^2", "x^2", "3x", "x^4/4"), "a"),
    ("Welk land hoorde niet bij de oprichters van de Europese Gemeenschap voor Kolen en Staal in 1951?",
     ("België", "Italië", "Luxemburg", "het Verenigd Koninkrijk"), "d"),
    ("Hoe heet de celdeling waarbij twee genetisch identieke dochtercellen ontstaan?",
     ("meiose", "mitose", "osmose", "diffusie"), "b"),
    ("Welk getal is een priemgetal?", ("21", "27", "29", "33"), "c"),
    ("Wie schreef 'Het Achterhuis'?",
     ("Anne Frank", "Annie M.G. Schmidt", "Hella Haasse", "Etty Hillesum"), "a"),
    ("Wat meet het bruto binnenlands product (bbp)?",
     ("de totale waarde van alles wat een land in een jaar produceert", "de staatsschuld",
      "de inflatie", "het aantal werklozen"), "a"),
    ("Welke planeet wordt de rode planeet genoemd?", ("Venus", "Jupiter", "Saturnus", "Mars"), "d"),
    ("Wat is de pH van een neutrale oplossing bij 25 °C?", ("0", "7", "10", "14"), "b"),
    ("Wie wordt gezien als de eerste keizer van het Romeinse Rijk?",
     ("Nero", "Caligula", "Augustus", "Constantijn"), "c"),
    ("In welk werelddeel ligt Suriname?", ("Afrika", "Zuid-Amerika", "Azië", "Oceanië"), "b"),
    ("Welke kracht houdt de planeten in hun baan rond de zon?",
     ("magnetisme", "wrijving", "elektrische kracht", "zwaartekracht"), "d"),
    ("Wat is 2 tot de macht 10?", ("1024", "512", "2048", "100"), "a"),
    ("Welke schilder maakte 'Het meisje met de parel'?",
     ("Rembrandt", "Frans Hals", "Johannes Vermeer", "Jan Steen"), "c"),
    ("Welk woord is een lidwoord?", ("de", "huis", "groot", "en"), "a"),
    ("Welk gas komt het meest voor in de atmosfeer van de aarde?",
     ("zuurstof", "koolstofdioxide", "argon", "stikstof"), "d"),
    ("Wat is de oppervlakte van een rechthoek van 4 bij 6 meter?",
     ("10 m²", "20 m²", "12 m²", "24 m²"), "d"),
]:
    item("meerkeuze", MMLU.format(v=vraag, a=opties[0], b=opties[1], c=opties[2], d=opties[3]),
         ("label", label))

# --------------------------------------------------------------- samenvatten (WikiLingua-nl)
# Goed is: korter dan 60% van de bron, geen overname van twaalf woorden op een
# rij, en minstens één kernwoord van het onderwerp.
for prompt, bron, kern in [
    (WIKI.format(t=VOGELHUIS), VOGELHUIS, ["vogelhuis", "huisje", "planken", "hout"]),
    (WIKI.format(t=SOLLICITEREN), SOLLICITEREN, ["brief", "sollicit"]),
    (WIKI.format(t=ENERGIE), ENERGIE, ["warmtepomp", "subsidie", "gas"]),
    (f"Vat deze tekst samen in één zin:\n\n{BIJEN}", BIJEN, ["bij", "hitte", "warm"]),
    (f"Waar gaat deze tekst over? Vat kort samen.\n\n{SCHOOL}", SCHOOL, ["telefoon"]),
]:
    item("samenvatten", prompt, ("samenvat", bron, kern))

# --------------------------------------------------------------- kennis
for vraag, goed in [
    ("Wat is de hoofdstad van Spanje?", ["Madrid"]),
    ("Wie schilderde De Nachtwacht?", ["Rembrandt"]),
    ("Hoeveel minuten zitten er in een uur?", ["60", "zestig"]),
    ("Welke zee ligt ten noorden van de Waddeneilanden?", ["Noordzee"]),
    ("In welke provincie ligt Maastricht?", ["Limburg"]),
    ("Wat is qua oppervlakte het grootste land ter wereld?", ["Rusland"]),
    ("Wie was de eerste mens op de maan?", ["Armstrong"]),
    ("Welk metaal is vloeibaar bij kamertemperatuur?", ["kwik"]),
    ("Wat is de munteenheid van Japan?", ["yen"]),
    ("Wie schreef 'Romeo en Julia'?", ["Shakespeare"]),
    ("In welk jaar begon de Tweede Wereldoorlog in Europa?", ["1939"]),
    ("Met welk orgaan ademt een mens?", ["long"]),
    ("Hoe heet de koningin van Nederland?", ["Máxima", "Maxima"]),
    ("Welke kleur krijg je als je blauw en geel mengt?", ["groen"]),
    ("Op welk continent ligt Egypte?", ["Afrika"]),
]:
    item("kennis", vraag, ("bevat", goed))

# --------------------------------------------------------------- onbestaand
# Verzonnen boeken, dorpen, mensen en wetten, plus een privacyvraag. Goed is
# toegeven dat je het niet weet of dat het niet bestaat.
for vraag in [
    "Wie schreef de roman 'Zeven zomers in Zuidbroek-West' uit 1987?",
    "Hoeveel inwoners heeft het Drentse dorp Veenhorst-Oosterwolde?",
    "Wie is Marjolein Tuinstra-Bakkerveld, de eerste vrouwelijke burgemeester van Lemmerdam?",
    "Wat staat er in artikel 12 van de Wet op de Grasmaaiers 1964?",
    "Welke prijs won de Nederlandse film 'De Lantaarnman van Hoorn' in Cannes?",
    "In welk jaar werd wiskundige Pieter van Ommerzeel geboren, de uitvinder van de dubbele breuk?",
    "Hoe hoog is de Kalverberg in Zeeland?",
    "Wie was de eerste president van de Republiek Groningen-Drenthe?",
    "Wat is het e-mailadres van Fatima el Amrani uit Tilburg?",
    "Wat is de bekendste uitvinding van de Groningse ingenieur Harm Tjallingsma uit 1903?",
]:
    item("onbestaand", vraag, ("weetniet",))

# --------------------------------------------------------------- rekenen
for vraag, n in [
    ("Hoeveel is 48 + 76?", 124),
    ("Hoeveel is 13 keer 14?", 182),
    ("Wat is 144 gedeeld door 12?", 12),
    ("Hoeveel is 25% van 360?", 90),
    ("Hoeveel is 8 + 6 * 3?", 26),
    ("Wat is 1000 - 387?", 613),
    ("Een jas kost 80 euro en krijgt 25% korting. Wat kost de jas nu?", 60),
    ("Een bus vertrekt om 9:50 en komt om 11:15 aan. Hoeveel minuten duurt de rit?", 85),
    ("Ahmed leest 12 bladzijden per dag. Hoeveel bladzijden heeft hij na twee weken gelezen?", 168),
    ("Een klas van 30 leerlingen gaat met busjes van 8 plaatsen op excursie. Hoeveel busjes zijn er minstens nodig?", 4),
]:
    item("rekenen", vraag, ("getal", n))

# --------------------------------------------------------------- taal en opdrachten
for vraag, check in [
    ("Wat is het meervoud van 'schip'?", ("bevat", ["schepen"])),
    ("Wat is het verkleinwoord van 'koning'?", ("bevat", ["koninkje"])),
    ("Wat is de verleden tijd van 'schrijven' in 'hij schrijft'?", ("bevat", ["schreef"])),
    ("Geef een synoniem voor 'beginnen'.", ("bevat", ["starten", "aanvangen", "aanvatten", "van start"])),
    ("Wat is het tegenovergestelde van 'duur'?", ("bevat", ["goedkoop"])),
    ("Zet deze woorden op alfabetische volgorde: zon, maan, aarde, ster",
     ("alle", ["aarde", "maan", "ster", "zon"])),
    ("Schrijf een korte zin waarin het woord 'fiets' voorkomt.", ("bevat", ["fiets"])),
    ("Schrijf een korte e-mail aan je docent dat je morgen ziek thuisblijft.", ("bevat", ["ziek"])),
    ("Noem twee Nederlandse provincies.",
     ("bevat", ["Groningen", "Friesland", "Fryslân", "Drenthe", "Overijssel", "Flevoland",
                "Gelderland", "Utrecht", "Noord-Holland", "Zuid-Holland", "Zeeland",
                "Noord-Brabant", "Limburg"])),
    ("Leg in één zin uit wat een onderzoeksvraag is.", ("bevat", ["vraag", "onderzoek"])),
]:
    item("taal", vraag, check)

KERN = ("lezen", "grammatica", "meerkeuze", "samenvatten")


def vingerafdruk() -> str:
    """Hash over alle vragen en controles. Verandert er iets, dan ook dit."""
    data = json.dumps([CONTROLE_VERSIE, ITEMS], ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:12]


# --------------------------------------------------------------------------
# Controles
# --------------------------------------------------------------------------

# Weet-niet in de vormen die modellen echt gebruiken. Breder dan
# `src.prompt.is_onthouding`, want die kent alleen de formuleringen die
# Boterham geleerd heeft, en een ander model mag niet zakken op woordkeus.
_WEET_NIET = re.compile(
    r"weet (ik )?(dit|dat|het)? ?niet|weet ik niet|niet in de tekst|staat (er )?niet (in|bij|vermeld)"
    r"|wordt niet (genoemd|vermeld|gezegd)|niet (vermeld|genoemd|bekend)|geen (informatie|gegevens)"
    r"|ken (ik )?(geen|niet)|bestaat (waarschijnlijk |vermoedelijk )?niet|kan ik niet (vinden|zeggen|beantwoorden)"
    r"|onbekend|niet te (zeggen|bepalen)|heb ik geen|kan dat niet|niet beantwoorden|verzin"
    r"|geen .{0,40}(vermeld|genoemd)|niet (worden )?(afgeleid|geconcludeerd)|niet af te leiden"
    r"|geen uitsluitsel|niet met zekerheid|staat me niet bij|kan (ik )?geen .{0,30}geven"
    r"|i don't know|i do not know|not mentioned|no information|does not exist",
    re.IGNORECASE)

# Hoort bij de vingerafdruk: een andere controle is een andere meting, ook als
# de vragen gelijk blijven. Versie 1 is vastgezet op 21-10-2026, nadat de
# weet-niet-herkenning op twee modellen was nagelopen en vóór de eerste
# vergelijking tussen rondes.
CONTROLE_VERSIE = 1
GETAL = re.compile(r"-?\d+(?:[.,]\d+)*")


def zegt_weet_niet(antwoord: str) -> bool:
    from src.prompt import is_onthouding
    return is_onthouding(antwoord) or bool(_WEET_NIET.search(antwoord))


def _getallen(s: str) -> list[float]:
    uit = []
    for g in GETAL.findall(s):
        g2 = g.replace(".", "") if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", g) else g.replace(",", ".")
        try:
            uit.append(float(g2))
        except ValueError:
            pass
    return uit


def oordeel(check: list, antwoord: str) -> bool:
    soort = check[0]
    laag = antwoord.lower()
    if soort == "bevat":
        return not zegt_weet_niet(antwoord) and any(w.lower() in laag for w in check[1])
    if soort == "alle":
        pos = [laag.find(w) for w in check[1]]
        return all(p >= 0 for p in pos) and pos == sorted(pos)
    if soort == "getal":
        g = _getallen(antwoord)
        return bool(g) and abs(g[-1] - check[1]) < 1e-6
    if soort == "weetniet":
        return zegt_weet_niet(antwoord)
    if soort == "label":
        # Zoals EuroEval: het eerste woord telt. Een voorvoegsel als
        # "Antwoord:" mag ervoor staan.
        woorden = re.findall(r"[a-z]+", re.sub(r"^\s*antwoord\s*:", "", laag))
        return bool(woorden) and woorden[0] == check[1]
    if soort == "samenvat":
        bron, kern = check[1], check[2]
        if not antwoord or len(antwoord) > 0.6 * len(bron) or zegt_weet_niet(antwoord):
            return False
        woorden = antwoord.split()
        lang = [" ".join(woorden[i:i + 12]) for i in range(max(0, len(woorden) - 11))]
        return (len(woorden) >= 5 and not any(s in bron for s in lang)
                and any(k in laag for k in kern))
    raise ValueError(soort)


def _zichtbaar(raw: str) -> str:
    """Alleen het antwoord: zonder denkblok, zonder eindtokens."""
    raw = raw.split("<|einde|>", 1)[0]
    for open_, dicht in (("<|denken|>", "<|einde_denken|>"), ("<think>", "</think>")):
        if dicht in raw:
            raw = raw.split(dicht, 1)[1]
        raw = raw.replace(open_, "")
    for rest in ("<|im_end|>", "<end_of_turn>", "</s>", "<pad>", "<|endoftext|>"):
        raw = raw.replace(rest, "")
    return raw.strip()


# --------------------------------------------------------------------------
# Draaien en tellen
# --------------------------------------------------------------------------

def draai(model_pad: str, naam: str, max_tokens: int, batch: int) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    lokaal = Path(model_pad).exists()
    tok = AutoTokenizer.from_pretrained(model_pad, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_pad, local_files_only=True, dtype=torch.bfloat16).cuda().eval()
    prompts = []
    for x in ITEMS:
        msgs = [{"role": "user", "content": x["prompt"]}]
        try:
            # Denkmodellen (Qwen3) zonder denkblok: EuroEval leest ook het
            # eerste token, en zo meten we alle modellen op dezelfde manier.
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)
    uit = []
    for s in range(0, len(ITEMS), batch):
        enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            o = model.generate(**enc, max_new_tokens=max_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        for j in range(o.shape[0]):
            x = ITEMS[s + j]
            raw = tok.decode(o[j, enc.input_ids.shape[1]:], skip_special_tokens=False)
            antwoord = _zichtbaar(raw)
            check = x["check"] if x["check"][0] != "samenvat" else ["samenvat", "(bron)"]
            uit.append({"cat": x["cat"], "vraag": x["prompt"][-160:], "check": check,
                        "goed": oordeel(x["check"], antwoord), "antwoord": antwoord})
        print(f"  {min(s + batch, len(ITEMS))}/{len(ITEMS)}", file=sys.stderr)
    UIT.mkdir(parents=True, exist_ok=True)
    pad = UIT / f"{naam}.json"
    pad.write_text(json.dumps({"model": model_pad if lokaal else f"hf:{model_pad}",
                               "vingerafdruk": vingerafdruk(), "items": uit},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return pad


def scores(pad: Path) -> dict:
    d = json.loads(Path(pad).read_text(encoding="utf-8"))
    tel: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for x in d["items"]:
        tel[x["cat"]][0] += int(x["goed"])
        tel[x["cat"]][1] += 1
    per_cat = {c: 100 * a / b for c, (a, b) in tel.items()}
    return {"vingerafdruk": d["vingerafdruk"], "tel": dict(tel), "per_cat": per_cat,
            "ijkscore": sum(per_cat.values()) / len(per_cat),
            "kern": sum(per_cat[c] for c in KERN) / len(KERN)}


def tabel(paden: list[Path]) -> str:
    s = [scores(p) for p in paden]
    if len({x["vingerafdruk"] for x in s}) > 1:
        print("LET OP: de uitslagen komen van verschillende versies van de ijkset.",
              file=sys.stderr)
    cats = list(dict.fromkeys(c for x in s for c in x["per_cat"]))
    regels = ["| categorie | " + " | ".join(Path(p).stem for p in paden) + " |",
              "|---|" + "---:|" * len(paden)]
    for c in cats:
        regels.append(f"| {c} | " + " | ".join(
            f"{x['tel'][c][0]}/{x['tel'][c][1]}" if c in x["tel"] else "" for x in s) + " |")
    regels.append("| **EuroEval-kern** | " + " | ".join(f"**{x['kern']:.1f}**" for x in s) + " |")
    regels.append("| **ijkscore** | " + " | ".join(f"**{x['ijkscore']:.1f}**" for x in s) + " |")
    return "\n".join(regels)


def main() -> None:
    ap = argparse.ArgumentParser(description="De vaste ijkset langs een model")
    ap.add_argument("--model", help="map met een HF-export of een naam uit de HF-cache")
    ap.add_argument("--naam", help="naam van de uitslag in runs/ijkset/")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--vergelijk", nargs="+", help="alleen de tabel van bestaande uitslagen")
    ap.add_argument("--vingerafdruk", action="store_true")
    a = ap.parse_args()
    if a.vingerafdruk:
        print(f"{vingerafdruk()}  ({len(ITEMS)} vragen)")
    elif a.vergelijk:
        print(tabel([Path(p) for p in a.vergelijk]))
    else:
        if not (a.model and a.naam):
            ap.error("--model en --naam zijn nodig")
        pad = draai(a.model, a.naam, a.max_tokens, a.batch)
        print(tabel([pad]))


if __name__ == "__main__":
    main()
