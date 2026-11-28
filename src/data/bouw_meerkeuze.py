"""Meerkeuzevragen.

Waarom dit een gat was
----------------------
MMLU-nl is een meerkeuzetaak. EuroEval geeft het model een vraag met vier
antwoordopties en scoort op de logprob van de losse letters a, b, c en d. Alles
wat wij tot vandaag hadden was open: extractieve antwoorden, samenvattingen,
sommen met een getal als uitkomst. Het model had het woord "Antwoordopties" nog
nooit gezien.

Het formaat is niet geraden maar afgelezen uit de echte testset in
`data/state/euroeval-cache`, die we voor de decontaminatie al hadden opgehaald:

    Alle eiwitten absorberen elektromagnetische straling van golflengte rond de
    190 nm, wat overeenkomt met een π → π* excitatie in het eiwitmolecuul. In
    welke regio van het spectrum bevindt deze golflengte zich?
    Antwoordopties:
    a. X-stralen
    b. Ultraviolet
    c. Zichtbaar
    d. Infrarood

label: b

En de instructie eromheen komt uit
`euroeval/prompt_templates/multiple_choice.py`:
"Beantwoord de bovenstaande vraag met a, b, c of d, en niets anders."

Waar de vragen vandaan komen
----------------------------
Vijf generatoren, allemaal met een antwoord dat uit een bron komt en niet uit
een model:

  betekenis     "Wat betekent 'X'?" met de definitie uit Wiktionary
  uitdrukking   "Wat betekent 'X'?" bij een zegswijze, met haar betekenis
  synoniem      "Welk woord betekent ongeveer hetzelfde als 'X'?"
  woordsoort    "Welke woordsoort is 'X'?"
  som           een rekenopgave met vier uitkomsten

De afleiders zijn het echte werk
--------------------------------
Een meerkeuzevraag is zo goed als zijn foute antwoorden. Drie regels, en ze
worden alle drie afgedwongen in plaats van gehoopt:

  1. Een afleider komt van een ánder lemma, nooit van hetzelfde.
  2. Een afleider lijkt qua lengte op het juiste antwoord, want anders is de
     langste optie altijd goed en leert het model tellen in plaats van lezen.
  3. Een afleider mag niet te veel op het juiste antwoord lijken, want dan is de
     vraag niet eenduidig. Gemeten met woordoverlap, niet op gevoel.

En de letter van het juiste antwoord wordt geteld en gerapporteerd. Als "b"
vaker goed is dan de rest, dan leert het model "b" en niet Nederlands.
"""

from __future__ import annotations

import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, read_jsonl, write_jsonl  # noqa: E402
from src.prompt import EINDE, dialoog  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
UIT_DIR = ROOT / "data" / "instructie"
WOORDENBOEK = CORPUS_DIR / "wiktionary.jsonl.gz"

LETTERS = "abcde"

# De instructie die EuroEval zelf gebruikt staat vooraan, want daar wordt op
# gemeten. De rest is variatie, zodat het model de taak leert en niet de zin.
#
# De opsomming en het woord "letter" staan hier niet vast maar worden ingevuld
# uit de opties die de vraag echt heeft. Ze stonden hier wel vast, en daardoor
# kreeg een kwart van de meerkeuzevoorbeelden een opdracht die niet klopte met
# de vraag eronder: "Beantwoord met a, b, c of d" boven een lijst die met
# 1. 2. 3. 4. genummerd is, of boven een vraag met twee of vijf opties. Een
# model dat leert dat de instructie er toch niet toe doet, negeert hem ook waar
# hij wel klopt.
VRAAGVORMEN = [
    "Vraag: {vraag}\n\nBeantwoord de bovenstaande vraag met {opsomming}, "
    "en niets anders.",
    "{vraag}\n\nGeef alleen {het_label} van het juiste antwoord.",
    "Beantwoord de meerkeuzevraag hieronder met {opsomming}.\n\n{vraag}",
    "Meerkeuzevraag:\n\n{vraag}\n\n{welk} {label} is juist?",
    "{vraag}\n\nAntwoord met een {label}, verder niets.",
    "Kies het juiste antwoord.\n\n{vraag}",
]

# Het woordgeslacht verschilt: "de letter" tegenover "het nummer", en dus ook
# "welke letter" tegenover "welk nummer". Een tabel in plaats van drie losse
# ifs, zodat er geen zin overblijft die half omgezet is.
_LABELWOORD = {
    "letter": {"label": "letter", "het_label": "de letter", "welk": "Welke"},
    "cijfer": {"label": "nummer", "het_label": "het nummer", "welk": "Welk"},
}


def opsomming(aantal: int, stijl: str, aangehaald: bool = False) -> str:
    """"a, b, c of d" voor vier letters, "1 of 2" voor twee cijfers.

    `aangehaald` geeft "'a', 'b', 'c' of 'd'", de vorm die EuroEval in de
    MMLU-nl-prompt zet (`get_labels_str` in data_models.py). Die vorm kwam tot
    08-10 in de data niet voor.
    """
    merken = list((LETTERS if stijl == "letter" else CIJFERS)[:aantal])
    if aangehaald:
        merken = [f"'{m}'" for m in merken]
    return ", ".join(merken[:-1]) + " of " + merken[-1]

WOORDSOORTEN_POOL = [
    "zelfstandig naamwoord", "werkwoord", "bijvoeglijk naamwoord", "bijwoord",
    "voorzetsel", "voegwoord", "voornaamwoord", "telwoord", "tussenwerpsel",
    "lidwoord", "eigennaam",
]


# Hoeveel opties, en hoe ze genummerd staan. MMLU-nl gebruikt vier opties met
# letters, dus die vorm weegt het zwaarst; de rest staat erbij omdat een
# gebruiker net zo goed twee opties voorlegt of met cijfers nummert. Een model
# dat alleen "a b c d" kent moet bij "1. 2. 3." improviseren, en daar valt een
# klein model op om.
OPTIEVORMEN = [
    (4, "letter", 30), (4, "cijfer", 9), (4, "streep", 9),
    (3, "letter", 10), (3, "cijfer", 5), (3, "streep", 5),
    (2, "letter", 9), (2, "cijfer", 5), (2, "streep", 5),
    (5, "letter", 7), (5, "cijfer", 3), (5, "streep", 3),
]

CIJFERS = "12345"

# Een lijst met streepjes heeft geen label om naar te wijzen. Het antwoord is
# dan niet "b" maar de optie zelf, benoemd op de plek waar hij staat: "De
# tweede: ... is correct". Dat is hoe iemand het uitspreekt, en het dwingt het
# model om de optie ook echt te noemen in plaats van een letter te gokken.
RANGWOORDEN = ["eerste", "tweede", "derde", "vierde", "vijfde"]

STREEP_ANTWOORD = [
    "De {rang}: {optie} is correct.",
    "De {rang}: {optie}.",
    "Het juiste antwoord is de {rang}: {optie}.",
    "Dat is de {rang}: {optie}.",
    "De {rang} klopt: {optie}.",
]

STREEP_VRAAGVORMEN = [
    "{vraag}\n\nWelke van deze klopt?",
    "{vraag}\n\nWelke is de juiste?",
    "Kies uit de lijst hieronder.\n\n{vraag}",
    "{vraag}\n\nWelk antwoord is correct?",
    "Hieronder staan een paar mogelijkheden. Welke is goed?\n\n{vraag}",
]


def _label(i: int, stijl: str) -> str:
    if stijl == "letter":
        return f"{LETTERS[i]}."
    if stijl == "cijfer":
        return f"{CIJFERS[i]}."
    return "-"


def stel_samen(vraag: str, goed: str, afleiders: list[str],
               rng: random.Random, aantal: int | None = None,
               stijl: str | None = None) -> tuple[str, str, str, str, int] | None:
    """(vraagtekst met opties, het juiste label, de redenering, stijl, aantal).

    `aantal` komt mee terug omdat het kan afwijken van wat er gevraagd is: een
    lemma met te weinig bruikbare afleiders valt terug op minder opties. De
    opdracht die de aanroeper eromheen zet moet het echte aantal noemen en niet
    het gevraagde.
    """
    if aantal is None or stijl is None:
        vormen = [(n, st) for n, st, _ in OPTIEVORMEN]
        gewicht = [g for _, _, g in OPTIEVORMEN]
        aantal, stijl = rng.choices(vormen, gewicht)[0]

    # Liever drie opties dan geen voorbeeld: een lemma met maar twee bruikbare
    # afleiders levert zo nog een vraag op in plaats van te worden weggegooid.
    # Let op dat deze terugval jarenlang de vijfoptievorm heeft verborgen: de
    # leveranciers gaven er drie, hier werd stilzwijgend teruggevallen op vier,
    # en niemand zag dat vorm vijf nooit voorkwam. Zie _bruikbare_afleiders.
    uniek = []
    for kandidaat in [goed] + list(afleiders):
        if kandidaat.strip().lower() not in {u.strip().lower() for u in uniek}:
            uniek.append(kandidaat)
    aantal = min(aantal, len(uniek))
    if aantal < 2:
        return None
    opties = uniek[:aantal]
    if goed not in opties:
        opties[-1] = goed
    rng.shuffle(opties)
    plek = opties.index(goed)
    label = (LETTERS[plek] if stijl == "letter" else CIJFERS[plek])
    kop = "Antwoordopties:" if stijl != "streep" else "Mogelijkheden:"
    regels = [vraag, kop]
    for i, optie in enumerate(opties):
        regels.append(f"{_label(i, stijl)} {optie}")

    if stijl == "streep":
        # Geen label om naar te wijzen, dus het antwoord noemt de optie zelf.
        rang = RANGWOORDEN[plek]
        antwoord = rng.choice(STREEP_ANTWOORD).format(
            rang=rang, optie=goed.rstrip("."))
        denken = (f"Ik loop de mogelijkheden langs. {goed.rstrip('.')} is de "
                  f"juiste, en die staat op de {rang} plaats.")
        return "\n".join(regels), antwoord, denken, stijl, aantal
    return "\n".join(regels), label, _denken(goed, label, aantal, rng), stijl, aantal


# Een vraag met twee of drie deelvragen in één beurt. Dat is hoe iemand het
# echt vraagt ("wie is X, wanneer leefde hij, en waar kwam hij vandaan?") en
# het is de vorm waarin een model het makkelijkst één deelvraag laat vallen.
# Beide varianten staan erin: met letters ervoor en zonder.
_MEERDELIG_KOP = [
    "Beantwoord beide vragen.", "Beantwoord alle vragen hieronder.",
    "Ik heb een paar vragen.", "Twee dingen wil ik weten.",
    "Kun je deze vragen beantwoorden?", "Graag antwoord op het volgende.",
]


def meerdelig(items: list[tuple[str, str]], rng: random.Random,
              met_letters: bool | None = None) -> tuple[str, str] | None:
    """(prompt met deelvragen, antwoord met de deelantwoorden)."""
    if not 2 <= len(items) <= 3:
        return None
    met_letters = rng.random() < 0.5 if met_letters is None else met_letters
    kop = rng.choice(_MEERDELIG_KOP)
    vragen, antwoorden = [], []
    for i, (vraag, antwoord) in enumerate(items):
        merk = f"{LETTERS[i]}. " if met_letters else ""
        vragen.append(f"{merk}{vraag}")
        antwoorden.append(f"{merk}{antwoord}")
    scheider = "\n" if met_letters else " "
    return f"{kop}\n\n{scheider.join(vragen)}", "\n".join(antwoorden)


# De redenering bij een meerkeuzevraag. MMLU-nl scoort op de logprob van de
# losse letter en zegt in de instructie "a, b, c of d, en niets anders", dus de
# redenering kán niet in het antwoord staan. Zonder denktokens leert het model
# dan een letter te kiezen zonder eerst na te gaan wát die letter is, en dat is
# precies gokken.
#
# Er wordt bewust niet uitgelegd waarom de andere drie fout zijn. Dat weten we
# niet: de afleiders komen van andere lemma's en zijn alleen op vorm gekozen.
# Een verzonnen weerlegging zou het model leren om weerleggingen te verzinnen.
#
# "Van de vier opties" stond hier en is eruit: die vorm kwam ook boven vragen
# met twee, drie of vijf opties te staan, en dan telt het denkblok iets op wat
# er niet is. Het aantal wordt nu ingevuld.
_TELWOORD = {2: "twee", 3: "drie", 4: "vier", 5: "vijf"}

_DENK_MEERKEUZE = [
    "Ik zoek welke optie het juiste antwoord geeft. Dat is {letter}: {goed}.",
    "Van de {telwoord} opties past er een: {letter}, {goed}.",
    "Even de opties langs. {goed} klopt, en dat is {letter}.",
    "Het antwoord dat hier hoort is {goed}. Dat staat bij {letter}.",
    "Ik loop de antwoorden na. {letter} ({goed}) is de juiste.",
]


def _denken(goed: str, letter: str, aantal: int, rng: random.Random) -> str:
    return rng.choice(_DENK_MEERKEUZE).format(
        letter=letter, goed=goed.rstrip("."),
        telwoord=_TELWOORD.get(aantal, str(aantal)))


# Ja/nee en juist/onjuist zijn meerkeuzevragen met twee vaste opties, maar de
# gebruiker schrijft ze zonder optielijst. Zonder deze vorm kent het model
# alleen "antwoord met a of b" en niet "juist of onjuist".
# Ja/nee en juist/onjuist zijn meerkeuzevragen met twee vaste opties, maar de
# gebruiker schrijft ze zonder optielijst. Zonder deze vorm kent het model
# alleen "antwoord met a of b" en niet "juist of onjuist".
#
# Ze worden gemaakt uit dezelfde bron als de meerkeuzevragen: het goede
# antwoord geeft een ja-voorbeeld en een afleider een nee-voorbeeld. Daarmee is
# de helft ja en de helft nee zonder dat we iets hoeven te verzinnen, en klopt
# elk label per constructie.
JANEE_VORMEN = [
    ("Vraag: {vraag}\nIs '{optie}' het juiste antwoord? Antwoord met ja of nee.",
     "Ja.", "Nee."),
    ("{vraag}\n\nIs het antwoord '{optie}'? Ja of nee.", "Ja.", "Nee."),
    ("Juist of onjuist: op de vraag \"{vraag}\" is het antwoord '{optie}'.",
     "Juist.", "Onjuist."),
    ("Klopt dit? {vraag} Antwoord: '{optie}'. Zeg juist of onjuist.",
     "Juist.", "Onjuist."),
    ("Waar of niet waar? Op '{vraag}' luidt het antwoord '{optie}'.",
     "Waar.", "Niet waar."),
    ("{vraag}\n\nIemand zegt: '{optie}'. Heeft die persoon gelijk? Ja of nee.",
     "Ja.", "Nee."),
]

_DENK_JANEE_JA = [
    "Ik ga na of dit klopt. {optie} is inderdaad het juiste antwoord.",
    "Even controleren. Dat is het goede antwoord.",
    "Ik vergelijk het met wat ik weet: {optie} klopt.",
]

_DENK_JANEE_NEE = [
    "Ik ga na of dit klopt. Dat is het niet; het juiste antwoord is {goed}.",
    "Even controleren. {optie} past hier niet, het moet {goed} zijn.",
    "Dit klopt niet. Het antwoord dat hier hoort is {goed}.",
]


def janee_item(vraag: str, goed: str, optie: str, klopt: bool,
               rng: random.Random) -> tuple[str, str, str]:
    """(prompt, antwoord, redenering) voor een ja/nee- of juist/onjuist-vraag."""
    sjabloon, ja, nee = rng.choice(JANEE_VORMEN)
    prompt = sjabloon.format(vraag=vraag.rstrip("\n"), optie=optie.rstrip("."))
    if klopt:
        denken = rng.choice(_DENK_JANEE_JA).format(optie=optie.rstrip("."))
        return prompt, ja, denken
    denken = rng.choice(_DENK_JANEE_NEE).format(
        optie=optie.rstrip("."), goed=goed.rstrip("."))
    # Het oordeel vooraan, en bij "nee" daarna wat er wél klopt. Dat stond tot
    # 08-10 alleen in het denkblok, dat er nu uit is (zie de aanroep).
    return prompt, f"{nee} Het juiste antwoord is {goed.rstrip('.')}.", denken


def _woorden(s: str) -> set[str]:
    return set(re.findall(r"[a-zà-ÿ]{4,}", s.lower()))


# Wiktionary zet bij een zegswijze soms geen betekenis maar een verwijzing naar
# de bron waar hij vandaan komt: "Stoett-2433" is het nummer van het lemma in
# Stoetts spreekwoordenboek. Als antwoordoptie is dat geen betekenis maar een
# nummer, en als het gouden antwoord is het onbeantwoordbaar. Gemeten
# 06-09-2026: 122 van de 3.509 uitdrukkingsvragen hadden er een tussen de
# opties staan.
_BRONVERWIJZING = re.compile(
    r"^(?:[A-Z][A-Za-z]{1,14}[-\s]?\d{2,5}|[A-Z]{2,6}(?:[-\s]?\d+)?|"
    r"\[\d+\]|blz\.?\s*\d+|p\.\s*\d+|zie\s)", re.UNICODE)

_NIET_ALFANUM = re.compile(r"[^0-9a-zà-ÿ]+")


def _kaal(woord: str) -> str:
    """Het woord zonder hoofdletters, streepjes en spaties.

    Zo zijn 'Honds' en 'honds', en 'hiv-patiënt' en 'hivpatiënt', hetzelfde
    woord. Zie waar dit gebruikt wordt voor waarom dat nodig is.
    """
    return _NIET_ALFANUM.sub("", woord.casefold())


SJABLOON_SKELET = 25


def _skelet(d: str) -> str:
    """De vorm van een definitie: getallen en citaten weg, eerste vier woorden."""
    return " ".join(re.sub(r'"[^"]*"|\d+', "#", d.lower()).split()[:4])


def _bruikbare_afleiders(goed: str, kandidaten: list[str], rng: random.Random,
                         n: int = 4, overlap_max: float = 0.4) -> list[str]:
    """Afleiders van vergelijkbare lengte die niet op het antwoord lijken.

    Vier en niet drie, en dat is geen smaakkwestie. `OPTIEVORMEN` geeft de
    vijfoptievorm 13% van het gewicht, maar met drie afleiders komt
    `stel_samen` nooit boven de vier opties uit en valt die vorm elke keer
    terug. Gemeten op 3.000 gegenereerde vragen: 461 met twee opties, 524 met
    drie, 1.582 met vier, **nul met vijf**. De vorm stond in de lijst, in de
    telling en in de eisen, en bestond niet.

    De kandidatenlijst is 80 tot 120 lemma's lang, dus die vierde afleider is
    er gewoon; hij werd alleen nooit gevraagd.
    """
    doel = len(goed)
    goed_w = _woorden(goed)
    gesorteerd = sorted(kandidaten, key=lambda k: abs(len(k) - doel))
    uit: list[str] = []
    for k in gesorteerd[:120]:
        if k.strip().lower() == goed.strip().lower():
            continue
        if any(k.strip().lower() == u.strip().lower() for u in uit):
            continue
        k_w = _woorden(k)
        if goed_w and k_w:
            overlap = len(goed_w & k_w) / len(goed_w | k_w)
            if overlap > overlap_max:
                continue
        uit.append(k)
        if len(uit) == n:
            break
    return uit


# --------------------------------------------------------------------------
# De generatoren
# --------------------------------------------------------------------------

def uit_woordenboek(rng: random.Random, doel: int, min_lengte: int = 15):
    """Betekenis-, uitdrukkings-, synoniem- en woordsoortvragen."""
    # Eerst alles verzamelen wat we nodig hebben, per woordsoort gescheiden,
    # zodat een afleider bij een werkwoord ook een werkwoord is.
    definities: dict[str, list[tuple[str, str]]] = {}
    uitdrukkingen: list[tuple[str, str]] = []
    synoniemen: list[tuple[str, list[str]]] = []
    woordsoort_van: list[tuple[str, str]] = []
    lemmas_per_soort: dict[str, list[str]] = {}
    soort_van_lemma: dict[str, set[str]] = {}

    for doc in read_jsonl(WOORDENBOEK):
        m = doc["meta"]
        lemma = m["lemma"]
        for bet in m.get("betekenissen") or []:
            d = (bet.get("definitie") or "").strip()
            ws = bet.get("woordsoort") or ""
            if len(d) >= min_lengte and len(d) <= 160 and ws:
                definities.setdefault(ws, []).append((lemma, d))
        for u in m.get("uitdrukkingen") or []:
            z, b = u.get("zegswijze", "").strip(), u.get("betekenis", "").strip()
            if len(z) > 8 and 10 <= len(b) <= 160 and not _BRONVERWIJZING.match(b):
                uitdrukkingen.append((z, b))
        syn = (m.get("relaties") or {}).get("Synoniemen") or []
        syn = [s for s in syn if s.isalpha() and len(s) > 2]
        if syn:
            synoniemen.append((lemma, syn))
        soorten = m.get("woordsoorten") or []
        if soorten:
            soort_van_lemma[lemma] = set(soorten)
        if len(soorten) == 1 and soorten[0] in WOORDSOORTEN_POOL:
            woordsoort_van.append((lemma, soorten[0]))
            lemmas_per_soort.setdefault(soorten[0], []).append(lemma)

    print(f"  woordenboek: {sum(len(v) for v in definities.values()):,} definities, "
          f"{len(uitdrukkingen):,} uitdrukkingen, {len(synoniemen):,} met synoniemen, "
          f"{len(woordsoort_van):,} met één woordsoort")

    # Een definitie die bij meer dan één lemma hoort maakt de vraag onbeantwoordbaar.
    # "Wat betekent 'Jeroen'?" met als juiste antwoord "jongensnaam" is niet fout,
    # maar het is ook geen vraag: elke andere jongensnaam had gekund, en als er
    # toevallig een tweede jongensnaam als afleider bij staat zijn er twee juiste
    # antwoorden. Gemeten op de eerste versie: 623 definities kwamen bij meer dan
    # één lemma voor, waarvan "jongensnaam" 687 keer, "om een hoeveelheid aan te
    # geven" 611 keer (alle telwoorden delen die), en "tweede
    # betekenisomschrijving" 274 keer, wat een niet-ingevuld sjabloon van
    # Wiktionary is.
    #
    # Dit is niet met een zwarte lijst op te lossen, want het gaat om de vraag of
    # de definitie het lemma áánwijst. Tellen doet dat wel: komt hij vaker dan
    # één keer voor, dan wijst hij niets aan.
    tellingen = Counter(d.strip().lower()
                        for lijst in definities.values() for _, d in lijst)
    niet_uniek = {d for d, n in tellingen.items() if n > 1}
    print(f"  {len(niet_uniek):,} definities horen bij meer dan één lemma en "
          f"gaan er als vraag uit")

    # Definities uit een sjabloon verraden zichzelf aan hun vorm. Gevonden bij de
    # keuring van 14-09-2026: "Wat betekent 'duizend'?" met als goed antwoord een
    # gewone omschrijving en als afleiders drie keer `"964", langere vorm van
    # negenhonderdvierenzestig, ...`. Het antwoord is dan aan de vorm te zien en
    # niet aan de betekenis. Gemeten op 207.752 definities: 186 skeletten komen
    # 25 keer of vaker voor en dekken samen 30.044 definities (14,5%), van
    # "(zangvogels) een zangvogel uit" (4.172) tot "#, langere vorm van" (942).
    # Die gaan er als vraag én als afleider uit.
    skeletten = Counter(_skelet(d) for lijst in definities.values() for _, d in lijst)
    for ws in list(definities):
        definities[ws] = [(l, d) for l, d in definities[ws]
                          if skeletten[_skelet(d)] < SJABLOON_SKELET]
    print(f"  {sum(1 for n in skeletten.values() if n >= SJABLOON_SKELET):,} "
          f"sjabloonvormen gaan eruit")

    uit = []
    # 1. betekenis
    for ws, lijst in definities.items():
        if len(lijst) < 50:
            continue
        rng.shuffle(lijst)
        andere = [d for _, d in lijst]
        for lemma, d in lijst[:doel // 3]:
            if d.strip().lower() in niet_uniek:
                continue
            afl = _bruikbare_afleiders(d, rng.sample(andere, min(80, len(andere))), rng)
            if len(afl) < 3:
                continue
            uit.append((f"Wat betekent het woord '{lemma}'?", d, afl, "betekenis"))

    # 2. uitdrukking
    rng.shuffle(uitdrukkingen)
    alle_bet = [b for _, b in uitdrukkingen]
    for z, b in uitdrukkingen:
        afl = _bruikbare_afleiders(b, rng.sample(alle_bet, min(80, len(alle_bet))), rng)
        if len(afl) < 3:
            continue
        uit.append((f"Wat betekent de uitdrukking '{z}'?", b, afl, "uitdrukking"))

    # 3. synoniem
    rng.shuffle(synoniemen)
    alle_lemmas = [l for l, _ in synoniemen]
    # Een synoniem moet dezelfde woordsoort hebben als het lemma. Wiktionary
    # zet er namelijk ook associaties in die dat niet zijn: bij "ijzersterk"
    # (bijvoeglijk naamwoord) staat "paard" in de synoniemenlijst, vermoedelijk
    # uit "zo sterk als een paard". "Welk woord betekent ongeveer hetzelfde als
    # 'ijzersterk'? c. paard" is dan een vraag met een fout antwoordsleutel, en
    # dat is erger dan een vraag die ontbreekt: het model leert iets dat niet
    # klopt en de score straft het pas veel later af.
    #
    # Gevonden 17-08-2026 bij het nalezen van een steekproef, niet door een
    # test. Kent Wiktionary de woordsoort van het synoniem niet, dan gaat het
    # paar er ook uit: onbekend is hier geen reden om het maar te proberen.
    # Het quotum wordt hier geteld en niet meer met een slice op `synoniemen`
    # genomen: door het woordsoortfilter valt nu een deel af, en met een slice
    # vooraf zou de set stilzwijgend kleiner worden in plaats van dieper in de
    # lijst te zoeken.
    weg_woordsoort = 0
    gemaakt_syn = 0
    for lemma, syn in synoniemen:
        if gemaakt_syn >= doel // 3:
            break
        soorten = soort_van_lemma.get(lemma)
        if not soorten:
            continue
        passend = [s for s in syn if soort_van_lemma.get(s, set()) & soorten
                   # Wiktionary noemt ook schrijfwijzen als synoniem: bij
                   # 'Honds' staat 'honds', bij 'seo' staat 'SEO' en bij
                   # 'hiv-patiënt' staat 'hivpatiënt'. "Welk woord betekent
                   # ongeveer hetzelfde als 'Honds'? b. honds" is geen vraag
                   # over betekenis maar over hoofdletters, en het antwoord
                   # staat letterlijk in de vraag. Vier van de 10.368 op
                   # 06-09-2026, en elk ervan is er een die het model leert dat
                   # overschrijven werkt.
                   and _kaal(s) != _kaal(lemma)]
        if not passend:
            weg_woordsoort += 1
            continue
        goed = rng.choice(passend)
        pool = [w for w in rng.sample(alle_lemmas, min(60, len(alle_lemmas)))
                if w not in syn and w != lemma]
        afl = _bruikbare_afleiders(goed, pool, rng, overlap_max=1.0)
        if len(afl) < 3:
            continue
        uit.append((f"Welk woord betekent ongeveer hetzelfde als '{lemma}'?",
                    goed, afl, "synoniem"))
        gemaakt_syn += 1
    print(f"    {weg_woordsoort:,} synoniemparen overgeslagen: geen synoniem met "
          f"dezelfde woordsoort als het lemma")

    # 4. woordsoort
    rng.shuffle(woordsoort_van)
    for lemma, ws in woordsoort_van[:doel // 4]:
        afl = [s for s in WOORDSOORTEN_POOL if s != ws]
        rng.shuffle(afl)
        # Vier afleiders, want de pool telt er elf en de vijfoptievorm heeft er
        # vier nodig. Zie de uitleg bij _bruikbare_afleiders.
        uit.append((f"Welke woordsoort is het woord '{lemma}'?", ws, afl[:4],
                    "woordsoort"))
    return uit


def uit_sommen(rng: random.Random, doel: int):
    """Rekenopgaven met vier uitkomsten.

    De afleiders zijn geen willekeurige getallen maar bijna-goede uitkomsten:
    één te veel, tien procent ernaast, of het teken omgedraaid. Een willekeurig
    getal is meteen herkenbaar als fout en leert het model niets.
    """
    pad = UIT_DIR / "sommen.jsonl.gz"
    if not pad.exists():
        print("  sommen.jsonl.gz ontbreekt, overgeslagen")
        return []

    getal = re.compile(r"-?\d+(?:[.,]\d+)?")
    uit = []
    for v in read_jsonl(pad):
        if len(uit) >= doel:
            break
        if v.get("soort") == "onvoldoende_gegevens":
            continue
        antwoord = v["antwoord"].replace("<|einde|>", "").strip()
        # Alleen de korte antwoorden: bij een uitgewerkte som staat de uitkomst
        # in een slotzin en die willen we hier niet uit elkaar peuteren.
        if "\n" in antwoord or len(antwoord) > 24:
            continue
        m = getal.fullmatch(antwoord.replace("€ ", "").replace("%", "").strip())
        if not m:
            continue
        try:
            waarde = float(m.group(0).replace(",", "."))
        except ValueError:
            continue
        if waarde == 0:
            continue

        # De opgave uit de prompt vissen. Filteren op trefwoorden werkte niet:
        # "Reken uit en geef alleen het antwoord" en de opgave zelf beginnen
        # allebei met woorden die in de opdrachtzinnen voorkomen, en dan hield
        # je de slotzin over in plaats van de som ("Neem de tijd en reken
        # zorgvuldig"). Een som bevat altijd een getal en is bijna altijd de
        # langste regel; dat is wél te onderscheiden.
        blok = v["prompt"].split("<|gebruiker|>")[1].split("<|boterham|>")[0]
        regels = [r.strip() for r in blok.strip().split("\n") if r.strip()]
        met_getal = [r for r in regels if re.search(r"\d", r)]
        if not met_getal:
            continue
        vraag = max(met_getal, key=len)
        for label in ("Opgave: ", "Som: ", "Vraag: ", "Oefening: ", "Opdracht: "):
            if vraag.startswith(label):
                vraag = vraag[len(label):]
        if len(vraag) < 15 or len(vraag) > 400:
            continue

        def opmaak(x: float) -> str:
            s = f"{x:.10f}".rstrip("0").rstrip(".")
            return s.replace(".", ",")

        kandidaten = {opmaak(waarde * 1.1), opmaak(waarde * 0.9),
                      opmaak(waarde + 1), opmaak(waarde - 1),
                      opmaak(-waarde), opmaak(waarde * 2)}
        kandidaten.discard(antwoord)
        afl = list(kandidaten)
        rng.shuffle(afl)
        if len(afl) < 3:
            continue
        # Tot vier, zodat ook hier de vijfoptievorm kan vallen. De verzameling
        # kandidaten telt er zes, dus dit gooit niets weg.
        uit.append((vraag, antwoord, afl[:4], "rekenen"))
    return uit


# --------------------------------------------------------------------------
# Bouwen
# --------------------------------------------------------------------------

def bouw(doel: int = 80_000, seed: int = 20260817,
         uit_pad: str | None = None, fractie_meerdelig: float = 0.0,
         fractie_janee: float = 0.15) -> Path:
    rng = random.Random(seed)
    if not WOORDENBOEK.exists():
        raise SystemExit(f"Geen woordenboek: {WOORDENBOEK}")

    print("Vragen verzamelen...")
    ruw = uit_woordenboek(rng, doel)
    ruw += uit_sommen(rng, doel // 5)
    rng.shuffle(ruw)
    print(f"  {len(ruw):,} kandidaatvragen")

    voorbeelden = []
    per_soort = Counter()
    per_letter = Counter()
    weg = Counter()
    gezien: set[str] = set()

    for vraag, goed, afleiders, soort in ruw:
        if len(voorbeelden) >= doel:
            break
        if vraag in gezien:
            weg["dubbele vraag"] += 1
            continue
        if rng.random() < fractie_janee and afleiders:
            # Twee voorbeelden uit één kandidaat: één met het goede antwoord
            # (ja) en één met een afleider (nee). Zo staat het label vast en is
            # de verdeling vanzelf de helft.
            klopt = rng.random() < 0.5
            optie = goed if klopt else rng.choice(afleiders)
            prompt, antwoord, denken = janee_item(vraag, goed, optie, klopt, rng)
            v = dialoog(prompt, antwoord, denken=None)
            v["taak"] = "meerkeuze"
            v["soort"] = "janee"
            v["bron"] = "gegenereerd"
            voorbeelden.append(v)
            per_soort["janee"] += 1
            gezien.add(vraag)
            continue

        samen = stel_samen(vraag, goed, afleiders, rng)
        if samen is None:
            weg["te weinig verschillende opties"] += 1
            continue
        gezien.add(vraag)
        tekst, letter, denken, stijl, aantal = samen

        vormen = STREEP_VRAAGVORMEN if stijl == "streep" else VRAAGVORMEN
        sjabloon = rng.choice(vormen)
        # De opdracht noemt de merktekens die er echt staan. Bij een lijst met
        # streepjes valt er niets in te vullen, want die vormen wijzen nergens
        # naar en vragen om de optie zelf.
        velden = {"vraag": tekst}
        if stijl != "streep":
            velden.update(_LABELWOORD[stijl],
                          opsomming=opsomming(aantal, stijl,
                                              aangehaald=rng.random() < 0.5))
        # Sinds 08-10 nooit meer een denkblok voor de letter. De regel "de
        # opdracht bepaalt of er gedacht mag worden" heeft boterham-0.5B niet
        # geleerd (proef van 07-10: bij grammatica begon het model op de
        # EuroEval-prompt met kans 0,99 aan `<|denken|>`), en MMLU-nl scoort op
        # de eerste tokens. Het label staat dus altijd vooraan.
        v = dialoog(sjabloon.format(**velden), letter, denken=None)
        v["taak"] = "meerkeuze"
        v["soort"] = soort
        v["juiste_letter"] = letter
        v["bron"] = "gegenereerd"
        voorbeelden.append(v)
        per_soort[soort] += 1
        per_letter[letter] += 1

    # Meerdelige vragen staan op 0, en dat is een meting en geen vergetelheid.
    # Twee meerkeuzevragen bundelen levert een beurt op waarin de subvraagletter
    # (a., b., c.) botst met de optieletter van elke deelvraag, en het antwoord
    # wordt dan "2 / a / c": drie labels uit drie verschillende nummeringen.
    # Onleesbaar voor een mens en onleerbaar voor een model.
    #
    # De vorm hoort er wel te komen, maar dan gebouwd uit korte open vragen
    # zonder eigen optielijst. `meerdelig()` blijft daarom staan; wat ontbreekt
    # is een bron van korte vraag-antwoordparen om hem mee te vullen.
    if fractie_meerdelig > 0 and len(voorbeelden) >= 6:
        n_bundels = int(len(voorbeelden) * fractie_meerdelig / 2.5)
        losse = [v for v in voorbeelden if "<|denken|>" in v["antwoord"]]
        for _ in range(n_bundels):
            groep = rng.sample(losse, rng.choice([2, 2, 3]))
            items = []
            for v in groep:
                vraag = v["prompt"].split("<|gebruiker|>\n", 1)[-1]
                vraag = vraag.split("\n<|boterham|>")[0].strip()
                antwoord = v["antwoord"].split("<|einde_denken|>")[-1]
                items.append((vraag, antwoord.replace(EINDE, "").strip()))
            samen = meerdelig(items, rng)
            if samen is None:
                continue
            prompt, antwoord = samen
            b = dialoog(prompt, antwoord)
            b["taak"] = "meerkeuze"
            b["soort"] = "meerdelig"
            b["bron"] = "gegenereerd"
            voorbeelden.append(b)
            per_soort["meerdelig"] += 1

    rng.shuffle(voorbeelden)
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    pad = Path(uit_pad) if uit_pad else UIT_DIR / "meerkeuze.jsonl.gz"
    write_jsonl(pad, voorbeelden)

    print(f"\n  {len(voorbeelden):,} meerkeuzevragen in {pad}")
    print("\n  per soort:")
    for soort, n in per_soort.most_common():
        print(f"    {soort:<16}{n:>8,}  ({100 * n / len(voorbeelden):4.1f}%)")
    print("\n  verdeling van het juiste antwoord over de letters:")
    for letter in LETTERS:
        n = per_letter[letter]
        print(f"    {letter}  {n:>8,}  ({100 * n / max(1, len(voorbeelden)):4.1f}%)")
    if weg:
        print(f"\n  weggegooid ({sum(weg.values()):,}):")
        for reden, n in weg.most_common():
            print(f"    {reden:<32}{n:>8,}")

    print("\n  voorbeeld per soort:")
    for soort in per_soort:
        v = next(x for x in voorbeelden if x["soort"] == soort)
        print(f"\n{v['prompt'].split('<|gebruiker|>')[1].split('<|boterham|>')[0].strip()}")
        print(f"    -> {v['antwoord']}")
    return pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Meerkeuzevragen in MMLU-nl-formaat")
    p.add_argument("--doel", type=int, default=80_000)
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--janee", type=float, default=0.15,
                   help="deel dat een ja/nee- of juist/onjuist-vraag wordt")
    p.add_argument("--meerdelig", type=float, default=0.0,
                   help="deel van de uitvoer dat twee of drie deelvragen bundelt")
    p.add_argument("--uit", default=None)
    a = p.parse_args()
    bouw(doel=a.doel, seed=a.seed, uit_pad=a.uit,
         fractie_meerdelig=a.meerdelig, fractie_janee=a.janee)
