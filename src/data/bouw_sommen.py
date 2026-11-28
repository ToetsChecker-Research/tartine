"""Genereert wiskundeopgaven met uitwerking, en controleert elk antwoord.

  1. De opgavetekst en de uitwerking worden gebouwd met gewoon Python-rekenwerk
     (`Fraction`, `math`).
  2. `controleer()` rekent hetzelfde na met sympy, vanuit dezelfde ruwe
     parameters maar via een andere weg. Bij vergelijkingen is de controle nog
     sterker: de gevonden oplossing wordt terug in de vergelijking gesubstitueerd,
     en dat is geen tweede berekening maar een bewijs.

Wat niet klopt gaat weg en wordt geteld. Een generator die stelselmatig zakt is
kapot, en dat hoor je te zien in plaats van te vertrouwen.

Wat dit wel en niet oplevert
----------------------------
Wel: onbeperkt volume, gratis, zonder enige licentievraag, en het is de enige
bron in dit project waar stap-voor-stap redeneren in het Nederlands in zit. Het
corpus is verder overheidsproza; daar staat nergens in hoe je van de ene regel
naar de volgende komt.

Niet: kennis. Een som over een fietser die 18 km/u rijdt leert het model niets
over fietsers. SQuAD-nl en WikiLingua-nl bewegen hier niet van, MMLU-nl
hooguit een beetje. Dat is geen reden om het niet te doen.

En een waarschuwing die bij de mix hoort: dit is sjabloontaal. Twintig procent
gegenereerde sommen in het pretraining-corpus is twintig procent Nederlands dat
uit dertig zinsvormen bestaat. Bedoeld als finetuning-data, en in de
pretraining-mix hooguit een paar procent.

Nederlandse notatie
-------------------
Komma als decimaalteken, want zo staat het in elk Nederlands schoolboek en zo
zal iemand het ook intypen. De tokenizer splitst cijfers los, dus "3,5" kost
drie tokens en dat is prima.
"""

from __future__ import annotations

import math
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import write_jsonl  # noqa: E402
from src.prompt import (AANTAL_SOM_VORMEN, EINDE,  # noqa: E402
                        ONVOLDOENDE_VARIANTEN, SOM_CONTROLE_VARIANTEN,
                        SOM_VARIANTEN, dialoog, som_variant)

ROOT = Path(__file__).resolve().parents[2]
UIT_DIR = ROOT / "data" / "instructie"


# --------------------------------------------------------------------------
# Opmaak van getallen
# --------------------------------------------------------------------------

def getal(x, decimalen: int | None = None) -> str:
    """Een getal in Nederlandse notatie.

    Gehele getallen zonder komma, breuken als decimaal wanneer dat exact kan en
    anders als breuk. Nooit wetenschappelijke notatie: die komt in een
    schoolboek niet zo vaak voor en levert alleen maar rare tokens op.

    `decimalen` gold niet voor breuken, en dat was fout. De opgave "Bereken
    hoeveel procent de inleg is gegroeid. Rond af op 2 decimalen." kreeg als
    antwoord "48,0244284918%", want de tak voor Fraction sprong hier meteen uit
    de functie en keek nooit naar `decimalen`. Een opgave die om afronding
    vraagt en zelf niet afrondt leert het model die instructie te negeren, en
    dat gaat door naar élke latere instructie. Gevonden 17-08-2026 bij het
    nalopen van de denkstappen.

    Het controlepad van sympy is hierdoor niet geraakt: dat rekent met de
    exacte breuk en niet met deze tekst. Wat wel meebeweegt is de tolerantie,
    want het opgeschreven antwoord is nu afgerond en de controle vergelijkt met
    de exacte waarde.
    """
    if isinstance(x, Fraction):
        if decimalen is not None:
            return getal(float(x), decimalen)
        if x.denominator == 1:
            return str(x.numerator)
        # Een breuk is exact als decimaal te schrijven als de noemer alleen
        # tweeen en vijven bevat. Anders blijft hij een breuk staan.
        n = x.denominator
        for p in (2, 5):
            while n % p == 0:
                n //= p
        if n == 1:
            return getal(float(x))
        return f"{x.numerator}/{x.denominator}"

    if isinstance(x, int):
        return str(x)

    x = float(x)
    if decimalen is None:
        # Afronden op tien decimalen haalt de drijvendekommaruis weg
        # (0.30000000000000004) zonder echte precisie te verliezen.
        s = f"{round(x, 10):.10f}".rstrip("0").rstrip(".")
    else:
        s = f"{x:.{decimalen}f}"
    if s in ("", "-"):
        s = "0"
    return s.replace(".", ",")


def breuk(f: Fraction) -> str:
    """Een breuk altijd als breuk, ook als hij exact decimaal kan."""
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def haakjes(x) -> str:
    """Een getal met haakjes eromheen als het negatief is.

    Nodig zodra er een macht overheen gaat: "-9²" is min eenentachtig en
    "(-9)²" is eenentachtig. Dat verschil hoort niet aan de lezer overgelaten
    te worden, en al helemaal niet aan een model dat het uit deze data leert.
    """
    return f"({getal(x)})" if (isinstance(x, (int, float, Fraction)) and x < 0) else getal(x)


def euro(x) -> str:
    """Een bedrag met twee decimalen, zoals op een kassabon."""
    return "€ " + f"{float(x):.2f}".replace(".", ",")


def term(coef, variabele: str = "x", eerste: bool = False) -> str:
    """Een term in een uitdrukking, met het teken ervoor.

    `eerste=True` laat een plusteken weg, want "+ 3x - 2" leest niet.
    """
    teken = "-" if coef < 0 else ("" if eerste else "+")
    a = abs(coef)
    if a == 1 and variabele:
        kop = ""
    elif isinstance(a, Fraction) and a.denominator != 1 and variabele:
        # Zonder haakjes wordt 1/3 keer x^3 geschreven als "1/3x^3", en dat leest
        # als 1 gedeeld door 3x^3. Een sjabloon dat dubbelzinnige wiskunde
        # oplevert leert het model dubbelzinnige wiskunde.
        kop = f"({getal(a)})"
    else:
        kop = getal(a)
    body = f"{kop}{variabele}" if variabele else getal(a)
    if eerste:
        return f"{teken}{body}"
    return f" {teken} {body}"


def polynoom(coefs: list, variabele: str = "x") -> str:
    """Coefficienten van hoge naar lage graad naar een leesbare uitdrukking."""
    graad = len(coefs) - 1
    stukken = []
    for i, c in enumerate(coefs):
        if c == 0:
            continue
        macht = graad - i
        if macht == 0:
            v = ""
        elif macht == 1:
            v = variabele
        else:
            v = f"{variabele}^{macht}"
        stukken.append(term(c, v, eerste=not stukken))
    return "".join(stukken) if stukken else "0"


def sym_polynoom(coefs: list, variabele: str = "x") -> str:
    """Dezelfde coefficienten, maar dan zo dat sympy het kan lezen.

    Niet af te leiden uit `polynoom()` met een zoek-en-vervang: "3x^2" wordt
    "3x**2" en dat is geen geldige uitdrukking, want de vermenigvuldiging tussen
    3 en x staat er niet. Dat kostte de eerste versie honderd procent van de
    analyse-opgaven, en de controle heeft dat netjes gemeld.
    """
    graad = len(coefs) - 1
    delen = []
    for i, c in enumerate(coefs):
        if c == 0:
            continue
        macht = graad - i
        cs = (f"Rational({c.numerator},{c.denominator})"
              if isinstance(c, Fraction) else f"({c})")
        if macht == 0:
            delen.append(cs)
        elif macht == 1:
            delen.append(f"{cs}*{variabele}")
        else:
            delen.append(f"{cs}*{variabele}**{macht}")
    return " + ".join(delen) if delen else "0"


# --------------------------------------------------------------------------
# Een opgave
# --------------------------------------------------------------------------

@dataclass
class Opgave:
    """Een som, zijn uitwerking, en het materiaal om hem na te rekenen.

    `controle` is het tweede pad. Twee vormen:
      ("waarde", "<sympy-uitdrukking>")   moet gelijk zijn aan `waarde`
      ("subs", "<vergelijking=0>", "x")   `waarde` ingevuld moet 0 geven
    """
    vraag: str
    stappen: list[str]
    antwoord: str
    soort: str
    niveau: str
    controle: tuple
    waarde: object = None
    onoplosbaar: bool = False
    tolerantie: float = 1e-7
    meta: dict = field(default_factory=dict)
    # Vraagt de opgave om een bepaalde vorm van het antwoord ("afgerond op twee
    # decimalen", "in euro's"), dan staat die hier. De denkstap sluit er dan
    # mee af: uitrekenen en opschrijven zijn twee dingen, en het tweede is waar
    # een goed uitgerekende som alsnog fout gaat.
    vorm_eis: str = ""


# --------------------------------------------------------------------------
# 1. Rekenen met gehele getallen
# --------------------------------------------------------------------------

# De ordes van grootte waarin gerekend wordt, elk even vaak. Zonder deze lijst
# trekt een generator zijn getallen uit één band en leert het model alleen daar
# rekenen: de eerste versie hiervan gebruikte 1 tot 99 en zakte op "1.204.000 +
# 88". Nul en negatieve getallen staan er apart in, want die zijn geen kleine
# getallen maar eigen gevallen: 0 slikt een vermenigvuldiging op en een min
# vóór een min is de fout die iedereen maakt.
GROOTTES = [
    (-9_999, -1),
    (1, 100),
    (100, 1_000),
    (1_000, 10_000),
    (10_000, 100_000),
    (100_000, 1_000_000),
    (1_000_000, 10_000_000),
    (10_000_000, 100_000_000),
    (100_000_000, 1_000_000_000),
    (1_000_000_000, 10_000_000_000),
]


def _getal(rng: random.Random, schaal: int | None = None) -> int:
    """Een getal uit een van de ordes van grootte, uniform over de ordes.

    `schaal` vastzetten houdt de termen binnen één som vergelijkbaar. Een som
    van "3.000.000.000 + 7" is geen rekenwerk maar overschrijven; twee getallen
    van dezelfde orde dwingen echt optellen af.
    """
    # Nul is geen eigen orde van grootte maar een term die overal tussen kan
    # staan. Als eigen band leverde hij sommen op van twintig nullen achter
    # elkaar ("0 + 0 = 0", negentien keer), en dat leert niets.
    if rng.random() < 0.04:
        return 0
    if schaal is None:
        schaal = rng.randrange(len(GROOTTES))
    laag, hoog = GROOTTES[schaal]
    return rng.randint(laag, hoog)


def _duizendtallen(n: int) -> list[int]:
    """196793145 wordt [196000000, 793000, 145].

    Groepjes van drie cijfers en niet per cijfer, want dat is hoe je het
    hardop doet en hoe de scheidingstekens al staan. Per cijfer zou een som
    van negen cijfers negen stappen krijgen, en dan is de uitwerking langer
    dan de som leerzaam is.
    """
    delen, macht = [], 1
    while n:
        n, rest = divmod(n, 1000)
        if rest:
            delen.append(rest * macht)
        macht *= 1000
    return list(reversed(delen))


def _stappen_optellen(a: int, teken: str, b: int) -> list[str]:
    """Stap voor stap optellen of aftrekken, per groep van drie cijfers.

    "502128938 - 196793145 = 305335793" stond als één stap in de uitwerking,
    en dat is geen uitwerking maar het antwoord met een isgelijkteken ervoor.
    Een model dat daarop traint leert dat een som van negen cijfers in één keer
    uit de mouw komt, en dat kan het niet: het gokt dan de middelste cijfers.
    Hier wordt de tweede term opgeknipt zodat elke stap op zichzelf klein is.
    """
    uit = a + b if teken == "+" else a - b
    delen = _duizendtallen(b)
    if b < 1000 or len(delen) < 2:
        return [f"{a} {teken} {b} = {uit}"]
    stappen = [f"Splits {b} in {' + '.join(str(d) for d in delen)}."]
    tussen = a
    for d in delen:
        nieuw = tussen + d if teken == "+" else tussen - d
        stappen.append(f"{tussen} {teken} {d} = {nieuw}")
        tussen = nieuw
    return stappen


def _stappen_delen(deeltal: int, deler: int) -> tuple[list[str], int, int]:
    """Staartdeling in happen: (stappen, quotient, rest).

    De uitwerking begon met "{deler} × {quotient} = ..." en dat is de deling
    achterstevoren: je kunt die vermenigvuldiging pas opschrijven als je het
    antwoord al weet. Het model zag dus nooit hóé je aan het quotient komt, en
    leerde een controle in plaats van een deling. Nu wordt er echt gedeeld:
    telkens de grootste hap van deler maal een macht van tien die er nog af
    kan, precies zoals het op papier gaat.
    """
    stappen: list[str] = []
    rest, quot, happen = deeltal, 0, []
    macht = 1
    while deler * macht * 10 <= rest:
        macht *= 10
    while macht >= 1:
        n = rest // (deler * macht)
        if n:
            hap, stuk = deler * n * macht, n * macht
            stappen.append(f"{deler} × {stuk} = {hap}, en dat past nog in {rest}.")
            stappen.append(f"{rest} - {hap} = {rest - hap}")
            rest -= hap
            quot += stuk
            happen.append(stuk)
        macht //= 10
    if rest:
        stappen.append(f"Er blijft {rest} over, en {rest} is kleiner dan "
                       f"{deler}, dus verder delen kan niet.")
    if len(happen) > 1:
        stappen.append(f"De happen bij elkaar: "
                       f"{' + '.join(str(h) for h in happen)} = {quot}")
    # Een controle die echt iets controleert: de deling terugvermenigvuldigen
    # moet het deeltal opleveren. Dit is de enige plek waar een controlestap
    # gratis is, want beide getallen staan er al. Elders staat er bewust geen
    # "dat klopt", want daar zou het een bewering zijn zonder rekenwerk erbij.
    terug = f"{deler} × {quot}" + (f" + {rest}" if rest else "")
    stappen.append(f"Controle: {terug} = {deeltal}, dus dat klopt.")
    return stappen, quot, rest


def som_elementair(rng: random.Random) -> Opgave:
    """Kleine getallen, en meer dan twee termen.

    Toegevoegd 18-08-2026 na een pijnlijke proef: `sft-v2-alles` antwoordde op
    "2+2" met 3 en op "34+9-2" met "34/26". Dat is geen rekenzwakte maar een
    gat in de data. `som_optellen` trekt zijn getallen uit 120 tot 9.800 en
    `som_volgorde` gebruikt haakjes en machten, dus een som met getallen onder
    de honderd of met drie losse termen kwam in 150.000 voorbeelden niet voor.
    Een gebruiker die een model uitprobeert typt precies zo'n som.

    Ook de schrijfwijze varieert hier: "2+2" zonder spaties komt evengoed voor
    als "2 + 2", want zo typt iemand het.
    """
    # Twee tot twintig termen, met het zwaartepunt bij de korte. Dan geeft dit
    # gemiddeld ongeveer vier stappen en soms negentien, en dat is de spreiding
    # die we willen: het model moet een lange keten volhouden zonder
    # dat de korte sommen ondersneeuwen.
    lengtes = list(range(2, 21))
    gewicht = [max(1, 40 - 2 * n) for n in lengtes]
    n = rng.choices(lengtes, gewicht)[0]
    schaal = rng.randrange(len(GROOTTES))      # één schaal per som
    getallen = [_getal(rng, schaal) for _ in range(n)]
    tekens = [rng.choice("+-") for _ in range(n - 1)]

    # Een negatieve term krijgt haakjes: "3 + (-5)" en niet "3 + -5". Dat
    # laatste schrijft niemand op, en het is precies de plek waar een lezer én
    # een model de twee tekens door elkaar halen.
    def toon(g: int) -> str:
        return f"({g})" if g < 0 else str(g)

    uit = getallen[0]
    stukken = [toon(getallen[0])]
    for teken, g in zip(tekens, getallen[1:]):
        uit = uit + g if teken == "+" else uit - g
        stukken += [teken, toon(g)]

    spatie = " " if rng.random() < 0.6 else ""
    som = spatie.join(stukken) if spatie else "".join(stukken)
    vraag = rng.choice([
        f"Bereken {som}.", f"Hoeveel is {som}?", f"Wat is {som}?",
        f"Reken uit: {som}", f"{som} = ?", som,
    ])

    # Stap voor stap van links naar rechts, zoals je het uitspreekt. Is een
    # term zelf groot, dan wordt die stap nog een keer opgeknipt: een som van
    # twee getallen van negen cijfers is geen stap maar een opgave op zich.
    stappen = []
    tussen = getallen[0]
    for teken, g in zip(tekens, getallen[1:]):
        nieuw = tussen + g if teken == "+" else tussen - g
        if g >= 1000:
            stappen.extend(_stappen_optellen(tussen, teken, g))
        else:
            stappen.append(f"{tussen} {teken} {toon(g)} = {nieuw}")
        tussen = nieuw

    expressie = "".join(f"{t}({g})" for t, g in zip([""] + tekens, getallen))

    return Opgave(vraag, stappen, str(uit), "elementair", "onderbouw",
                  ("waarde", expressie), Fraction(uit))


def som_faculteit(rng: random.Random) -> Opgave:
    """n! uitrekenen, met de vermenigvuldiging stap voor stap.

    Toegevoegd omdat de vorm ontbrak. Staat los van `som_combinatoriek`, waar de
    faculteit wel in de formule zit maar nooit als vraag. Boven de tien wordt
    het getal onleesbaar lang en leert het alleen nog cijfers overschrijven.
    """
    n = rng.randint(3, 10)
    uit = 1
    stappen = []
    for k in range(2, n + 1):
        vorig = uit
        uit *= k
        stappen.append(f"{vorig} × {k} = {uit}")
    vraag = rng.choice([
        f"Bereken {n}!", f"Hoeveel is {n} faculteit?", f"Wat is {n}!?",
        f"Reken uit: {n}!", f"Wat is de faculteit van {n}?",
    ])
    stappen.insert(0, f"{n}! betekent {' × '.join(str(k) for k in range(1, n + 1))}.")
    return Opgave(vraag, stappen, str(uit), "faculteit", "onderbouw",
                  ("waarde", f"factorial({n})"), Fraction(uit))


def som_geld(rng: random.Random) -> Opgave:
    """Een bedrag met korting, btw of een toeslag, in euro's of dollars.

    De dollars staan er bewust bij. Ze veranderen niets aan het
    rekenwerk en alles aan de vorm: "$ 24.50" schrijft anders dan "€ 24,50", en
    een model dat alleen de Nederlandse notatie kent struikelt over de andere.
    """
    munt = rng.choice(["€", "€", "$"])
    bedrag = Fraction(rng.randint(500, 25000), 100)
    perc = rng.choice([5, 9, 10, 12, 15, 20, 21, 25, 30, 40, 50])
    omhoog = rng.random() < 0.45

    factor = Fraction(100 + perc if omhoog else 100 - perc, 100)
    uit = bedrag * factor

    def toon(x: Fraction) -> str:
        # Dollars schrijven met een punt, euro's met een komma. Dat is het hele
        # verschil, en juist daarom moet het kloppen.
        s = f"{float(x):.2f}"
        return f"{munt} {s}" if munt == "$" else f"{munt} {s.replace('.', ',')}"

    woord = rng.choice(["btw", "toeslag", "opslag"]) if omhoog else \
        rng.choice(["korting", "afslag", "reductie"])
    vraag = rng.choice([
        f"Een artikel kost {toon(bedrag)}. Er komt {perc}% {woord} "
        f"{'bij' if omhoog else 'af'}. Wat is de nieuwe prijs?",
        f"Bereken {perc}% {woord} {'op' if omhoog else 'van'} {toon(bedrag)} "
        f"en geef het eindbedrag.",
        f"Van {toon(bedrag)} gaat {perc}% {woord} af. Hoeveel blijft er over?"
        if not omhoog else
        f"Bij {toon(bedrag)} komt {perc}% {woord}. Wat betaal je dan?",
    ])
    deel = bedrag * Fraction(perc, 100)

    def kaal(x: Fraction) -> str:
        # Zonder muntteken, maar mét het juiste scheidingsteken: een euro met
        # een punt erin ("9.40") staat nergens in Nederlandse tekst en is
        # precies het soort detail waarop een model de verkeerde vorm leert.
        s = f"{float(x):.2f}"
        return s if munt == "$" else s.replace(".", ",")

    stappen = [
        f"{perc}% van {toon(bedrag)} is {perc}/100 × {kaal(bedrag)} = {toon(deel)}.",
        f"{toon(bedrag)} {'+' if omhoog else '-'} {toon(deel)} = {toon(uit)}",
    ]
    return Opgave(vraag, stappen, toon(uit), "geldbedrag", "onderbouw",
                  ("waarde", f"Rational({bedrag.numerator},{bedrag.denominator})"
                             f"*Rational({factor.numerator},{factor.denominator})"),
                  uit, )


def som_tafel(rng: random.Random) -> Opgave:
    """De tafels van 1 tot en met 12, in beide richtingen.

    Zelfde reden als hierboven: `som_vermenigvuldigen` begint bij 12 × 11, dus
    "7 keer 8" stond nergens in de set.
    """
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    uit = a * b
    if rng.random() < 0.25:
        # Andersom: het antwoord staat er en een factor wordt gevraagd.
        vraag = rng.choice([f"{a} × ? = {uit}", f"Welk getal maal {a} is {uit}?"])
        return Opgave(vraag, [f"{uit} : {a} = {b}"], str(b), "tafel",
                      "onderbouw", ("waarde", f"{uit}/{a}"), Fraction(b))
    spatie = " " if rng.random() < 0.6 else ""
    vraag = rng.choice([
        f"Hoeveel is {a} keer {b}?", f"Bereken {a}{spatie}×{spatie}{b}.",
        f"Wat is {a} × {b}?", f"{a}{spatie}*{spatie}{b} = ?",
    ])
    return Opgave(vraag, [f"{a} × {b} = {uit}"], str(uit), "tafel", "onderbouw",
                  ("waarde", f"{a}*{b}"), Fraction(uit))


def som_optellen(rng: random.Random) -> Opgave:
    a, b = rng.randint(120, 9800), rng.randint(120, 9800)
    if rng.random() < 0.45:
        uitkomst = a - b
        teken, woord = "-", "min"
    else:
        uitkomst = a + b
        teken, woord = "+", "plus"
    vraag = rng.choice([
        f"Bereken {a} {teken} {b}.",
        f"Hoeveel is {a} {teken} {b}?",
        f"Wat is {a} {woord} {b}?",
        f"Reken uit: {a} {teken} {b}",
    ])
    return Opgave(
        vraag=vraag,
        stappen=_stappen_optellen(a, teken, b),
        antwoord=str(uitkomst),
        soort="optellen_aftrekken", niveau="onderbouw",
        controle=("waarde", f"{a} {teken} {b}"), waarde=Fraction(uitkomst))


def som_vermenigvuldigen(rng: random.Random) -> Opgave:
    a, b = rng.randint(12, 98), rng.randint(11, 49)
    uit = a * b
    vraag = rng.choice([
        f"Bereken {a} × {b}.",
        f"Hoeveel is {a} keer {b}?",
        f"Reken uit: {a} × {b}",
        f"Wat is het product van {a} en {b}?",
    ])
    # Splitsen over de tientallen, zoals het op het bord gaat.
    t, e = (b // 10) * 10, b % 10
    stappen = [f"Splits {b} in {t} en {e}.",
               f"{a} × {t} = {a * t}",
               f"{a} × {e} = {a * e}",
               f"{a * t} + {a * e} = {uit}"] if e else [f"{a} × {b} = {uit}"]
    return Opgave(vraag, stappen, str(uit), "vermenigvuldigen", "onderbouw",
                  ("waarde", f"{a}*{b}"), Fraction(uit))


def som_deling_rest(rng: random.Random) -> Opgave:
    deler = rng.randint(3, 19)
    quot = rng.randint(12, 240)
    rest = rng.randint(0, deler - 1)
    deeltal = deler * quot + rest
    stappen, gedeeld, over = _stappen_delen(deeltal, deler)
    assert (gedeeld, over) == (quot, rest)      # de deling en de opzet moeten het eens zijn
    if rest == 0:
        vraag = rng.choice([f"Bereken {deeltal} : {deler}.",
                            f"Hoeveel is {deeltal} gedeeld door {deler}?"])
        stappen.append(f"Dus {deeltal} : {deler} = {quot}.")
        antwoord = str(quot)
        controle = ("waarde", f"Rational({deeltal},{deler})")
        waarde = Fraction(quot)
        vorm_eis = ""
    else:
        vraag = (f"Deel {deeltal} door {deler}. Geef het antwoord als een geheel "
                 f"getal met de rest erbij.")
        stappen.append(f"Dus {deeltal} : {deler} = {quot} rest {rest}.")
        antwoord = f"{quot} rest {rest}"
        controle = ("waarde", f"({deeltal} - {rest})/{deler}")
        waarde = Fraction(quot)
        vorm_eis = "een geheel getal met de rest erbij"
    return Opgave(vraag, stappen, antwoord, "deling", "onderbouw", controle,
                  waarde, vorm_eis=vorm_eis)


def som_volgorde(rng: random.Random) -> Opgave:
    a, b, c, d = (rng.randint(2, 12), rng.randint(2, 12),
                  rng.randint(2, 15), rng.randint(2, 9))
    vorm = rng.randint(0, 2)
    if vorm == 0:
        expr, uit = f"{a} + {b} × {c}", a + b * c
        stappen = [f"Eerst vermenigvuldigen: {b} × {c} = {b * c}.",
                   f"Dan optellen: {a} + {b * c} = {uit}."]
        sym = f"{a} + {b}*{c}"
    elif vorm == 1:
        expr, uit = f"({a} + {b}) × {c}", (a + b) * c
        stappen = [f"Eerst de haakjes: {a} + {b} = {a + b}.",
                   f"Dan vermenigvuldigen: {a + b} × {c} = {uit}."]
        sym = f"({a} + {b})*{c}"
    else:
        expr, uit = f"{a} × {b} - {c} × {d}", a * b - c * d
        stappen = [f"Eerst beide vermenigvuldigingen: {a} × {b} = {a * b} en "
                   f"{c} × {d} = {c * d}.",
                   f"Dan aftrekken: {a * b} - {c * d} = {uit}."]
        sym = f"{a}*{b} - {c}*{d}"
    vraag = rng.choice([f"Bereken {expr}.", f"Reken uit: {expr}",
                        f"Wat is de uitkomst van {expr}?"])
    return Opgave(vraag, stappen, str(uit), "volgorde_bewerkingen", "onderbouw",
                  ("waarde", sym), Fraction(uit))


def som_ggd_kgv(rng: random.Random) -> Opgave:
    a, b = rng.randint(12, 180), rng.randint(12, 180)
    if rng.random() < 0.5:
        uit = math.gcd(a, b)
        vraag = rng.choice([f"Wat is de grootste gemene deler van {a} en {b}?",
                            f"Bepaal de ggd van {a} en {b}."])
        sym = f"gcd({a},{b})"
        soort = "ggd"
        stappen = [f"Delers van {a} en {b} vergelijken.",
                   f"De grootste die in beide zit is {uit}."]
    else:
        uit = a * b // math.gcd(a, b)
        vraag = rng.choice([f"Wat is het kleinste gemene veelvoud van {a} en {b}?",
                            f"Bepaal het kgv van {a} en {b}."])
        sym = f"lcm({a},{b})"
        soort = "kgv"
        stappen = [f"ggd({a}, {b}) = {math.gcd(a, b)}",
                   f"kgv = {a} × {b} : {math.gcd(a, b)} = {uit}"]
    return Opgave(vraag, stappen, str(uit), soort, "onderbouw",
                  ("waarde", sym), Fraction(uit))


# --------------------------------------------------------------------------
# 2. Breuken, procenten, verhoudingen
# --------------------------------------------------------------------------

def som_breuken(rng: random.Random) -> Opgave:
    a = Fraction(rng.randint(1, 9), rng.randint(2, 12))
    b = Fraction(rng.randint(1, 9), rng.randint(2, 12))
    op = rng.choice(["+", "-", "×", ":"])
    if op == "+":
        uit, sym = a + b, f"Rational({a.numerator},{a.denominator}) + Rational({b.numerator},{b.denominator})"
        n = math.lcm(a.denominator, b.denominator)
        stappen = [f"Gelijknamig maken op noemer {n}: "
                   f"{breuk(a)} = {a.numerator * (n // a.denominator)}/{n} en "
                   f"{breuk(b)} = {b.numerator * (n // b.denominator)}/{n}.",
                   f"Tellers optellen: {a.numerator * (n // a.denominator)}/{n} + "
                   f"{b.numerator * (n // b.denominator)}/{n} = "
                   f"{a.numerator * (n // a.denominator) + b.numerator * (n // b.denominator)}/{n}.",
                   f"Vereenvoudigd: {breuk(uit)}"]
    elif op == "-":
        uit, sym = a - b, f"Rational({a.numerator},{a.denominator}) - Rational({b.numerator},{b.denominator})"
        n = math.lcm(a.denominator, b.denominator)
        stappen = [f"Gelijknamig maken op noemer {n}.",
                   f"{a.numerator * (n // a.denominator)}/{n} - "
                   f"{b.numerator * (n // b.denominator)}/{n} = "
                   f"{a.numerator * (n // a.denominator) - b.numerator * (n // b.denominator)}/{n}",
                   f"Vereenvoudigd: {breuk(uit)}"]
    elif op == "×":
        uit, sym = a * b, f"Rational({a.numerator},{a.denominator}) * Rational({b.numerator},{b.denominator})"
        stappen = [f"Teller keer teller en noemer keer noemer: "
                   f"{a.numerator} × {b.numerator} = {a.numerator * b.numerator} en "
                   f"{a.denominator} × {b.denominator} = {a.denominator * b.denominator}.",
                   f"{a.numerator * b.numerator}/{a.denominator * b.denominator} "
                   f"vereenvoudigd is {breuk(uit)}."]
    else:
        uit, sym = a / b, f"Rational({a.numerator},{a.denominator}) / Rational({b.numerator},{b.denominator})"
        stappen = [f"Delen door een breuk is vermenigvuldigen met het omgekeerde: "
                   f"{breuk(a)} × {b.denominator}/{b.numerator}.",
                   f"Dat is {breuk(uit)}."]
    vraag = rng.choice([
        f"Bereken {breuk(a)} {op} {breuk(b)}. Geef het antwoord als een vereenvoudigde breuk.",
        f"Reken uit: {breuk(a)} {op} {breuk(b)}. Vereenvoudig je antwoord.",
        f"Hoeveel is {breuk(a)} {op} {breuk(b)}? Schrijf het als breuk in eenvoudigste vorm.",
    ])
    return Opgave(vraag, stappen, breuk(uit), "breuken", "onderbouw",
                  ("waarde", sym), uit)


# Het derde veld is de lijst percentages die bij die context past. Btw in
# Nederland is 9% of 21% en niets anders; een som over 40% btw is een som over
# een land dat niet bestaat, en dat is precies het soort onwaarheid dat we in
# een leerboek niet zouden accepteren.
_PROCENT_CONTEXT = [
    ("Een jas kost", "en gaat {p}% in de uitverkoop", "Wat kost de jas nu?",
     [10, 15, 20, 25, 30, 40, 50]),
    ("Een fiets kost", "en wordt {p}% duurder", "Wat is de nieuwe prijs?",
     [3, 5, 8, 10, 12, 15, 20]),
    ("Een telefoon kost", "met {p}% korting", "Hoeveel betaal je?",
     [5, 10, 15, 20, 25, 30]),
    ("Een boek kost", "exclusief {p}% btw", "Wat is de prijs inclusief btw?",
     [9, 21]),
]


def som_procent(rng: random.Random) -> Opgave:
    vorm = rng.randint(0, 3)
    if vorm == 0:
        p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 45, 60, 75, 80])
        n = rng.randint(4, 90) * 10
        uit = Fraction(p * n, 100)
        vraag = rng.choice([f"Bereken {p}% van {n}.",
                            f"Hoeveel is {p}% van {n}?",
                            f"Wat is {p} procent van {n}?"])
        stappen = [f"{p}% van {n} is {p}/100 × {n}.",
                   f"{p} × {n} = {p * n}, en {p * n} : 100 = {getal(uit)}."]
        return Opgave(vraag, stappen, getal(uit), "procent_van", "onderbouw",
                      ("waarde", f"Rational({p},100)*{n}"), uit)

    if vorm == 1:
        kop, midden, staart, percentages = rng.choice(_PROCENT_CONTEXT)
        p = rng.choice(percentages)
        prijs = Fraction(rng.randint(200, 24000), 100)
        korting = "korting" in midden or "uitverkoop" in midden
        factor = Fraction(100 - p, 100) if korting else Fraction(100 + p, 100)
        uit = prijs * factor
        vraag = f"{kop} {euro(prijs)} {midden.format(p=p)}. {staart}"
        stappen = [f"De prijs wordt {'verlaagd' if korting else 'verhoogd'} met {p}%, "
                   f"dus je vermenigvuldigt met {getal(factor)}.",
                   f"{euro(prijs)} × {getal(factor)} = {euro(uit)}"]
        return Opgave(vraag, stappen, euro(uit), "procent_context", "onderbouw",
                      ("waarde", f"Rational({prijs.numerator},{prijs.denominator})*"
                                 f"Rational({factor.numerator},{factor.denominator})"),
                      uit, tolerantie=5e-3)

    if vorm == 2:
        # `oud * p // 100` deelde naar beneden af, en dan is de toename niet
        # meer precies p procent. Bij oud=665 en p=4 werd nieuw 691, en het
        # antwoord op "met hoeveel procent is het gestegen?" was daarmee
        # 520/133%. Dat is wiskundig juist en het is geen Nederlands: niemand
        # schrijft een percentage als een breuk, en een model dat hierop traint
        # doet het wel. Gemeten 06-09-2026: 434 van de 870 (49,9%).
        #
        # `oud` wordt nu getrokken als veelvoud van de stap die p nodig heeft,
        # zodat de toename exact uitkomt. De opgaven blijven even gevarieerd;
        # alleen de lelijke helft valt eraf.
        p = rng.choice([4, 5, 8, 10, 20, 25, 40, 50])
        stap = 100 // math.gcd(p, 100)
        oud = rng.randint(max(1, 100 // stap), 2000 // stap) * stap
        nieuw = oud + oud * p // 100
        uit = Fraction(100 * (nieuw - oud), oud)
        vraag = rng.choice([
            f"Een aantal gaat van {oud} naar {nieuw}. Met hoeveel procent is het gestegen?",
            f"Het aantal steeg van {oud} naar {nieuw}. Bereken de procentuele toename.",
        ])
        stappen = [f"De toename is {nieuw} - {oud} = {nieuw - oud}.",
                   f"Ten opzichte van {oud}: {nieuw - oud}/{oud} × 100% = {getal(uit)}%."]
        return Opgave(vraag, stappen, f"{getal(uit)}%", "procent_toename", "onderbouw",
                      ("waarde", f"100*Rational({nieuw - oud},{oud})"), uit)

    # Zelfde reden als hierboven: bij deel=34 en p=15 kwam er 680/3 uit als
    # "het hele bedrag", en dat is geen bedrag. 172 van de 693 (24,8%). `deel`
    # is nu een veelvoud van de stap die p nodig heeft, zodat het geheel een
    # heel getal is.
    p = rng.choice([10, 15, 20, 25, 40, 50, 60, 75])
    stap = p // math.gcd(p, 100)
    deel = rng.randint(max(1, 3 // stap), 90 // stap) * stap
    geheel = Fraction(deel * 100, p)
    vraag = rng.choice([
        f"{p}% van een getal is {deel}. Wat is dat getal?",
        f"Van een bedrag is {p}% gelijk aan {deel}. Hoe groot is het hele bedrag?",
    ])
    stappen = [f"1% is {deel} : {p} = {getal(Fraction(deel, p))}.",
               f"100% is {getal(Fraction(deel, p))} × 100 = {getal(geheel)}."]
    return Opgave(vraag, stappen, getal(geheel), "procent_geheel", "onderbouw",
                  ("waarde", f"Rational({deel}*100,{p})"), geheel)


def som_verhouding(rng: random.Random) -> Opgave:
    if rng.random() < 0.5:
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        totaal = (a + b) * rng.randint(3, 40)
        deel_a = Fraction(totaal * a, a + b)
        wat = rng.choice(["knikkers", "euro", "liter verf", "koekjes", "punten"])
        vraag = (f"{totaal} {wat} worden verdeeld in de verhouding {a} : {b}. "
                 f"Hoeveel krijgt de eerste?")
        stappen = [f"Samen zijn dat {a} + {b} = {a + b} delen.",
                   f"Eén deel is {totaal} : {a + b} = {getal(Fraction(totaal, a + b))}.",
                   f"De eerste krijgt {a} delen: {a} × {getal(Fraction(totaal, a + b))} "
                   f"= {getal(deel_a)}."]
        return Opgave(vraag, stappen, getal(deel_a), "verhouding", "onderbouw",
                      ("waarde", f"Rational({totaal}*{a},{a + b})"), deel_a)

    schaal = rng.choice([100, 200, 500, 1000, 25000, 50000])
    cm = rng.randint(2, 60)
    meter = Fraction(cm * schaal, 100)
    vraag = (f"Op een kaart met schaal 1 : {schaal} is een afstand {cm} cm. "
             f"Hoeveel meter is dat in werkelijkheid?")
    stappen = [f"In werkelijkheid is het {cm} × {schaal} = {cm * schaal} cm.",
               f"{cm * schaal} cm : 100 = {getal(meter)} m."]
    return Opgave(vraag, stappen, f"{getal(meter)} m", "schaal", "onderbouw",
                  ("waarde", f"Rational({cm}*{schaal},100)"), meter)


_EENHEDEN = [
    ("km", "m", 1000), ("m", "cm", 100), ("cm", "mm", 10), ("m", "mm", 1000),
    ("kg", "g", 1000), ("g", "mg", 1000), ("ton", "kg", 1000),
    ("L", "mL", 1000), ("m³", "L", 1000), ("uur", "minuten", 60),
    ("minuten", "seconden", 60), ("m²", "cm²", 10000), ("ha", "m²", 10000),
]


def som_eenheden(rng: random.Random) -> Opgave:
    groot, klein, f = rng.choice(_EENHEDEN)
    if rng.random() < 0.55:
        a = Fraction(rng.randint(1, 950), rng.choice([1, 1, 1, 2, 4, 10]))
        uit = a * f
        vraag = rng.choice([f"Hoeveel {klein} is {getal(a)} {groot}?",
                            f"Reken {getal(a)} {groot} om naar {klein}.",
                            f"Zet {getal(a)} {groot} om in {klein}."])
        stappen = [f"1 {groot} is {f} {klein}.",
                   f"{getal(a)} × {f} = {getal(uit)} {klein}"]
        sym = f"Rational({a.numerator},{a.denominator})*{f}"
    else:
        a = Fraction(rng.randint(1, 40) * f + rng.randint(0, f - 1))
        uit = Fraction(a, f)
        vraag = rng.choice([f"Hoeveel {groot} is {getal(a)} {klein}?",
                            f"Reken {getal(a)} {klein} om naar {groot}."])
        stappen = [f"1 {groot} is {f} {klein}, dus je deelt door {f}.",
                   f"{getal(a)} : {f} = {getal(uit)} {groot}"]
        sym = f"Rational({a.numerator},{a.denominator})/{f}"
    eenheid = klein if "naar " + klein in vraag or f"is {getal(a)} {groot}" in vraag else groot
    return Opgave(vraag, stappen, f"{getal(uit)} {eenheid}", "eenheden", "onderbouw",
                  ("waarde", sym), uit)


def som_machten(rng: random.Random) -> Opgave:
    vorm = rng.randint(0, 2)
    if vorm == 0:
        g, m = rng.randint(2, 12), rng.randint(2, 4)
        uit = g ** m
        vraag = rng.choice([f"Bereken {g}^{m}.", f"Wat is {g} tot de macht {m}?"])
        stappen = [" × ".join([str(g)] * m) + f" = {uit}"]
        return Opgave(vraag, stappen, str(uit), "machten", "onderbouw",
                      ("waarde", f"{g}**{m}"), Fraction(uit))
    if vorm == 1:
        w = rng.randint(2, 30)
        uit = w * w
        vraag = rng.choice([f"Bereken √{uit}.", f"Wat is de wortel van {uit}?"])
        stappen = [f"{w} × {w} = {uit}, dus √{uit} = {w}."]
        return Opgave(vraag, stappen, str(w), "wortels", "onderbouw",
                      ("waarde", f"sqrt({uit})"), Fraction(w))
    g = rng.randint(2, 7)
    a, b = rng.randint(2, 6), rng.randint(2, 6)
    uit = g ** (a + b)
    vraag = (f"Schrijf {g}^{a} × {g}^{b} als één macht van {g} en bereken de waarde.")
    stappen = [f"Bij vermenigvuldigen tel je de exponenten op: {a} + {b} = {a + b}.",
               f"Dus {g}^{a} × {g}^{b} = {g}^{a + b} = {uit}."]
    return Opgave(vraag, stappen, f"{g}^{a + b} = {uit}", "machtsregels", "onderbouw",
                  ("waarde", f"{g}**{a} * {g}**{b}"), Fraction(uit))


def som_afronden(rng: random.Random) -> Opgave:
    x = Fraction(rng.randint(10_000, 9_999_999), 1000)
    d = rng.choice([0, 1, 2])
    # Bankiersafronding vermijden: op school is 0,5 altijd naar boven.
    schaal = 10 ** d
    uit = Fraction(math.floor(x * schaal + Fraction(1, 2)), schaal)
    naam = {0: "op gehelen", 1: "op 1 decimaal", 2: "op 2 decimalen"}[d]
    vraag = rng.choice([f"Rond {getal(x)} af {naam}.",
                        f"Geef {getal(x)} afgerond {naam}."])
    stappen = [f"Kijk naar het cijfer achter de {d}e decimaal en rond af.",
               f"{getal(x)} wordt {getal(uit, d if d else None)}."]
    return Opgave(vraag, stappen, getal(uit, d if d else None), "afronden", "onderbouw",
                  ("waarde", f"floor(Rational({x.numerator},{x.denominator})*{schaal} + "
                             f"Rational(1,2))/{schaal}"), uit)


# --------------------------------------------------------------------------
# 3. Algebra
# --------------------------------------------------------------------------

def som_lineaire_vergelijking(rng: random.Random) -> Opgave:
    x = Fraction(rng.randint(-12, 20))
    a = rng.choice([n for n in range(-9, 10) if n not in (0,)])
    c = rng.choice([n for n in range(-6, 7) if n != a])
    b = rng.randint(-20, 20)
    d = a * x + b - c * x                       # zodat x de oplossing is
    links = f"{polynoom([a, b])}"
    rechts = f"{polynoom([c, d])}" if c else getal(d)
    vraag = rng.choice([
        f"Los op: {links} = {rechts}",
        f"Bereken x uit {links} = {rechts}.",
        f"Voor welke x geldt {links} = {rechts}?",
    ])
    stappen = [f"Haal de x-en naar links: {polynoom([a - c, b])} = {getal(d)}.",
               f"Haal het getal naar rechts: {getal(a - c)}x = {getal(d - b)}.",
               f"Deel door {getal(a - c)}: x = {breuk(Fraction(d - b, a - c))}."]
    if rng.random() < 0.35:
        # Terugsubstitueren is de goedkoopste denkstap die er is en de enige die
        # een fout kan vinden. Een model dat hem nooit heeft zien staan, doet
        # hem ook nooit.
        links_in = a * x + b
        stappen.append(f"Controle: vul x = {breuk(x)} in. Links wordt "
                       f"{getal(links_in)} en rechts ook, dus het klopt.")
    return Opgave(vraag, stappen, f"x = {breuk(x)}", "lineaire_vergelijking",
                  "onderbouw", ("subs", f"({a})*x + ({b}) - (({c})*x + ({d}))", "x"), x)


def som_herleiden(rng: random.Random) -> Opgave:
    a, b, c, d = (rng.randint(2, 9), rng.randint(-9, 9),
                  rng.randint(2, 9), rng.randint(-9, 9))
    # (a x + b)(c x + d)
    p, q, r = a * c, a * d + b * c, b * d
    vraag = rng.choice([
        f"Werk de haakjes weg en herleid: ({polynoom([a, b])})({polynoom([c, d])})",
        f"Schrijf ({polynoom([a, b])})({polynoom([c, d])}) zonder haakjes.",
    ])
    stappen = [f"Elk deel van de eerste haakjes keer elk deel van de tweede: "
               f"{a}x × {c}x = {p}x^2, {a}x × {getal(d)} = {getal(a * d)}x, "
               f"{getal(b)} × {c}x = {getal(b * c)}x en {getal(b)} × {getal(d)} = {getal(r)}.",
               f"De twee x-termen samen: {getal(a * d)}x + {getal(b * c)}x = {getal(q)}x.",
               f"Samen: {polynoom([p, q, r])}"]
    return Opgave(vraag, stappen, polynoom([p, q, r]), "herleiden", "onderbouw",
                  ("identiek", f"(({a})*x+({b}))*(({c})*x+({d}))",
                   f"({p})*x**2+({q})*x+({r})"), None)


def som_stelsel(rng: random.Random) -> Opgave:
    x, y = rng.randint(-8, 12), rng.randint(-8, 12)
    a, b = rng.randint(1, 6), rng.choice([n for n in range(-6, 7) if n])
    c, d = rng.randint(1, 6), rng.choice([n for n in range(-6, 7) if n])
    if a * d - b * c == 0:
        c += 1
        if a * d - b * c == 0:
            c += 1
    e, f = a * x + b * y, c * x + d * y
    v1 = f"{term(a, 'x', True)}{term(b, 'y')} = {e}"
    v2 = f"{term(c, 'x', True)}{term(d, 'y')} = {f}"
    vraag = rng.choice([
        f"Los het stelsel op:\n{v1}\n{v2}",
        f"Bepaal x en y uit:\n{v1}\n{v2}",
    ])
    stappen = [f"Vermenigvuldig de eerste met {c} en de tweede met {a}, zodat de "
               f"x-termen gelijk worden.",
               f"Trek de vergelijkingen van elkaar af; x valt weg en er blijft "
               f"{getal(c * b - a * d)}y = {getal(c * e - a * f)} over.",
               f"Dus y = {y}. Invullen in de eerste geeft x = {x}."]
    return Opgave(vraag, stappen, f"x = {x} en y = {y}", "stelsel", "bovenbouw",
                  ("stelsel", f"({a})*x+({b})*y-({e})", f"({c})*x+({d})*y-({f})",
                   x, y), None)


def som_kwadratisch(rng: random.Random) -> Opgave:
    # Nul erbuiten: dan zou de ontbinding "(x - 0)(x - 9)" worden, en zo schrijft
    # niemand dat op.
    keus = [n for n in range(-9, 10) if n != 0]
    p, q = rng.choice(keus), rng.choice(keus)
    if p == q:
        q = -q if q != -p else q + 1
    # (x - p)(x - q) = x^2 - (p+q)x + pq
    b, c = -(p + q), p * q
    vraag = rng.choice([
        f"Los op: {polynoom([1, b, c])} = 0",
        f"Bereken de oplossingen van {polynoom([1, b, c])} = 0.",
        f"Voor welke waarden van x geldt {polynoom([1, b, c])} = 0?",
    ])
    disc = b * b - 4 * c
    stappen = [f"Ontbinden in factoren: zoek twee getallen met som {getal(-b)} en "
               f"product {getal(c)}. Dat zijn {p} en {q}.",
               f"{polynoom([1, b, c])} = (x {'-' if p >= 0 else '+'} {abs(p)})"
               f"(x {'-' if q >= 0 else '+'} {abs(q)})",
               f"Een product is nul als een van de factoren nul is, "
               f"dus x = {p} of x = {q}.",
               f"Controle met de discriminant: D = {haakjes(b)}² - 4 × 1 × {getal(c)} "
               f"= {disc}."]
    lo, hi = sorted((p, q))
    return Opgave(vraag, stappen, f"x = {lo} of x = {hi}", "kwadratisch", "bovenbouw",
                  ("wortels", f"x**2+({b})*x+({c})", [lo, hi]), None)


def som_ongelijkheid(rng: random.Random) -> Opgave:
    a = rng.choice([n for n in range(-8, 9) if n != 0])
    b, c = rng.randint(-15, 15), rng.randint(-25, 25)
    grens = Fraction(c - b, a)
    teken = rng.choice(["<", ">"])
    gedraaid = {"<": ">", ">": "<"}[teken] if a < 0 else teken
    vraag = f"Los op: {polynoom([a, b])} {teken} {c}"
    stappen = [f"Haal {getal(b)} naar rechts: {getal(a)}x {teken} {getal(c - b)}.",
               (f"Deel door {getal(a)}. Dat is negatief, dus het teken draait om."
                if a < 0 else f"Deel door {getal(a)}."),
               f"x {gedraaid} {breuk(grens)}"]
    return Opgave(vraag, stappen, f"x {gedraaid} {breuk(grens)}", "ongelijkheid",
                  "bovenbouw", ("waarde", f"Rational({c - b},{a})"), grens)


# --------------------------------------------------------------------------
# 4. Meetkunde
# --------------------------------------------------------------------------

_PYTHAGORAS_TRIPELS = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25),
                       (20, 21, 29), (9, 40, 41), (12, 35, 37), (28, 45, 53)]


def som_pythagoras(rng: random.Random) -> Opgave:
    a, b, c = rng.choice(_PYTHAGORAS_TRIPELS)
    k = rng.choice([1, 1, 1, 2, 3, 5, 10])
    a, b, c = a * k, b * k, c * k
    eenheid = rng.choice(["cm", "m", "mm"])
    if rng.random() < 0.6:
        vraag = (f"Een rechthoekige driehoek heeft rechthoekszijden van {a} {eenheid} "
                 f"en {b} {eenheid}. Bereken de schuine zijde.")
        stappen = [f"Stelling van Pythagoras: a² + b² = c².",
                   f"{a}² + {b}² = {a * a} + {b * b} = {c * c}",
                   f"c = √{c * c} = {c} {eenheid}"]
        uit, sym = c, f"sqrt({a}**2 + {b}**2)"
    else:
        vraag = (f"In een rechthoekige driehoek is de schuine zijde {c} {eenheid} en "
                 f"één rechthoekszijde {a} {eenheid}. Bereken de andere rechthoekszijde.")
        stappen = [f"Pythagoras: a² + b² = c², dus b² = c² - a².",
                   f"b² = {c}² - {a}² = {c * c} - {a * a} = {b * b}",
                   f"b = √{b * b} = {b} {eenheid}"]
        uit, sym = b, f"sqrt({c}**2 - {a}**2)"
    return Opgave(vraag, stappen, f"{uit} {eenheid}", "pythagoras", "onderbouw",
                  ("waarde", sym), Fraction(uit))


def som_vlakke_figuur(rng: random.Random) -> Opgave:
    keuze = rng.choice(["rechthoek", "driehoek", "cirkel", "trapezium", "parallellogram"])
    e = rng.choice(["cm", "m"])
    if keuze == "rechthoek":
        l, b = rng.randint(3, 40), rng.randint(3, 40)
        if rng.random() < 0.5:
            uit, sym = Fraction(l * b), f"{l}*{b}"
            vraag = f"Een rechthoek is {l} {e} lang en {b} {e} breed. Bereken de oppervlakte."
            stappen = [f"Oppervlakte = lengte × breedte = {l} × {b} = {l * b} {e}²."]
            ant = f"{l * b} {e}²"
        else:
            uit, sym = Fraction(2 * (l + b)), f"2*({l}+{b})"
            vraag = f"Een rechthoek is {l} {e} bij {b} {e}. Bereken de omtrek."
            stappen = [f"Omtrek = 2 × (lengte + breedte) = 2 × ({l} + {b}) = {2 * (l + b)} {e}."]
            ant = f"{2 * (l + b)} {e}"
    elif keuze == "driehoek":
        bas, h = rng.randint(4, 40), rng.randint(2, 30) * 2
        uit, sym = Fraction(bas * h, 2), f"Rational({bas}*{h},2)"
        vraag = (f"Een driehoek heeft een basis van {bas} {e} en een hoogte van {h} {e}. "
                 f"Bereken de oppervlakte.")
        stappen = [f"Oppervlakte = ½ × basis × hoogte.",
                   f"½ × {bas} × {h} = {getal(uit)} {e}²"]
        ant = f"{getal(uit)} {e}²"
    elif keuze == "cirkel":
        r = rng.randint(2, 25)
        if rng.random() < 0.5:
            uit, sym = math.pi * r * r, f"pi*{r}**2"
            vraag = (f"Een cirkel heeft een straal van {r} {e}. Bereken de oppervlakte "
                     f"in 2 decimalen.")
            stappen = [f"Oppervlakte = π × r² = π × {r}² = π × {r * r}.",
                       f"Dat is {getal(uit, 2)} {e}²."]
            ant = f"{getal(uit, 2)} {e}²"
        else:
            uit, sym = 2 * math.pi * r, f"2*pi*{r}"
            vraag = (f"Bereken de omtrek van een cirkel met straal {r} {e}, "
                     f"afgerond op 2 decimalen.")
            stappen = [f"Omtrek = 2 × π × r = 2 × π × {r}.",
                       f"Dat is {getal(uit, 2)} {e}."]
            ant = f"{getal(uit, 2)} {e}"
    elif keuze == "trapezium":
        a, b, h = rng.randint(3, 20), rng.randint(21, 40), rng.randint(2, 15) * 2
        uit, sym = Fraction((a + b) * h, 2), f"Rational(({a}+{b})*{h},2)"
        vraag = (f"Een trapezium heeft evenwijdige zijden van {a} {e} en {b} {e} en een "
                 f"hoogte van {h} {e}. Bereken de oppervlakte.")
        stappen = [f"Oppervlakte = ½ × (a + b) × h.",
                   f"½ × ({a} + {b}) × {h} = {getal(uit)} {e}²"]
        ant = f"{getal(uit)} {e}²"
    else:
        bas, h = rng.randint(4, 35), rng.randint(3, 25)
        uit, sym = Fraction(bas * h), f"{bas}*{h}"
        vraag = (f"Een parallellogram heeft een basis van {bas} {e} en een hoogte van "
                 f"{h} {e}. Bereken de oppervlakte.")
        stappen = [f"Oppervlakte = basis × hoogte = {bas} × {h} = {bas * h} {e}²."]
        ant = f"{bas * h} {e}²"
    return Opgave(vraag, stappen, ant, f"vlak_{keuze}", "onderbouw",
                  ("waarde", sym), uit, tolerantie=5e-3)


def som_ruimtefiguur(rng: random.Random) -> Opgave:
    keuze = rng.choice(["balk", "cilinder", "kegel", "bol", "kubus"])
    e = "cm"
    if keuze == "balk":
        l, b, h = rng.randint(2, 20), rng.randint(2, 20), rng.randint(2, 20)
        uit, sym = Fraction(l * b * h), f"{l}*{b}*{h}"
        vraag = f"Bereken de inhoud van een balk van {l} bij {b} bij {h} {e}."
        stappen = [f"Inhoud = l × b × h = {l} × {b} × {h} = {l * b * h} {e}³."]
        ant = f"{l * b * h} {e}³"
    elif keuze == "kubus":
        z = rng.randint(2, 15)
        if rng.random() < 0.5:
            uit, sym, ant = Fraction(z ** 3), f"{z}**3", f"{z ** 3} {e}³"
            vraag = f"Een kubus heeft ribben van {z} {e}. Bereken de inhoud."
            stappen = [f"Inhoud = z³ = {z}³ = {z ** 3} {e}³."]
        else:
            uit, sym, ant = Fraction(6 * z * z), f"6*{z}**2", f"{6 * z * z} {e}²"
            vraag = f"Bereken de totale oppervlakte van een kubus met ribbe {z} {e}."
            stappen = [f"Een kubus heeft 6 vierkante vlakken van {z} × {z} = {z * z} {e}².",
                       f"6 × {z * z} = {6 * z * z} {e}²"]
    elif keuze == "cilinder":
        r, h = rng.randint(2, 15), rng.randint(3, 30)
        uit, sym = math.pi * r * r * h, f"pi*{r}**2*{h}"
        vraag = (f"Een cilinder heeft een straal van {r} {e} en een hoogte van {h} {e}. "
                 f"Bereken de inhoud in 2 decimalen.")
        stappen = [f"Inhoud = π × r² × h = π × {r}² × {h} = π × {r * r * h}.",
                   f"Dat is {getal(uit, 2)} {e}³."]
        ant = f"{getal(uit, 2)} {e}³"
    elif keuze == "kegel":
        r, h = rng.randint(2, 15), rng.randint(3, 30)
        uit, sym = math.pi * r * r * h / 3, f"pi*{r}**2*{h}/3"
        vraag = (f"Bereken de inhoud van een kegel met straal {r} {e} en hoogte {h} {e}, "
                 f"afgerond op 2 decimalen.")
        stappen = [f"Inhoud = ⅓ × π × r² × h.",
                   f"⅓ × π × {r}² × {h} = {getal(uit, 2)} {e}³"]
        ant = f"{getal(uit, 2)} {e}³"
    else:
        r = rng.randint(2, 15)
        uit, sym = 4 / 3 * math.pi * r ** 3, f"Rational(4,3)*pi*{r}**3"
        vraag = f"Bereken de inhoud van een bol met straal {r} {e} in 2 decimalen."
        stappen = [f"Inhoud = 4/3 × π × r³ = 4/3 × π × {r ** 3}.",
                   f"Dat is {getal(uit, 2)} {e}³."]
        ant = f"{getal(uit, 2)} {e}³"
    return Opgave(vraag, stappen, ant, f"ruimte_{keuze}", "onderbouw",
                  ("waarde", sym), uit, tolerantie=5e-3)


def som_goniometrie(rng: random.Random) -> Opgave:
    hoek = rng.choice([20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70])
    zijde = rng.randint(4, 40)
    keuze = rng.choice(["tan", "sin", "cos"])
    rad = math.radians(hoek)
    if keuze == "tan":
        uit = zijde * math.tan(rad)
        vraag = (f"In een rechthoekige driehoek is een hoek {hoek}° en de aanliggende "
                 f"rechthoekszijde {zijde} cm. Bereken de overstaande rechthoekszijde "
                 f"in 2 decimalen.")
        stappen = [f"tan({hoek}°) = overstaande / aanliggende.",
                   f"overstaande = {zijde} × tan({hoek}°) = {getal(uit, 2)} cm"]
        sym = f"{zijde}*tan(rad({hoek}))"
    elif keuze == "sin":
        uit = zijde * math.sin(rad)
        vraag = (f"In een rechthoekige driehoek is de schuine zijde {zijde} cm en een "
                 f"hoek {hoek}°. Bereken de overstaande rechthoekszijde in 2 decimalen.")
        stappen = [f"sin({hoek}°) = overstaande / schuine zijde.",
                   f"overstaande = {zijde} × sin({hoek}°) = {getal(uit, 2)} cm"]
        sym = f"{zijde}*sin(rad({hoek}))"
    else:
        uit = zijde * math.cos(rad)
        vraag = (f"De schuine zijde van een rechthoekige driehoek is {zijde} cm en een "
                 f"hoek is {hoek}°. Bereken de aanliggende rechthoekszijde in 2 decimalen.")
        stappen = [f"cos({hoek}°) = aanliggende / schuine zijde.",
                   f"aanliggende = {zijde} × cos({hoek}°) = {getal(uit, 2)} cm"]
        sym = f"{zijde}*cos(rad({hoek}))"
    return Opgave(vraag, stappen, f"{getal(uit, 2)} cm", f"gonio_{keuze}", "bovenbouw",
                  ("waarde", sym), uit, tolerantie=5e-3)


# --------------------------------------------------------------------------
# 5. Functies en analyse
# --------------------------------------------------------------------------

def som_lineaire_functie(rng: random.Random) -> Opgave:
    x1, x2 = rng.randint(-8, 3), rng.randint(4, 12)
    a = Fraction(rng.choice([n for n in range(-6, 7) if n]))
    b = Fraction(rng.randint(-12, 12))
    y1, y2 = a * x1 + b, a * x2 + b
    vraag = rng.choice([
        f"Een lijn gaat door de punten ({x1}, {getal(y1)}) en ({x2}, {getal(y2)}). "
        f"Stel de vergelijking van de lijn op.",
        f"Bepaal de formule van de rechte lijn door ({x1}, {getal(y1)}) en "
        f"({x2}, {getal(y2)}).",
    ])
    stappen = [f"Richtingscoëfficiënt: a = (y2 - y1) / (x2 - x1) = "
               f"({getal(y2)} - {getal(y1)}) / ({x2} - {x1}) = {breuk(a)}.",
               f"Invullen van ({x1}, {getal(y1)}): {getal(y1)} = {breuk(a)} × {x1} + b, "
               f"dus b = {breuk(b)}.",
               f"De vergelijking is y = {breuk(a)}x {'+' if b >= 0 else '-'} {breuk(abs(b))}."]
    ant = f"y = {breuk(a)}x {'+' if b >= 0 else '-'} {breuk(abs(b))}" if b else f"y = {breuk(a)}x"
    return Opgave(vraag, stappen, ant, "lineaire_functie", "bovenbouw",
                  ("lijn", x1, str(y1), x2, str(y2), str(a), str(b)), None)


def som_exponentieel(rng: random.Random) -> Opgave:
    begin = rng.choice([100, 250, 500, 1000, 1200, 2000, 5000])
    p = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 15, 20])
    n = rng.randint(2, 12)
    factor = Fraction(100 + p, 100)
    uit = begin * float(factor) ** n
    ding = rng.choice(["het aantal inwoners", "het spaarbedrag in euro",
                       "de populatie", "het aantal abonnees"])
    vraag = (f"In jaar 0 is {ding} {begin}. Elk jaar groeit het met {p}%. "
             f"Hoe groot is het na {n} jaar? Rond af op 2 decimalen.")
    stappen = [f"De groeifactor per jaar is 1 + {p}/100 = {getal(factor)}.",
               f"Na {n} jaar: {begin} × {getal(factor)}^{n}.",
               f"Dat is {getal(uit, 2)}."]
    return Opgave(vraag, stappen, getal(uit, 2), "exponentiele_groei", "bovenbouw",
                  ("waarde", f"{begin}*Rational({factor.numerator},{factor.denominator})**{n}"),
                  uit, tolerantie=5e-3)


def som_differentieren(rng: random.Random) -> Opgave:
    graad = rng.choice([2, 2, 3])
    coefs = [rng.choice([n for n in range(-8, 9) if n])] + \
            [rng.randint(-9, 9) for _ in range(graad)]
    afgeleide = [coefs[i] * (graad - i) for i in range(graad)]
    f = polynoom(coefs)
    fa = polynoom(afgeleide)
    sym_f = sym_polynoom(coefs)
    if rng.random() < 0.6:
        vraag = rng.choice([f"Gegeven f(x) = {f}. Bepaal f'(x).",
                            f"Differentieer f(x) = {f}."])
        stappen = [f"De afgeleide van a·x^n is a·n·x^(n-1).",
                   f"Term voor term geeft dat f'(x) = {fa}."]
        return Opgave(vraag, stappen, f"f'(x) = {fa}", "differentieren", "bovenbouw",
                      ("identiek", f"diff({sym_f}, x)", sym_polynoom(afgeleide)), None)
    p = rng.randint(-4, 4)
    helling = sum(c * p ** (graad - 1 - i) for i, c in enumerate(afgeleide))
    vraag = (f"Gegeven f(x) = {f}. Bereken de helling van de raaklijn in x = {p}.")
    stappen = [f"Eerst differentiëren: f'(x) = {fa}.",
               f"Invullen van x = {p}: f'({p}) = {helling}."]
    return Opgave(vraag, stappen, str(helling), "raaklijn_helling", "bovenbouw",
                  ("waarde", f"diff({sym_f}, x).subs(x, {p})"), Fraction(helling))


def som_integreren(rng: random.Random) -> Opgave:
    graad = rng.choice([1, 2])
    coefs = [rng.choice([n for n in range(-6, 7) if n])] + \
            [rng.randint(-8, 8) for _ in range(graad)]
    f = polynoom(coefs)
    a, b = rng.randint(-3, 1), rng.randint(2, 6)

    def prim(x):
        return sum(Fraction(c, graad - i + 1) * Fraction(x) ** (graad - i + 1)
                   for i, c in enumerate(coefs))

    uit = prim(b) - prim(a)
    prim_str = polynoom([Fraction(c, graad - i + 1) for i, c in enumerate(coefs)] + [0])
    vraag = (f"Bereken de integraal van f(x) = {f} van x = {a} tot x = {b}.")
    stappen = [f"Een primitieve is F(x) = {prim_str}.",
               f"F({b}) = {getal(prim(b))} en F({a}) = {getal(prim(a))}.",
               f"De integraal is F({b}) - F({a}) = {breuk(uit)}."]
    return Opgave(vraag, stappen, breuk(uit), "integreren", "bovenbouw",
                  ("waarde", f"integrate({sym_polynoom(coefs)}, (x, {a}, {b}))"), uit)


# --------------------------------------------------------------------------
# 6. Statistiek en kans
# --------------------------------------------------------------------------

def som_centrummaten(rng: random.Random) -> Opgave:
    n = rng.choice([5, 6, 7, 8, 9, 10])
    rij = sorted(rng.randint(1, 40) for _ in range(n))
    keuze = rng.choice(["gemiddelde", "mediaan", "modus", "spreidingsbreedte"])
    getallen = ", ".join(str(g) for g in rij)
    if keuze == "gemiddelde":
        uit = Fraction(sum(rij), n)
        vraag = f"Bereken het gemiddelde van deze getallen: {getallen}."
        stappen = [f"Som: {' + '.join(str(g) for g in rij)} = {sum(rij)}.",
                   f"Er zijn {n} getallen, dus {sum(rij)} : {n} = {getal(uit)}."]
        sym = f"Rational({sum(rij)},{n})"
        ant = getal(uit)
    elif keuze == "mediaan":
        if n % 2:
            uit = Fraction(rij[n // 2])
            stappen = [f"Op volgorde: {getallen}.",
                       f"Er zijn {n} getallen, dus de middelste is het "
                       f"{n // 2 + 1}e: {rij[n // 2]}."]
        else:
            uit = Fraction(rij[n // 2 - 1] + rij[n // 2], 2)
            stappen = [f"Op volgorde: {getallen}.",
                       f"Er zijn {n} getallen, dus het gemiddelde van de middelste "
                       f"twee: ({rij[n // 2 - 1]} + {rij[n // 2]}) : 2 = {getal(uit)}."]
        vraag = f"Wat is de mediaan van {getallen}?"
        sym = (f"Rational({rij[n // 2]},1)" if n % 2 else
               f"Rational({rij[n // 2 - 1]}+{rij[n // 2]},2)")
        ant = getal(uit)
    elif keuze == "modus":
        # Zorg dat er precies één modus is, anders is de vraag niet eenduidig.
        rij = sorted(rij + [rij[rng.randrange(n)]] * 2)
        tel = Counter(rij)
        (mod, aantal), (_, tweede) = (tel.most_common(2) + [(0, 0)])[:2]
        if aantal == tweede:
            return None
        getallen = ", ".join(str(g) for g in rij)
        uit = Fraction(mod)
        vraag = f"Wat is de modus van {getallen}?"
        stappen = [f"Tel hoe vaak elk getal voorkomt.",
                   f"{mod} komt {aantal} keer voor, vaker dan elk ander getal."]
        sym = f"{mod}"
        ant = str(mod)
    else:
        uit = Fraction(rij[-1] - rij[0])
        vraag = f"Bereken de spreidingsbreedte van {getallen}."
        stappen = [f"Het grootste getal is {rij[-1]}, het kleinste is {rij[0]}.",
                   f"{rij[-1]} - {rij[0]} = {rij[-1] - rij[0]}"]
        sym = f"{rij[-1]} - {rij[0]}"
        ant = str(rij[-1] - rij[0])
    return Opgave(vraag, stappen, ant, f"statistiek_{keuze}", "onderbouw",
                  ("waarde", sym), uit)


def som_kans(rng: random.Random) -> Opgave:
    vorm = rng.randint(0, 2)
    if vorm == 0:
        rood, blauw = rng.randint(2, 12), rng.randint(2, 12)
        uit = Fraction(rood, rood + blauw)
        vraag = (f"In een zak zitten {rood} rode en {blauw} blauwe knikkers. "
                 f"Je pakt er blind één. Hoe groot is de kans dat hij rood is? "
                 f"Geef het antwoord als breuk.")
        stappen = [f"Er zijn {rood} + {blauw} = {rood + blauw} knikkers in totaal.",
                   f"Daarvan zijn er {rood} rood, dus de kans is "
                   f"{rood}/{rood + blauw} = {breuk(uit)}."]
        sym = f"Rational({rood},{rood + blauw})"
    elif vorm == 1:
        rood, blauw = rng.randint(3, 10), rng.randint(3, 10)
        n = rood + blauw
        uit = Fraction(rood * (rood - 1), n * (n - 1))
        vraag = (f"In een vaas zitten {rood} rode en {blauw} witte ballen. Je pakt er "
                 f"twee zonder terugleggen. Bereken de kans dat beide rood zijn. "
                 f"Geef het antwoord als breuk.")
        stappen = [f"De eerste is rood met kans {rood}/{n}.",
                   f"Daarna zijn er nog {rood - 1} rode van de {n - 1}, "
                   f"dus kans {rood - 1}/{n - 1}.",
                   f"Samen: {rood}/{n} × {rood - 1}/{n - 1} = {breuk(uit)}."]
        sym = f"Rational({rood},{n})*Rational({rood - 1},{n - 1})"
    else:
        k = rng.randint(2, 4)
        uit = Fraction(1, 6 ** k)
        vraag = (f"Je gooit {k} keer met een gewone dobbelsteen. Hoe groot is de kans "
                 f"dat je {k} keer een zes gooit? Geef het antwoord als breuk.")
        stappen = [f"Elke worp geeft een zes met kans 1/6.",
                   f"De worpen zijn onafhankelijk, dus (1/6)^{k} = {breuk(uit)}."]
        sym = f"Rational(1,6)**{k}"
    return Opgave(vraag, stappen, breuk(uit), "kans", "bovenbouw",
                  ("waarde", sym), uit)


def som_combinatoriek(rng: random.Random) -> Opgave:
    n = rng.randint(5, 12)
    k = rng.randint(2, min(5, n - 1))
    if rng.random() < 0.5:
        uit = math.comb(n, k)
        vraag = (f"Uit een groep van {n} personen worden er {k} gekozen. De volgorde "
                 f"maakt niet uit. Op hoeveel manieren kan dat?")
        stappen = [f"Dit is een combinatie: C({n}, {k}) = {n}! / ({k}! × {n - k}!).",
                   f"Dat is {uit}."]
        sym = f"binomial({n},{k})"
    else:
        uit = math.perm(n, k)
        vraag = (f"Uit {n} deelnemers worden de eerste {k} plaatsen ingevuld. "
                 f"De volgorde telt mee. Hoeveel volgordes zijn er?")
        stappen = [f"Voor de eerste plaats {n} keuzes, daarna {n - 1}, enzovoort, "
                   f"{k} plaatsen lang.",
                   f"{' × '.join(str(n - i) for i in range(k))} = {uit}"]
        sym = "*".join(str(n - i) for i in range(k))
    return Opgave(vraag, stappen, str(uit), "combinatoriek", "bovenbouw",
                  ("waarde", sym), Fraction(uit))


# --------------------------------------------------------------------------
# 7. Ketens: meerdelige opgaven
# --------------------------------------------------------------------------
#
# Waarom deze er los in zitten en niet als variant van de rest: bij een
# eendelige som past de hele redenering in één sjabloon, en dan leert het model
# dat sjabloon. Hier is de uitkomst van deel 1 het gegeven van deel 2. Het
# model moet een tussenresultaat vasthouden en er daarna mee verder rekenen, en
# dát is wat "redeneren" praktisch betekent op dit niveau.
#
# Twee vormen, allebei uit dezelfde keten:
#   keten   één eindvraag, de uitwerking loopt door alle stappen heen
#   abc     de deelvragen staan er los onder, met een antwoord per deel
#
# De controle rekent élk deel apart na, niet alleen het eindantwoord. Een keten
# waarvan alleen het slot klopt is verdacht, want dan is er onderweg iets
# rechtgetrokken.

@dataclass
class Deel:
    vraag: str
    stappen: list[str]
    antwoord: str
    waarde: object
    sym: str


def _keten_vloer(rng: random.Random):
    l, b = rng.randint(3, 9), rng.randint(3, 9)
    prijs = Fraction(rng.randint(1200, 4800), 100)
    korting = rng.choice([10, 15, 20, 25, 30])
    opp = Fraction(l * b)
    kosten = opp * prijs
    eind = kosten * Fraction(100 - korting, 100)
    verhaal = (f"Een woonkamer is {l} meter lang en {b} meter breed. De vloer wordt "
               f"helemaal bedekt met laminaat. Het laminaat kost {euro(prijs)} per "
               f"vierkante meter. Bij de kassa krijgt de klant {korting}% korting op "
               f"het totaalbedrag.")
    return verhaal, [
        Deel("Bereken de oppervlakte van de vloer.",
             [f"Oppervlakte = lengte × breedte = {l} × {b} = {opp} m²."],
             f"{opp} m²", opp, f"{l}*{b}"),
        Deel("Bereken wat het laminaat kost zonder korting.",
             [f"{opp} m² × {euro(prijs)} per m² = {euro(kosten)}."],
             euro(kosten), kosten,
             f"{l}*{b}*Rational({prijs.numerator},{prijs.denominator})"),
        Deel("Bereken wat de klant uiteindelijk betaalt.",
             [f"Met {korting}% korting betaal je {100 - korting}% van het bedrag.",
              f"{euro(kosten)} × {getal(Fraction(100 - korting, 100))} = {euro(eind)}."],
             euro(eind), eind,
             f"{l}*{b}*Rational({prijs.numerator},{prijs.denominator})"
             f"*Rational({100 - korting},100)"),
    ]


def _keten_verf(rng: random.Random):
    h = rng.randint(2, 4)
    w = rng.randint(4, 12)
    dekking = rng.choice([8, 10, 12])
    blik = rng.choice([2, 5])
    prijs = Fraction(rng.randint(1500, 4500), 100)
    opp = Fraction(2 * h * w)
    liters = opp / dekking
    blikken = math.ceil(float(liters) / blik)
    kosten = Fraction(blikken) * prijs
    verhaal = (f"Twee muren van {h} meter hoog en {w} meter breed worden geverfd. "
               f"Eén liter verf dekt {dekking} vierkante meter. De verf wordt verkocht "
               f"in blikken van {blik} liter, voor {euro(prijs)} per blik.")
    return verhaal, [
        Deel("Bereken hoeveel vierkante meter er geverfd moet worden.",
             [f"Per muur {h} × {w} = {h * w} m², en er zijn twee muren.",
              f"2 × {h * w} = {opp} m²"],
             f"{opp} m²", opp, f"2*{h}*{w}"),
        Deel("Bereken hoeveel liter verf er nodig is.",
             [f"{opp} m² : {dekking} m² per liter = {getal(liters)} liter."],
             f"{getal(liters)} liter", liters, f"Rational(2*{h}*{w},{dekking})"),
        Deel("Bereken hoeveel de verf kost.",
             [f"{getal(liters)} liter : {blik} liter per blik = "
              f"{getal(float(liters) / blik, 2)}.",
              f"Je kunt geen deel van een blik kopen, dus er "
              f"{'is 1 blik' if blikken == 1 else f'zijn {blikken} blikken'} nodig.",
              f"{blikken} × {euro(prijs)} = {euro(kosten)}"],
             euro(kosten), kosten,
             f"ceiling(Rational(2*{h}*{w},{dekking}*{blik}))"
             f"*Rational({prijs.numerator},{prijs.denominator})"),
    ]


def _keten_autorit(rng: random.Random):
    v = rng.choice([60, 80, 90, 100, 120])
    uren = rng.choice([2, 3, 4, 5])
    afstand = v * uren
    verbruik = Fraction(rng.randint(45, 90), 10)     # liter per 100 km
    literprijs = Fraction(rng.randint(155, 225), 100)
    liters = Fraction(afstand) * verbruik / 100
    kosten = liters * literprijs
    verhaal = (f"Een auto rijdt {afstand} kilometer met een gemiddelde snelheid van "
               f"{v} kilometer per uur. De auto verbruikt {getal(verbruik)} liter "
               f"benzine per 100 kilometer. Benzine kost {euro(literprijs)} per liter.")
    return verhaal, [
        Deel("Bereken hoe lang de rit duurt.",
             [f"Tijd = afstand : snelheid = {afstand} : {v} = {uren} uur."],
             f"{uren} uur", Fraction(uren), f"Rational({afstand},{v})"),
        Deel("Bereken hoeveel benzine de auto verbruikt.",
             [f"Per 100 km {getal(verbruik)} liter, en de rit is {afstand} km.",
              f"{afstand} : 100 × {getal(verbruik)} = {getal(liters)} liter"],
             f"{getal(liters)} liter", liters,
             f"Rational({afstand},100)*Rational({verbruik.numerator},{verbruik.denominator})"),
        Deel("Bereken wat de benzine voor deze rit kost.",
             [f"{getal(liters)} liter × {euro(literprijs)} = {euro(kosten)}."],
             euro(kosten), kosten,
             f"Rational({afstand},100)*Rational({verbruik.numerator},{verbruik.denominator})"
             f"*Rational({literprijs.numerator},{literprijs.denominator})"),
    ]


def _keten_sparen(rng: random.Random):
    inleg = rng.choice([500, 1000, 1500, 2000, 2500, 5000])
    rente = rng.choice([2, 3, 4, 5])
    jaren = rng.randint(3, 12)
    factor = Fraction(100 + rente, 100)
    eind = Fraction(inleg) * factor ** jaren
    winst = eind - inleg
    percentage = winst / inleg * 100
    verhaal = (f"Iemand zet {euro(inleg)} op een spaarrekening. De rente is {rente}% "
               f"per jaar, en de rente blijft elk jaar op de rekening staan. Het geld "
               f"blijft {jaren} jaar staan.")
    return verhaal, [
        Deel("Bereken hoeveel er na afloop op de rekening staat. Rond af op 2 decimalen.",
             [f"De groeifactor per jaar is 1 + {rente}/100 = {getal(factor)}.",
              f"Na {jaren} jaar: {euro(inleg)} × {getal(factor)}^{jaren} = {euro(eind)}."],
             euro(eind), eind,
             f"{inleg}*Rational({factor.numerator},{factor.denominator})**{jaren}"),
        Deel("Bereken hoeveel rente er in totaal is bijgekomen.",
             [f"{euro(eind)} - {euro(inleg)} = {euro(winst)}."],
             euro(winst), winst,
             f"{inleg}*Rational({factor.numerator},{factor.denominator})**{jaren} - {inleg}"),
        Deel("Bereken hoeveel procent de inleg is gegroeid. Rond af op 2 decimalen.",
             [f"{euro(winst)} ten opzichte van {euro(inleg)}: "
              f"{getal(winst)} : {inleg} × 100% = {getal(percentage, 2)}%."],
             f"{getal(percentage, 2)}%", percentage,
             f"(Rational({factor.numerator},{factor.denominator})**{jaren} - 1)*100"),
    ]


def _keten_tuin(rng: random.Random):
    l, b = rng.randint(8, 20), rng.randint(6, 15)
    z = rng.randint(2, min(l, b) - 1)
    prijs = Fraction(rng.randint(300, 1200), 100)
    tuin = Fraction(l * b)
    vijver = Fraction(z * z)
    gras = tuin - vijver
    kosten = gras * prijs
    verhaal = (f"Een tuin is {l} meter lang en {b} meter breed. Er ligt een vierkante "
               f"vijver van {z} bij {z} meter in. De rest van de tuin wordt bedekt met "
               f"graszoden. Graszoden kosten {euro(prijs)} per vierkante meter.")
    return verhaal, [
        Deel("Bereken de oppervlakte van de hele tuin.",
             [f"{l} × {b} = {tuin} m²"], f"{tuin} m²", tuin, f"{l}*{b}"),
        Deel("Bereken hoeveel vierkante meter er met gras bedekt wordt.",
             [f"De vijver is {z} × {z} = {vijver} m².",
              f"{tuin} - {vijver} = {gras} m²"],
             f"{gras} m²", gras, f"{l}*{b} - {z}**2"),
        Deel("Bereken wat de graszoden kosten.",
             [f"{gras} m² × {euro(prijs)} = {euro(kosten)}."],
             euro(kosten), kosten,
             f"({l}*{b} - {z}**2)*Rational({prijs.numerator},{prijs.denominator})"),
    ]


def _keten_feest(rng: random.Random):
    gasten = rng.randint(12, 60)
    per_gast = rng.randint(2, 5)
    per_pak = rng.choice([6, 8, 10, 12])
    prijs = Fraction(rng.randint(150, 600), 100)
    totaal = gasten * per_gast
    pakken = math.ceil(totaal / per_pak)
    kosten = Fraction(pakken) * prijs
    wat = rng.choice(["broodjes", "flesjes drinken", "gebakjes", "koekjes"])
    verhaal = (f"Op een feest komen {gasten} gasten. Er wordt gerekend op {per_gast} "
               f"{wat} per gast. Ze worden verkocht in pakken van {per_pak} stuks, voor "
               f"{euro(prijs)} per pak.")
    return verhaal, [
        Deel(f"Bereken hoeveel {wat} er nodig zijn.",
             [f"{gasten} × {per_gast} = {totaal}"], str(totaal), Fraction(totaal),
             f"{gasten}*{per_gast}"),
        Deel("Bereken hoeveel pakken er gekocht moeten worden.",
             # Afgerond tonen: "176 : 12 = 44/3" is wiskundig juist en leest als
             # onzin in een verhaalsom.
             [f"{totaal} : {per_pak} = {getal(float(Fraction(totaal, per_pak)), 2)}.",
              f"Er kunnen geen halve pakken gekocht worden, dus het worden "
              f"{pakken} pakken."],
             str(pakken), Fraction(pakken),
             f"ceiling(Rational({totaal},{per_pak}))"),
        Deel("Bereken wat dat kost.",
             [f"{pakken} × {euro(prijs)} = {euro(kosten)}."],
             euro(kosten), kosten,
             f"ceiling(Rational({totaal},{per_pak}))"
             f"*Rational({prijs.numerator},{prijs.denominator})"),
    ]


KETENS = [_keten_vloer, _keten_verf, _keten_autorit, _keten_sparen,
          _keten_tuin, _keten_feest]

_LETTERS = "abcdefgh"


def som_keten(rng: random.Random) -> Opgave:
    verhaal, delen = rng.choice(KETENS)(rng)
    controle = ("keten", [(d.sym, d.waarde) for d in delen])

    if rng.random() < 0.5:
        # Losse deelvragen met een antwoord per deel.
        vraag = verhaal + "\n" + "\n".join(
            f"{_LETTERS[i]}. {d.vraag}" for i, d in enumerate(delen))
        stappen = []
        for i, d in enumerate(delen):
            stappen.append(f"{_LETTERS[i]}. " + " ".join(d.stappen))
        antwoord = "\n".join(f"{_LETTERS[i]}. {d.antwoord}"
                             for i, d in enumerate(delen))
        soort = "keten_abc"
    else:
        # Alleen de eindvraag; de tussenstappen moeten uit de redenering komen.
        vraag = f"{verhaal}\n{delen[-1].vraag}"
        stappen = [s for d in delen for s in d.stappen]
        antwoord = delen[-1].antwoord
        soort = "keten"

    return Opgave(vraag, stappen, antwoord, soort, "onderbouw", controle,
                  None, tolerantie=5e-3)


# --------------------------------------------------------------------------
# 8. Opgaven die niet op te lossen zijn
# --------------------------------------------------------------------------
#
# Zelfde constructie als de onthouding in bouw_instructie.py: de opgave ziet er
# precies zo uit als een gewone, en verschilt alleen doordat een noodzakelijk
# getal ontbreekt. Zonder deze categorie leert het model dat elke vraag met
# getallen erin een getal als antwoord heeft, en dan rekent het door met een
# gegeven dat het zelf heeft ingevuld. Dat is precies de hallucinatie die
# de projectdoelen naar nul wil.

_NAMEN = ["Sanne", "Youssef", "Meike", "Bram", "Fatima", "Joris", "Lotte", "Daan",
          "Amir", "Noor", "Sem", "Iris", "Tycho", "Zeynep", "Ravi", "Elske"]
_EENHEID_LENGTE = ["cm", "m", "mm", "dm"]

# Elke vorm is een sjabloon met gaten, en de gaten worden gevuld uit lijsten en
# uit getalbereiken. Dat is niet cosmetisch: de eerste versie had zes vaste
# zinnen met een klein getalbereik, dus ongeveer 180 unieke opgaven. Zodra die
# op waren bleef de bouwlus dubbelingen produceren tot het pogingenplafond, en
# dan levert hij stil te weinig onthoudingsvoorbeelden. Nu is de ruimte
# ruwweg 10^5 groot en is uitputting geen scenario meer.
_ONVOLDOENDE_VORMEN = [
    lambda r: (f"Een rechthoek is {r.randint(3, 90)} {r.choice(_EENHEID_LENGTE)} lang. "
               f"Bereken de oppervlakte.", "de breedte"),
    # De naam wordt één keer getrokken. Er stonden twee losse trekkingen, en
    # dan stond er "Sanne fietst 39 km naar school. Hoe lang is Lotte
    # onderweg?": een opgave die niet onvolledig is maar onzinnig.
    lambda r: (lambda n: (f"{n} koopt een jas die {r.choice([10, 15, 20, 25, 30, 40])}% "
                          f"in prijs is verlaagd. Wat betaalt {n}?",
                          "de oorspronkelijke prijs"))(r.choice(_NAMEN)),
    lambda r: (f"In een rechthoekige driehoek is één rechthoekszijde "
               f"{r.randint(3, 60)} {r.choice(_EENHEID_LENGTE)}. Bereken de schuine zijde.",
               "de lengte van de tweede rechthoekszijde"),
    lambda r: (f"In een zak zitten {r.randint(3, 40)} rode knikkers en een aantal blauwe. "
               f"Hoe groot is de kans dat je blind een rode pakt?",
               "het aantal blauwe knikkers"),
    lambda r: (f"Een cilinder is {r.randint(3, 80)} {r.choice(['cm', 'm'])} hoog. "
               f"Bereken de inhoud.", "de straal of de diameter"),
    lambda r: (f"Een populatie van {r.randint(20, 900) * 10} dieren groeit elk jaar met "
               f"een vast percentage. Hoe groot is de populatie na {r.randint(2, 15)} jaar?",
               "het groeipercentage"),
    lambda r: (lambda n: (f"{n} fietst {r.randint(4, 60)} km naar school. "
                          f"Hoe lang is {n} onderweg?", "de snelheid"))(r.choice(_NAMEN)),
    lambda r: (f"Een balk is {r.randint(2, 50)} cm lang en {r.randint(2, 50)} cm breed. "
               f"Bereken de inhoud.", "de hoogte"),
    lambda r: (f"Op een kaart is een afstand {r.randint(2, 60)} cm. Hoeveel meter is dat "
               f"in werkelijkheid?", "de schaal van de kaart"),
    lambda r: (f"{r.choice(_NAMEN)} haalde voor {r.randint(3, 9)} toetsen een gemiddelde "
               f"van {r.randint(5, 9)},{r.randint(0, 9)}. Welk cijfer stond er op de "
               f"laatste toets?", "de afzonderlijke cijfers"),
    lambda r: (f"Een bedrag van {euro(r.randint(100, 9000))} staat {r.randint(2, 20)} jaar "
               f"op een spaarrekening. Hoeveel staat er dan op?", "de rente per jaar"),
    lambda r: (f"Een driehoek heeft een basis van {r.randint(3, 60)} cm. Bereken de "
               f"oppervlakte.", "de hoogte"),
    lambda r: (f"Van {r.randint(20, 800)} leerlingen gaat een deel met de bus. "
               f"Hoeveel procent is dat?", "het aantal leerlingen dat met de bus gaat"),
    lambda r: (f"Los op: {term(r.choice([n for n in range(-9, 10) if n]), 'x', True)}"
               f"{term(r.randint(-20, 20), '')} = c", "de waarde van c"),
]


# Welke van de ontbrekende gegevens meervoud zijn. Dit staat als lijst en niet
# als regel, en dat is met opzet.
#
# De eerste versie leidde het getal af uit de uitgang: "de" plus een woord op
# -en of -s is meervoud. Dat gaf "Er ontbreken de oorspronkelijke prijs",
# want "prijs" eindigt op een s en is enkelvoud. Nederlandse meervoudsvorming
# is niet aan de uitgang te zien (huis/huizen, prijs/prijzen, cijfer/cijfers),
# dus elke regel die je hier verzint heeft uitzonderingen, en die uitzonderingen
# komen honderdduizend keer in de trainingsdata terecht.
#
# Deze lijst is met de hand en klopt daarom. Komt er een vorm bij die meervoud
# is, dan hoort hij hier ook bij; staat hij er niet in, dan schrijft de
# generator "ontbreekt" en dat is bij veertien van de vijftien goed.
_MIST_MEERVOUD = {"de afzonderlijke cijfers"}


# Hoe de tweede zin het ontbrekende gegeven noemt. Meer dan één vorm, omdat de
# eerste zin uit `ONVOLDOENDE_VARIANTEN` zelf al "ontbreekt" of "mis ik" kan
# zeggen. Gemeten 20-08-2026: 37,9% van de onvoldoende-antwoorden zei het twee
# keer ("Er ontbreekt een waarde, dus ik kan die som niet oplossen. Er ontbreekt
# de waarde van c."). Dat is geen fout maar het leest als een sjabloon, en een
# model dat op sjablonen traint schrijft sjablonen.
_MIST_ZINNEN_ONTBREEKT = ["Er {ww} {mist}."]
_MIST_ZINNEN_ANDERS = [
    "Wat er niet bij staat is {mist}.",
    "Daarvoor heb ik {mist} nodig.",
    "{Mist} staat er niet bij.",
    "Zonder {mist} kom ik er niet.",
]


def _ontbreekt(mist: str, rng: random.Random | None = None,
               vermijd_ontbreekt: bool = False) -> str:
    """"Er ontbreekt de hoogte" tegenover "Er ontbreken de afzonderlijke cijfers".

    Zonder de werkwoordskeuze stond er "Er ontbreekt de afzonderlijke cijfers"
    in de data. Een generator die honderdduizend keer dezelfde congruentiefout
    maakt leert het model die fout, en dan staat hij in élk antwoord dat het
    model later geeft. Gevonden 17-08-2026.

    `vermijd_ontbreekt` kiest een formulering zonder dat werkwoord, voor als de
    zin ervoor het al gebruikt heeft.
    """
    werkwoord = "ontbreken" if mist in _MIST_MEERVOUD else "ontbreekt"
    if rng is None or not vermijd_ontbreekt:
        return f"Er {werkwoord} {mist}."
    vorm = rng.choice(_MIST_ZINNEN_ANDERS)
    return vorm.format(mist=mist, Mist=mist[0].upper() + mist[1:], ww=werkwoord)


def som_onvoldoende(rng: random.Random) -> Opgave:
    vraag, mist = rng.choice(_ONVOLDOENDE_VORMEN)(rng)
    uitleg = rng.choice(ONVOLDOENDE_VARIANTEN)
    herhaalt = "ontbre" in uitleg.lower()
    antwoord = f"{uitleg} {_ontbreekt(mist, rng, herhaalt)}"
    return Opgave(vraag, [f"Wat je nodig hebt is {mist}, en dat staat er niet bij."],
                  antwoord, "onvoldoende_gegevens", "onderbouw",
                  ("geen", ""), None, onoplosbaar=True)


GENERATOREN = [
    # Elementair rekenen weegt zwaar, en dat is met opzet. Het is de som die
    # een gebruiker als eerste intypt om te kijken of het ding werkt, en de
    # som waarop dit model op 18-08 zakte.
    (som_elementair, 9), (som_tafel, 7), (som_faculteit, 3), (som_geld, 5),
    (som_optellen, 5), (som_vermenigvuldigen, 5), (som_deling_rest, 4),
    (som_volgorde, 5), (som_ggd_kgv, 3), (som_breuken, 7), (som_procent, 9),
    (som_verhouding, 5), (som_eenheden, 6), (som_machten, 4), (som_afronden, 3),
    (som_lineaire_vergelijking, 8), (som_herleiden, 5), (som_stelsel, 5),
    (som_kwadratisch, 7), (som_ongelijkheid, 4), (som_pythagoras, 5),
    (som_vlakke_figuur, 6), (som_ruimtefiguur, 5), (som_goniometrie, 4),
    (som_lineaire_functie, 4), (som_exponentieel, 4), (som_differentieren, 5),
    (som_integreren, 3), (som_centrummaten, 5), (som_kans, 5),
    (som_combinatoriek, 3), (som_keten, 10),
]


# --------------------------------------------------------------------------
# De controle
# --------------------------------------------------------------------------

def controleer(op: Opgave) -> bool:
    """Rekent de opgave na met sympy, langs een ander pad dan de tekst.

    De tekst en de uitwerking komen uit gewoon Python-rekenwerk. Deze functie
    begint opnieuw bij de ruwe parameters. Bij vergelijkingen wordt de oplossing
    gesubstitueerd, en dan is het geen tweede berekening maar een bewijs.

    Wat hier fout gaat wordt niet gerepareerd maar weggegooid en geteld. Een
    generator die systematisch zakt heeft een fout in de opgavetekst, en die
    hoor je te zien.
    """
    import sympy as sp

    soort = op.controle[0]
    x, y = sp.symbols("x y")
    omgeving = {"x": x, "y": y, "pi": sp.pi, "sqrt": sp.sqrt, "Rational": sp.Rational,
                "gcd": sp.gcd, "lcm": sp.lcm, "floor": sp.floor, "ceiling": sp.ceiling, "sin": sp.sin,
                "cos": sp.cos, "tan": sp.tan, "rad": sp.rad, "binomial": sp.binomial,
                "diff": sp.diff, "integrate": sp.integrate, "log": sp.log}

    try:
        if soort == "geen":
            return op.onoplosbaar and bool(op.antwoord.strip())

        if soort == "keten":
            # Elk deel apart nagerekend. Een keten waarvan alleen het slot
            # klopt is verdacht: dan is er onderweg iets rechtgetrokken.
            for sym, waarde in op.controle[1]:
                uit = sp.sympify(sym, locals=omgeving)
                verwacht = sp.nsimplify(waarde) if isinstance(waarde, Fraction)                     else sp.Float(waarde)
                if abs(float(uit) - float(verwacht)) > op.tolerantie * max(
                        1.0, abs(float(verwacht))):
                    return False
            return True

        if soort == "waarde":
            uit = sp.sympify(op.controle[1], locals=omgeving)
            verwacht = sp.nsimplify(op.waarde) if isinstance(op.waarde, Fraction) \
                else sp.Float(op.waarde)
            return abs(float(uit) - float(verwacht)) <= op.tolerantie * max(
                1.0, abs(float(verwacht)))

        if soort == "subs":
            expr = sp.sympify(op.controle[1], locals=omgeving)
            var = omgeving[op.controle[2]]
            return sp.simplify(expr.subs(var, sp.nsimplify(op.waarde))) == 0

        if soort == "identiek":
            a = sp.sympify(op.controle[1], locals=omgeving)
            b = sp.sympify(op.controle[2], locals=omgeving)
            return sp.simplify(sp.expand(a - b)) == 0

        if soort == "wortels":
            expr = sp.sympify(op.controle[1], locals=omgeving)
            gevonden = sorted(sp.solve(sp.Eq(expr, 0), x))
            return [sp.Integer(w) for w in op.controle[2]] == gevonden

        if soort == "stelsel":
            e1 = sp.sympify(op.controle[1], locals=omgeving)
            e2 = sp.sympify(op.controle[2], locals=omgeving)
            opl = sp.solve([e1, e2], [x, y], dict=True)
            return bool(opl) and opl[0][x] == op.controle[3] and \
                opl[0][y] == op.controle[4]

        if soort == "lijn":
            x1, y1, x2, y2, a, b = op.controle[1:]
            a, b = sp.Rational(a), sp.Rational(b)
            return (a * sp.Integer(x1) + b == sp.Rational(y1) and
                    a * sp.Integer(x2) + b == sp.Rational(y2))
    except Exception:
        return False
    return False


# --------------------------------------------------------------------------
# Opbouw van de trainingsvoorbeelden
# --------------------------------------------------------------------------

# De vorm van een uitwerking, niet de inhoud. De stappen zelf komen uit de
# generator en zijn per soort vast; wat hier wisselt is hoe ze op papier komen.
# Waarom dat nodig is: als elke uitwerking begint met de kale eerste stap en
# eindigt op "Antwoord:", dan leert het model die twee tekens herkennen in
# plaats van de redenering. Zelfde probleem als de dertien vraagvormen van
# 17-08, en dezelfde oplossing.
#
# De nummering is geen vaste lijst meer maar `None`, en de woordenlijsten
# lopen rond in plaats van vast te lopen op hun laatste woord. Met vijf vaste
# waarden gaf een uitwerking van negen stappen drie keer "Stap 4" achter
# elkaar, en dat is precies wat de langere staartdelingen sinds 20-08 opleveren.
_VERBINDINGEN = [
    ["Eerst", "Vervolgens", "Daarna", "Dan", "Ten slotte"],
    ["Om te beginnen", "Daarna", "Vervolgens", "Dan", "Tot slot"],
    None,     # doorlopend genummerd: Stap 1, Stap 2, ... Stap n
]

_SLOTZINNEN = [
    "Antwoord: {a}",
    "Antwoord: {a}",
    "Antwoord: {a}",
    "Het antwoord is {a}.",
    "Dus het antwoord is {a}.",
    "Daarmee kom je uit op {a}.",
]


def _uitwerking(op: Opgave, rng: random.Random,
                verbind: bool = False) -> str:
    """De stappen plus de conclusie, zoals je het op een blaadje zou schrijven.

    Met `verbind` komen de verbindingswoorden er gegarandeerd voor. Dat is de
    vorm voor een opdracht die om een uitwerking vraagt: dezelfde stappen staan
    dan ook in het denkblok, en zonder dit verschil zijn de twee blokken
    letterlijk hetzelfde.
    """
    stappen = list(op.stappen)

    keuze = 1.0 if verbind and len(stappen) >= 2 else rng.random()
    if keuze < 0.45 or len(stappen) < 2:
        regels = stappen                                  # kaal, zoals in een boek
    else:
        woorden = rng.choice(_VERBINDINGEN)
        regels = []
        genummerd = 0
        for i, s in enumerate(stappen):
            if s.startswith("Controle") or re.match(r"^[a-h]\. ", s):
                regels.append(s)      # anders staat er "Dan: Controle: ..."
                continue
            if woorden is None:
                genummerd += 1
                w = f"Stap {genummerd}"
            elif i == len(stappen) - 1:
                w = woorden[-1]
            elif i < len(woorden) - 1:
                w = woorden[i]
            else:
                # Rondlopen door de middelste woorden. Die zijn onderling
                # uitwisselbaar ("Daarna", "Vervolgens", "Dan"), en herhaling
                # met afwisseling leest beter dan drie keer hetzelfde woord.
                midden = woorden[1:-1]
                w = midden[(i - 1) % len(midden)]
            regels.append(f"{w}: {s}")

    if not op.onoplosbaar:
        # "Antwoord:" blijft de meerderheid, want daar wordt straks op gemeten.
        regels.append(rng.choice(_SLOTZINNEN).format(a=op.antwoord))
    return "\n".join(regels)


# Hoe een denkstap begint. Bewust anders van toon dan de uitwerking in het
# antwoord: dit is een kladblaadje en geen presentatie.
#
# "Laat ik het narekenen. " stond hier en is eruit. Er is op dat moment nog
# niets uitgerekend, dus er valt niets na te rekenen. Een aanloop die iets
# aankondigt wat er niet gebeurt, leert het model precies dat: zeggen dat het
# controleert zonder te controleren.
# "Wat wordt hier gevraagd: " is er ook uit. Die eindigt op een dubbele punt en
# plakte dus aan de eerste rekenregel vast: "Wat wordt hier gevraagd: 10 × 80 =
# 800". Wat er volgt is de berekening en niet de vraag.
_DENK_AANLOOP = [
    "", "", "",
    "Even uitrekenen. ",
    "Ik pak het stap voor stap aan. ",
    "Eerst kijken wat er gegeven is. ",
]

# Bij een onoplosbare opgave is de conclusie een andere: niet een uitkomst maar
# "dit kan niet". Dezelfde slotzin gebruiken zou het model leren dat een
# weigering op een uitkomst lijkt.
_DENK_SLOT_ONOPLOSBAAR = [
    "", "",
    "Dus dit kan ik niet uitrekenen.",
    "Zonder dat gegeven kom ik er niet.",
    "Dus ik moet zeggen dat het niet kan.",
]

# Hoe de laatste denkregel klinkt als de opgave om een bepaalde vorm vraagt.
_DENK_VORM = [
    "Gevraagd is {eis}, dus het antwoord wordt {a}.",
    "Er wordt {eis} gevraagd. Opgeschreven is dat {a}.",
    "Nog even de vorm: {eis}. Dan is het {a}.",
]

# Waaraan te zien is dat de opgave een vorm voorschrijft. Dit staat als tabel
# en niet per generator, omdat de eis in de vraagtekst zelf staat en die tekst
# uit twaalf verschillende generatoren komt. Een generator die morgen een
# afrondingseis toevoegt wordt hier vanzelf opgepikt.
_VORM_EISEN = [
    (re.compile(r"\b(?:afgerond op|rond af op|in)\s*2\s*decimalen", re.I),
     "het antwoord afgerond op 2 decimalen"),
    (re.compile(r"\b(?:afgerond op|rond af op|in)\s*1\s*decimaal", re.I),
     "het antwoord afgerond op 1 decimaal"),
    (re.compile(r"\bafgerond op gehelen\b", re.I), "het antwoord op gehelen"),
    (re.compile(r"\b(?:vereenvoudigde breuk|breuk in eenvoudigste vorm)\b", re.I),
     "een vereenvoudigde breuk"),
    (re.compile(r"\bals breuk\b", re.I), "het antwoord als breuk"),
    (re.compile(r"\bvereenvoudig\b", re.I), "het antwoord vereenvoudigd"),
    (re.compile(r"\bin (?:hele )?(?:euro|centen)\b", re.I), "het bedrag in euro"),
]


def _gevraagde_vorm(op: Opgave) -> str:
    """Welke vorm de opgave voorschrijft, of "" als hij niets voorschrijft."""
    if op.vorm_eis:
        return op.vorm_eis
    for patroon, eis in _VORM_EISEN:
        if patroon.search(op.vraag):
            return eis
    return ""


def _denkstap(op: Opgave, rng: random.Random) -> str:
    """De redenering die tussen de denktokens komt.

    Dit zijn dezelfde stappen als de uitwerking, want ze zijn door de generator
    berekend en door sympy nagerekend, en er is geen tweede bron van waarheid.
    Wat verschilt is de omlijsting: een aanloop, geen "Antwoord:"-regel, en de
    verbindingswoorden ("Eerst", "Vervolgens") die alleen in het antwoord staan.

    Er was een korte variant voor opdrachten die zelf al om een uitwerking
    vragen: eerste stap plus uitkomst, om te voorkomen dat het denkblok en het
    antwoord hetzelfde zouden zijn. Die is weg. Wat hij in de praktijk opleverde
    was dit:

        De aanpak: 515 - 702 = -187
        Dat geeft -1019.

    Zes van de zeven stappen ontbreken en de sprong ertussen is precies het
    rekenwerk. Zo leert het model dat je bij een lange som één stap opschrijft
    en dan het eindantwoord noemt, en dat is de vorm van gokken die deze hele
    taak moet uitroeien. Het denkblok telt nu altijd alle stappen; dat het
    antwoord ze soms herhaalt is de goedkopere fout.

    Bij een onoplosbare opgave is de denkstap juist de vaststelling dát er iets
    ontbreekt. Ook daar hoort geredeneerd te worden: "ik zie dat de hoogte er
    niet bij staat" is een redenering, en het is precies de redenering die het
    verschil maakt tussen weigeren en gokken.
    """
    regels = [s for s in op.stappen if s.strip()]
    if not regels:
        return ""

    kern = "\n".join(regels)
    if not op.onoplosbaar:
        eis = _gevraagde_vorm(op)
        kern += ("\n" + rng.choice(_DENK_VORM).format(eis=eis, a=op.antwoord)
                 if eis else f"\nDus: {op.antwoord}")

    uit = f"{rng.choice(_DENK_AANLOOP)}{kern}"
    slot = rng.choice(_DENK_SLOT_ONOPLOSBAAR) if op.onoplosbaar else ""
    return f"{uit}\n{slot}" if slot else uit


def naar_voorbeeld(op: Opgave, rng: random.Random) -> dict:
    """Een Opgave naar een trainingsvoorbeeld in het formaat van finetune.py.

    De uitwerking gaat altijd tussen de denktokens, ook als de opdracht om
    alleen het antwoord vraagt. Dat is de kern van de wijziging van 17-08-2026:
    hiervóór trainde de generator in dat geval op een antwoord zónder enige
    berekening ervoor, en dan leert het model dat "170 mm" een geldig antwoord
    is op een som die het niet heeft uitgerekend. Dat is precies de vorm van
    gokken die dit project wil uitroeien, en hij zat in de data zelf.

    De opdracht bepaalt nu alleen nog wat er ná het denken staat: de uitwerking
    plus het antwoord, of alleen het antwoord.
    """
    if op.onoplosbaar:
        # De helft krijgt een gewone somopdracht, zonder waarschuwing dat er
        # iets kan ontbreken. Dat is de helft waar het om gaat: kreeg élke
        # onoplosbare opgave de controle-opdracht, dan leert het model niet dat
        # een gegeven ontbreekt maar dat de zin "ontbreekt er een gegeven" een
        # weigering aankondigt. Het moet het zelf zien, ook als niemand het
        # vraagt, want zo stelt een gebruiker de vraag.
        if rng.random() < 0.5:
            sjabloon, _ = rng.choice(SOM_CONTROLE_VARIANTEN)
        else:
            sjabloon, _ = som_variant(rng)
        antwoord = op.antwoord
        met_uitwerking = False
    elif rng.random() < 0.15:
        # Een deel van de oplosbare opgaven krijgt dezelfde controle-opdracht als
        # de onoplosbare. Zonder die helft leert het model dat die opdracht altijd
        # "er ontbreekt iets" betekent, en dan weigert het te rekenen zodra iemand
        # netjes vraagt of de gegevens compleet zijn.
        sjabloon, _ = rng.choice(SOM_CONTROLE_VARIANTEN)
        antwoord = _uitwerking(op, rng, verbind=True)
        met_uitwerking = True
    else:
        sjabloon, met_uitwerking = som_variant(rng)
        antwoord = (_uitwerking(op, rng, verbind=True) if met_uitwerking
                    else op.antwoord)

    # Het denkblok bevat altijd alle stappen, ook als de opdracht om een
    # uitwerking vraagt. Zie _denkstap: de korte variant liet juist het
    # rekenwerk weg.
    denken = _denkstap(op, rng)
    v = dialoog(sjabloon.format(vraag=op.vraag), antwoord, denken=denken)
    v["taak"] = "som"
    v["met_uitwerking"] = met_uitwerking
    v["soort"] = op.soort
    v["niveau"] = op.niveau
    v["bron"] = "gegenereerd"
    return v


def _sleutel(vraag: str) -> str:
    """Voor ontdubbelen: alleen de opgave zelf, zonder opdrachtzin en opmaak."""
    return re.sub(r"\s+", " ", vraag).strip().lower()


def bouw(doel: int = 60_000, fractie_onoplosbaar: float = 0.12,
         seed: int = 20260817, uit_pad: str | None = None) -> Path:
    rng = random.Random(seed)
    gewichten = [g for _, g in GENERATOREN]
    functies = [f for f, _ in GENERATOREN]

    gezien: set[str] = set()
    voorbeelden: list[dict] = []
    gemaakt = Counter()
    gezakt = Counter()
    dubbel = 0
    pogingen = 0
    doel_onoplosbaar = int(doel * fractie_onoplosbaar)

    print(f"Genereren: {doel:,} opgaven uit {len(GENERATOREN)} generatoren, "
          f"waarvan {doel_onoplosbaar:,} zonder oplossing.")

    # Een ruime bovengrens op de pogingen, zodat een generator die alleen maar
    # dubbelingen produceert de lus niet laat hangen.
    # De kans is constant en corrigeert niet naar het doelaantal toe. Een
    # corrigerende kans loopt naar 1 zodra een generator zijn unieke ruimte op
    # heeft, en dan draait de lus zich vast op dubbelingen van diezelfde
    # generator. Dat gebeurde: 36.000 van de 37.500 pogingen waren dubbel.
    while len(voorbeelden) < doel and pogingen < doel * 25:
        pogingen += 1
        onoplosbaar = rng.random() < fractie_onoplosbaar
        f = som_onvoldoende if onoplosbaar else rng.choices(functies, gewichten)[0]

        op = f(rng)
        if op is None:
            continue
        if not controleer(op):
            gezakt[op.soort] += 1
            continue
        s = _sleutel(op.vraag)
        if s in gezien:
            dubbel += 1
            continue
        gezien.add(s)
        voorbeelden.append(naar_voorbeeld(op, rng))
        gemaakt[op.soort] += 1

    rng.shuffle(voorbeelden)
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    pad = Path(uit_pad) if uit_pad else UIT_DIR / "sommen.jsonl.gz"
    write_jsonl(pad, voorbeelden)

    print(f"\n  {len(voorbeelden):,} voorbeelden in {pad}")
    print(f"  {pogingen:,} pogingen, {dubbel:,} dubbel weggegooid")
    if gezakt:
        print(f"\n  GEZAKT OP DE CONTROLE ({sum(gezakt.values()):,}):")
        for soort, n in gezakt.most_common():
            deel = 100 * n / max(1, n + gemaakt[soort])
            vlag = "  <-- kijken" if deel > 2 else ""
            print(f"    {soort:<28}{n:>7,}  ({deel:4.1f}% van die soort){vlag}")
    else:
        print("  Geen enkele opgave gezakt op de controle.")

    print("\n  per soort:")
    for soort, n in gemaakt.most_common():
        print(f"    {soort:<28}{n:>7,}  ({100 * n / len(voorbeelden):4.1f}%)")

    print("\n  voorbeeld:")
    for v in voorbeelden[:3]:
        print(f"\n    [{v['soort']}] {v['prompt'].replace(chr(10), ' | ')[:220]}")
        print(f"       -> {v['antwoord'].replace(chr(10), ' | ')[:220]}")
    return pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Wiskundeopgaven genereren en nacontroleren")
    p.add_argument("--doel", type=int, default=60_000)
    p.add_argument("--onoplosbaar", type=float, default=0.12,
                   help="fractie opgaven waarbij een gegeven ontbreekt")
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--uit", default=None)
    a = p.parse_args()
    bouw(doel=a.doel, fractie_onoplosbaar=a.onoplosbaar, seed=a.seed, uit_pad=a.uit)
