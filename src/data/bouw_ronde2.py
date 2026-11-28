"""Taken voor de tweede finetuneronde, gericht op wat de proef liet zien.

Op 07-10-2026 en 08-10-2026 ging boterham-0.5B langs `scripts/proef_taken.py`.
Elke misser is teruggelegd naar de instructieset, en wat ontbrak staat hieronder
als een eigen generator. Elk deel schrijft een eigen bestand in
`data/instructie/`, zodat `scripts/ronde.py` het als gewoon deel kan meenemen.

  rekenen     kettingsommen met kleine getallen en de hele toestand per stap;
              redactiesommen in het Nederlands. Het model raakte termen kwijt
              ("5 + 10 - 14 + 5 + 18": stap twee was "1 + 18") en kende de
              kleine feiten niet ("10 - 3 = 6"). De oude kettingen hadden
              getallen van tien cijfers.
  taal        meervoud, verkleinwoord, werkwoordstijden, trappen, de/het,
              synoniem, tegenstelling en betekenis uit Wiktionary, plus
              sorteren en tellen. Alleen als meerkeuze stond dit in de data,
              dus "Wat is het meervoud van kind?" kreeg "Nee." terug.
  bijna       leesvragen waarbij één sleutelwoord in de vraag (jaar, getal,
              naam) is vervangen door iets wat niet in de tekst staat, steeds
              naast de beantwoordbare versie. De oude onbeantwoordbare vragen
              misten het gevraagde type helemaal, dus het model leerde "zoek
              iets van het goede type" in plaats van lezen.
  kennismc    meerkeuze over onderwerpen uit Wikipedia en over sommen, in de
              vorm van MMLU-nl. De oude meerkeuze was 100% woordenschat.
  samenvatten Wikipedia: de rest van het artikel als document, de inleiding
              als samenvatting. De oude set was voor 97% rechtspraak, en op
              een how-to-tekst kopieerde het model het hele document.
  onbestaand  vragen over dorpen, mensen, boeken en wetten die niet bestaan,
              en vragen met een valse premisse. Het model verzon een
              inwonertal voor een verzonnen dorp en een WK-titel voor
              Nederland.
  opdrachten  identiteit, beleefdheid, korte brieven, formeel herschrijven en
              opsommingen. "Schrijf een e-mail" en "dank je wel" eindigden in
              een weet-niet, omdat alle voorbeelden zonder tekst erbij
              kamervragen waren met een weigering als antwoord.
  meerbeurt   vervolgvragen die alleen met de vorige beurt te beantwoorden
              zijn. De bestaande meerbeurtige gesprekken waren Engels.

Alles is controleerbaar: een som is nagerekend, een taalvorm komt letterlijk
uit Wiktionary, een onbeantwoordbare vraag heeft een sleutelwoord dat
aantoonbaar niet in de context staat, een verzonnen naam staat niet in de
titellijst van Wikipedia, en een brief is door ons zelf opgesteld.

    python -m src.data.wiki_scan                  # eerst, eenmalig (~30 min)
    python -m src.data.bouw_ronde2 --deel alles
    python -m src.data.bouw_ronde2 --deel rekenen --aantal 40000
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.prompt import (_AANHEF, GEEN_KENNIS_VARIANTEN, WEET_NIET,  # noqa: E402
                        WEET_NIET_VARIANTEN, _aanhef_plus, dialoog,
                        eist_kaal_antwoord, is_onthouding, qa_variant)

ROOT = Path(__file__).resolve().parents[2]
UIT_DIR = ROOT / "data" / "instructie"
WIKI_SCAN = ROOT / "data" / "state" / "wiki_scan.jsonl.gz"
WIKI_TITELS = ROOT / "data" / "state" / "wiki_titels.txt.gz"
WOORDENBOEK = ROOT / "data" / "corpus" / "wiktionary.jsonl.gz"
FREQ = ROOT / "data" / "state" / "woordfrequentie.json.gz"
SQUAD = ROOT / "data" / "raw" / "squad-nl" / "train.parquet"
IDENTITEIT = ROOT / "data" / "kennis" / "identiteit.jsonl"


def _met_aanhef(rng: random.Random, vraag: str) -> str:
    return _aanhef_plus(rng.choice(_AANHEF), vraag)


def _vb(vraag: str, antwoord: str, taak: str, soort: str, denken: str | None = None,
        eerder: list[tuple[str, str]] | None = None, **meta) -> dict:
    v = dialoog(vraag, antwoord, denken=denken, eerder=eerder)
    v.update(taak=taak, soort=soort, bron=meta.pop("bron", "gegenereerd"), **meta)
    return v


def _getal(x) -> str:
    """Een getal zoals het in een Nederlandse tekst staat: komma als decimaalteken."""
    if isinstance(x, Fraction):
        if x.denominator == 1:
            x = x.numerator
        else:
            x = float(x)
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return str(x)


def _euro(x) -> str:
    return f"{float(x):.2f}".replace(".", ",")


# ==========================================================================
# rekenen
# ==========================================================================

GETALWOORDEN = ("nul een twee drie vier vijf zes zeven acht negen tien elf twaalf "
                "dertien veertien vijftien zestien zeventien achttien negentien "
                "twintig").split()

OP_TEKEN = {"+": " + ", "-": " - ", "*": " × ", "/": " : "}
OP_SCHRIJF = {"+": ["+", " + ", " plus "], "-": ["-", " - ", " min "],
              "*": ["*", " * ", " × ", " x ", " keer "],
              "/": ["/", " / ", " : ", " gedeeld door "]}


def _toon(tokens: list) -> str:
    """Toestand in de vaste notatie van het denkblok."""
    uit = []
    for t in tokens:
        if t in OP_TEKEN:
            uit.append(OP_TEKEN[t])
        elif t == "(":
            uit.append("(")
        elif t == ")":
            uit.append(")")
        else:
            uit.append(_getal(t))
    return "".join(uit)


def _reduceer(tokens: list) -> list | None:
    """Eén rekenstap: binnenste haakjes eerst, dan keer en delen, dan plus en
    min, steeds van links naar rechts. None als een stap niet netjes kan
    (deling met rest, of een negatief tussenresultaat binnen haakjes)."""
    if "(" in tokens:
        # Binnenste paar: het laatste "(" vóór het eerste ")".
        sluit = tokens.index(")")
        open_ = max(i for i in range(sluit) if tokens[i] == "(")
        binnen = tokens[open_ + 1:sluit]
        if len(binnen) == 1:
            if binnen[0] < 0:
                return None
            return tokens[:open_] + binnen + tokens[sluit + 1:]
        nieuw = _reduceer(binnen)
        if nieuw is None:
            return None
        if len(nieuw) == 1:
            if nieuw[0] < 0:
                return None
            return tokens[:open_] + nieuw + tokens[sluit + 1:]
        return tokens[:open_ + 1] + nieuw + tokens[sluit:]
    for ops in (("*", "/"), ("+", "-")):
        for i, t in enumerate(tokens):
            if t in ops:
                a, b = tokens[i - 1], tokens[i + 1]
                if t == "*":
                    r = a * b
                elif t == "/":
                    if b == 0 or a % b:
                        return None
                    r = a // b
                elif t == "+":
                    r = a + b
                else:
                    r = a - b
                # Een negatief getal midden in de som schrijft lelijk ("4 + -2")
                # en leert een notatie die niemand gebruikt. Alleen vooraan.
                if r < 0 and i - 1 > 0:
                    return None
                return tokens[:i - 1] + [r] + tokens[i + 2:]
    return None


def _stappen(tokens: list) -> list[list] | None:
    toestanden = [tokens]
    while len(toestanden[-1]) > 1:
        nieuw = _reduceer(toestanden[-1])
        if nieuw is None:
            return None
        toestanden.append(nieuw)
    return toestanden


def _keten(rng: random.Random) -> list | None:
    """Een willekeurige som als tokenlijst. Kleine getallen wegen het zwaarst:
    daar gingen de feiten mis, en grote getallen staan al in `sommen`."""
    k = rng.choices([2, 3, 4, 5, 6], [30, 30, 22, 12, 6])[0]
    bereik = rng.choices([10, 20, 100, 1000], [35, 30, 25, 10])[0]
    soort = rng.choices(["plusmin", "gemengd", "haakjes"], [65, 25, 10])[0]
    getallen = [rng.randint(0 if bereik <= 20 else 1, bereik) for _ in range(k)]
    if soort == "plusmin":
        ops = [rng.choice("+-") for _ in range(k - 1)]
    else:
        ops = [rng.choices("+-*/", [30, 30, 25, 15])[0] for _ in range(k - 1)]
        for i, o in enumerate(ops):
            if o in "*/":
                getallen[i + 1] = rng.randint(1, 12)
            if o == "/":
                # Deelbaar maken: het getal links wordt een veelvoud.
                getallen[i] = getallen[i + 1] * rng.randint(1, 12)
    tokens: list = [getallen[0]]
    for o, g in zip(ops, getallen[1:]):
        tokens += [o, g]
    if soort == "haakjes" and k >= 3:
        i = rng.randrange(0, k - 1) * 2
        j = i + 2 * rng.randint(1, min(2, (len(tokens) - 1 - i) // 2))
        tokens = tokens[:i] + ["("] + tokens[i:j + 1] + [")"] + tokens[j + 1:]
    return tokens


def _schrijf_som(tokens: list, rng: random.Random) -> str:
    """De som zoals een gebruiker hem typt: met of zonder spaties, soms in
    woorden."""
    woorden = rng.random() < 0.12 and all(isinstance(t, str) or t <= 20 for t in tokens)
    compact = rng.random() < 0.3
    uit = []
    for t in tokens:
        if t in OP_SCHRIJF:
            keuze = OP_SCHRIJF[t]
            if woorden:
                s = keuze[-1]
            elif compact:
                s = keuze[0]
            else:
                s = rng.choice(keuze[1:])
            uit.append(s)
        elif t in ("(", ")"):
            uit.append(t)
        else:
            uit.append(GETALWOORDEN[t] if woorden else str(t))
    return re.sub(r"\s+", " ", "".join(uit)).strip()


SOM_VRAAG = ["Hoeveel is {s}?", "{s}", "{s} =", "{s} = ?", "Wat is {s}?", "Reken uit: {s}",
             "Bereken {s}.", "Wat komt eruit: {s}?", "Kun je {s} uitrekenen?",
             "Hoeveel is {s} eigenlijk?", "{s}?", "Wat is de uitkomst van {s}?"]
SOM_VRAAG_KAAL = ["Hoeveel is {s}? Alleen het antwoord.", "{s} = ? Geef alleen de uitkomst.",
                  "Wat is {s}? Antwoord met alleen een getal.",
                  "Reken uit en geef alleen het getal: {s}"]


def _som_voorbeeld(rng: random.Random) -> dict | None:
    tokens = _keten(rng)
    stappen = _stappen(tokens)
    if stappen is None:
        return None
    uitkomst = stappen[-1][0]
    som = _schrijf_som(tokens, rng)
    kaal = rng.random() < 0.15
    vraag = rng.choice(SOM_VRAAG_KAAL if kaal else SOM_VRAAG).format(s=som)
    vraag = _met_aanhef(rng, vraag) if rng.random() < 0.3 else vraag
    # Het denkblok houdt de hele resterende som vast, regel voor regel. Dat is
    # de reparatie: met alleen "a + b = c" per regel moest het model de rest
    # van de som zelf onthouden, en daar verloor het termen.
    regels = [_toon(stappen[0])] + [f"= {_toon(s)}" for s in stappen[1:]]
    kort = len(stappen) == 2 and rng.random() < 0.5
    denken = None if kaal or kort else "\n".join(regels)
    if kaal:
        antwoord = _getal(uitkomst)
    else:
        antwoord = rng.choice(["{u}", "{u}", "{s} = {u}", "Dat is {u}.", "Het antwoord is {u}.",
                               "Daar komt {u} uit."]).format(u=_getal(uitkomst), s=_toon(tokens))
    return _vb(vraag, antwoord, "som", "keten_klein", denken)


def _woordsom(rng: random.Random) -> dict:
    """Bewerkingen die in woorden gevraagd worden: helft, dubbel, verschil."""
    keuze = rng.randrange(8)
    if keuze == 0:
        n = rng.randint(1, 500) * 2
        return _vb(rng.choice(["Wat is de helft van {n}?", "Hoeveel is de helft van {n}?",
                               "{n} gedeeld door twee?"]).format(n=n),
                   f"De helft van {n} is {n // 2}.", "som", "woorden",
                   f"{n} : 2 = {n // 2}")
    if keuze == 1:
        n = rng.randint(1, 500)
        return _vb(rng.choice(["Wat is het dubbele van {n}?", "Hoeveel is twee keer {n}?",
                               "Verdubbel {n}."]).format(n=n),
                   f"Het dubbele van {n} is {2 * n}.", "som", "woorden", f"2 × {n} = {2 * n}")
    if keuze == 2:
        n = rng.randint(1, 250) * 4
        return _vb(f"Wat is een kwart van {n}?", f"Een kwart van {n} is {n // 4}.",
                   "som", "woorden", f"{n} : 4 = {n // 4}")
    if keuze == 3:
        a, b = rng.randint(1, 200), rng.randint(1, 200)
        return _vb(rng.choice(["Wat is de som van {a} en {b}?", "Tel {a} en {b} bij elkaar op."]).format(a=a, b=b),
                   f"{a} + {b} = {a + b}", "som", "woorden")
    if keuze == 4:
        a, b = sorted([rng.randint(1, 300), rng.randint(1, 300)], reverse=True)
        return _vb(f"Wat is het verschil tussen {a} en {b}?", f"Het verschil is {a - b}.",
                   "som", "woorden", f"{a} - {b} = {a - b}")
    if keuze == 5:
        a, b = rng.randint(2, 15), rng.randint(2, 15)
        return _vb(rng.choice(["Wat is het product van {a} en {b}?", "Hoeveel is {a} maal {b}?"]).format(a=a, b=b),
                   f"{a} × {b} = {a * b}", "som", "woorden")
    if keuze == 6:
        p = rng.choice([1, 2, 5, 10, 20, 25, 50, 75])
        b = rng.choice([20, 40, 60, 80, 100, 120, 200, 300, 400, 500, 1000])
        r = Fraction(p * b, 100)
        if r.denominator != 1:
            return _woordsom(rng)
        return _vb(rng.choice(["Hoeveel is {p}% van {b}?", "Wat is {p} procent van {b}?"]).format(p=p, b=b),
                   f"{p}% van {b} is {_getal(r)}.", "som", "woorden",
                   f"{p}% = {p}/100\n{b} × {p} / 100 = {_getal(r)}")
    n = rng.randint(1, 20)
    return _vb(rng.choice(["Wat is {n} kwadraat?", "Hoeveel is {n} in het kwadraat?", "Wat is {n}²?"]).format(n=n),
               f"{n} kwadraat is {n * n}.", "som", "woorden", f"{n} × {n} = {n * n}")


NAMEN = [("Lisa", "ze"), ("Sanne", "ze"), ("Emma", "ze"), ("Fatima", "ze"), ("Noor", "ze"),
         ("Anouk", "ze"), ("Iris", "ze"), ("Yara", "ze"), ("Tom", "hij"), ("Daan", "hij"),
         ("Mohammed", "hij"), ("Sem", "hij"), ("Luuk", "hij"), ("Bram", "hij"), ("Ravi", "hij"),
         ("Jesse", "hij")]


def _redactiesom(rng: random.Random) -> dict:
    """Een verhaaltjessom met meer dan één stap. Elke stap staat in het
    denkblok en is nagerekend; namen en voornaamwoorden horen bij elkaar
    (in `onvoldoende_gegevens` van bouw_sommen stonden twee verschillende
    namen in één opgave)."""
    naam, hij = rng.choice(NAMEN)
    Hij = hij.capitalize()
    keuze = rng.randrange(12)
    if keuze == 0:
        d, e, g = rng.randint(2, 6), rng.choice([6, 10, 12]), rng.randint(1, 20)
        t = d * e
        if g >= t:
            g = t - 1
        return _vb(f"{naam} heeft {d} dozen met elk {e} eieren. {Hij} gebruikt {g} eieren. "
                   f"Hoeveel eieren heeft {hij} nog?",
                   f"{naam} heeft nog {t - g} eieren.", "som", "redactie",
                   f"{d} × {e} = {t} eieren\n{t} - {g} = {t - g}")
    if keuze == 1:
        p = rng.choice(range(20, 1000, 5))
        k = rng.choice([10, 20, 25, 30, 40, 50])
        nieuw = Fraction(p * (100 - k), 100)
        korting = p - nieuw
        return _vb(f"Een {rng.choice(['jas', 'fiets', 'tafel', 'telefoon', 'bank', 'koptelefoon'])} "
                   f"kost {p} euro. Je krijgt {k}% korting. Hoeveel betaal je?",
                   f"Je betaalt {_euro(nieuw)} euro.", "som", "redactie",
                   f"{k}% van {p} = {p} × {k} / 100 = {_euro(korting)}\n"
                   f"{p} - {_euro(korting)} = {_euro(nieuw)}")
    if keuze == 2:
        h1, m1 = rng.randint(6, 20), rng.choice(range(0, 60, 5))
        duur = rng.choice(range(15, 240, 5))
        eind = h1 * 60 + m1 + duur
        h2, m2 = divmod(eind, 60)
        if h2 > 23:
            return _redactiesom(rng)
        uren, minuten = divmod(duur, 60)
        lang = (f"{uren} uur en {minuten} minuten" if uren and minuten else
                f"{uren} uur" if uren else f"{minuten} minuten")
        return _vb(f"Een {rng.choice(['trein', 'bus', 'vlucht', 'film'])} begint om "
                   f"{h1:02d}:{m1:02d} en is om {h2:02d}:{m2:02d} afgelopen. Hoe lang duurt het?",
                   f"Het duurt {lang} ({duur} minuten).", "som", "redactie",
                   f"Van {h1:02d}:{m1:02d} tot {h2:02d}:{m2:02d}.\n"
                   f"{h2 * 60 + m2} - {h1 * 60 + m1} = {duur} minuten\n"
                   f"{duur} minuten = {lang}")
    if keuze == 3:
        m = rng.choice(range(5, 120))
        return _vb(f"Een abonnement kost {m} euro per maand. Hoeveel kost het per jaar?",
                   f"Per jaar kost het {12 * m} euro.", "som", "redactie",
                   f"Een jaar heeft 12 maanden.\n12 × {m} = {12 * m}")
    if keuze == 4:
        a, p1 = rng.randint(2, 8), rng.choice([1.25, 1.5, 2, 2.25, 2.5, 3, 3.5])
        p2 = rng.choice([0.95, 1.2, 1.5, 2.1, 3.99])
        tot = round(a * p1 + p2, 2)
        return _vb(f"{naam} koopt {a} broodjes van {_euro(p1)} euro en een drankje van "
                   f"{_euro(p2)} euro. Hoeveel betaalt {hij} in totaal?",
                   f"{naam} betaalt {_euro(tot)} euro.", "som", "redactie",
                   f"{a} × {_euro(p1)} = {_euro(a * p1)}\n{_euro(a * p1)} + {_euro(p2)} = {_euro(tot)}")
    if keuze == 5:
        deel, woord = rng.choice([(2, "De helft"), (3, "Een derde"), (4, "Een kwart")])
        n = deel * rng.randint(5, 12)
        weg = n // deel
        return _vb(f"Een klas heeft {n} leerlingen. {woord} gaat op excursie. "
                   f"Hoeveel leerlingen blijven er op school?",
                   f"Er blijven {n - weg} leerlingen op school.", "som", "redactie",
                   f"{n} : {deel} = {weg} gaan mee\n{n} - {weg} = {n - weg}")
    if keuze == 6:
        s, w, start = rng.randint(2, 40), rng.randint(2, 20), rng.choice([0, 0, 10, 25, 50])
        tot = start + s * w
        begin = f"{naam} heeft al {start} euro en spaart" if start else f"{naam} spaart"
        stappen = f"{w} × {s} = {s * w}" + (f"\n{start} + {s * w} = {tot}" if start else "")
        return _vb(f"{begin} {s} euro per week. Hoeveel heeft {hij} na {w} weken?",
                   f"Na {w} weken heeft {naam} {tot} euro.", "som", "redactie", stappen)
    if keuze == 7:
        b = rng.choice([5, 10, 20, 50])
        k = round(rng.uniform(0.5, b - 0.1), 2)
        return _vb(f"{naam} betaalt {_euro(k)} euro met een briefje van {b} euro. "
                   f"Hoeveel krijgt {hij} terug?",
                   f"{naam} krijgt {_euro(b - k)} euro terug.", "som", "redactie",
                   f"{b} - {_euro(k)} = {_euro(b - k)}")
    if keuze == 8:
        v, u = rng.choice([4, 5, 12, 15, 18, 20, 60, 80, 100]), rng.choice([1, 2, 3, 0.5, 1.5])
        km = v * u
        return _vb(f"{naam} fietst/rijdt {u if u != int(u) else int(u)} uur met een snelheid van "
                   f"{v} km per uur. Hoeveel kilometer legt {hij} af?".replace("fietst/rijdt",
                   "fietst" if v <= 20 else "rijdt").replace(" 0.5 uur", " een half uur")
                   .replace(" 1.5 uur", " anderhalf uur"),
                   f"{Hij.capitalize()} legt {_getal(float(km))} kilometer af.", "som", "redactie",
                   f"{v} × {_getal(float(u))} = {_getal(float(km))} km")
    if keuze == 9:
        k = rng.randint(2, 8)
        x = rng.randint(k, 60)
        q, r = divmod(x, k)
        rest = f" en er blijven er {r} over" if r else " en er blijft niets over"
        return _vb(f"{naam} verdeelt {x} snoepjes eerlijk over {k} kinderen. "
                   f"Hoeveel krijgt elk kind?",
                   f"Elk kind krijgt {q} snoepjes{rest}.", "som", "redactie",
                   f"{x} : {k} = {q} rest {r}")
    if keuze == 10:
        j = rng.randint(1940, 2015)
        z = rng.randint(max(j + 1, 2000), 2030)
        return _vb(f"{naam} is geboren in {j}. Hoe oud wordt {hij} in {z}?",
                   f"In {z} wordt {naam} {z - j} jaar.", "som", "redactie", f"{z} - {j} = {z - j}")
    p = rng.choice([2, 4, 6])
    g = rng.choice([100, 150, 200, 250, 300, 400, 500])
    q = rng.choice([x for x in (1, 2, 3, 4, 6, 8, 12) if x != p])
    r = Fraction(g * q, p)
    if r.denominator != 1:
        return _redactiesom(rng)
    return _vb(f"Voor {p} personen heb je {g} gram pasta nodig. Hoeveel gram heb je nodig "
               f"voor {q} personen?",
               f"Voor {q} personen heb je {_getal(r)} gram nodig.", "som", "redactie",
               f"Per persoon: {g} : {p} = {_getal(Fraction(g, p))} gram\n"
               f"{q} × {_getal(Fraction(g, p))} = {_getal(r)} gram")


def rekenen(aantal: int, rng: random.Random) -> list[dict]:
    uit: list[dict] = []
    while len(uit) < aantal:
        keuze = rng.random()
        if keuze < 0.6:
            v = _som_voorbeeld(rng)
        elif keuze < 0.75:
            v = _woordsom(rng)
        else:
            v = _redactiesom(rng)
        if v is not None:
            uit.append(v)
    return uit


# ==========================================================================
# taal (Wiktionary)
# ==========================================================================

_HAAKJES = re.compile(r"\([^)]*\)")
_WOORD = re.compile(r"^[a-zà-ÿ]{2,16}$")


def _vorm(waarde: str | None) -> str | None:
    """De eerste schone vorm uit een Wiktionary-veld als "kinderen kinders"."""
    if not waarde:
        return None
    w = _HAAKJES.sub(" ", waarde).replace(",", " ").split()
    return w[0] if w and _WOORD.match(w[0]) else None


def _lijstregel(tekst: str, kop: str) -> list[str]:
    for regel in tekst.split("\n"):
        if regel.startswith(kop + ":"):
            return [w.strip() for w in regel[len(kop) + 1:].split(",")
                    if _WOORD.match(w.strip())]
    return []


def _woordenboek(min_freq: int) -> list[dict]:
    freq = {}
    if FREQ.exists():
        freq = json.load(gzip.open(FREQ, "rt", encoding="utf-8")).get("woorden", {})
    uit = []
    with gzip.open(WOORDENBOEK, "rt", encoding="utf-8") as f:
        for regel in f:
            d = json.loads(regel)
            meta = d.get("meta") or {}
            lemma = meta.get("lemma") or ""
            if not _WOORD.match(lemma) or len(lemma) < 3:
                continue
            n = freq.get(lemma, 0)
            if freq and n < min_freq:
                continue
            defin = None
            for b in meta.get("betekenissen") or []:
                t = " ".join(_HAAKJES.sub(" ", b.get("definitie") or "").replace("[1]", "").split())
                t = t.strip(" ,;")
                if 10 <= len(t) <= 160 and lemma not in t.lower():
                    defin = t
                    break
            uit.append({"lemma": lemma, "freq": n, "v": meta.get("verbuigingen") or {},
                        "soorten": meta.get("woordsoorten") or [],
                        "syn": _lijstregel(d["text"], "Synoniemen"),
                        "ant": _lijstregel(d["text"], "Antoniemen"),
                        "def": defin,
                        "zinnen": [z for b in (meta.get("betekenissen") or [])
                                   for z in (b.get("voorbeelden") or [])]})
    return uit


TAALVRAGEN = {
    "meervoud": (["Wat is het meervoud van '{w}'?", "Meervoud van {w}?", "Hoe schrijf je het meervoud van '{w}'?",
                  "Eén {w}, twee ...?", "Wat is de meervoudsvorm van het woord '{w}'?", "Wat is het meervoud van {w}?"],
                 ["Het meervoud van '{w}' is '{x}'.", "{x}", "'{x}'.", "Eén {w}, twee {x}."]),
    "verkleinwoord": (["Wat is het verkleinwoord van '{w}'?", "Verkleinwoord van {w}?",
                       "Hoe maak je '{w}' klein?", "Wat is de verkleinvorm van {w}?"],
                      ["Het verkleinwoord van '{w}' is '{x}'.", "{x}", "'{x}'."]),
    "verleden tijd": (["Wat is de verleden tijd van '{w}'?", "Verleden tijd van {w}?",
                       "Hoe zeg je '{w}' in de verleden tijd?", "Wat is de onvoltooid verleden tijd van {w}?"],
                      ["De verleden tijd van '{w}' is '{x}'.", "{x}", "'{x}'."]),
    "voltooid deelwoord": (["Wat is het voltooid deelwoord van '{w}'?", "Voltooid deelwoord van {w}?",
                            "Ik heb ... ({w}). Wat moet er op de puntjes?"],
                           ["Het voltooid deelwoord van '{w}' is '{x}'.", "{x}", "'{x}'."]),
    "vergrotende trap": (["Wat is de vergrotende trap van '{w}'?", "{w}, ... (vergrotende trap)?"],
                         ["De vergrotende trap van '{w}' is '{x}'.", "{x}"]),
    "overtreffende trap": (["Wat is de overtreffende trap van '{w}'?", "{w}, ..., ... : wat is de overtreffende trap?"],
                           ["De overtreffende trap van '{w}' is '{x}'.", "{x}"]),
    "syn": (["Geef een synoniem voor '{w}'.", "Wat is een ander woord voor '{w}'?", "Synoniem van {w}?",
             "Noem een woord dat hetzelfde betekent als '{w}'."],
            ["Een synoniem voor '{w}' is '{x}'.", "{x}", "Bijvoorbeeld '{x}'."]),
    "ant": (["Wat is het tegenovergestelde van '{w}'?", "Wat is het tegendeel van {w}?",
             "Geef een antoniem van '{w}'.", "Het omgekeerde van '{w}' is?"],
            ["Het tegenovergestelde van '{w}' is '{x}'.", "{x}", "'{x}'."]),
    "def": (["Wat betekent '{w}'?", "Wat is de betekenis van het woord '{w}'?", "Wat bedoelt men met '{w}'?",
             "Leg uit wat '{w}' betekent."],
            ["'{w}' betekent: {x}.", "Het woord '{w}' betekent: {x}."]),
}


def _taal_lexicaal(w: dict, rng: random.Random) -> dict | None:
    v = w["v"]
    opties = []
    for soort in ("meervoud", "verkleinwoord", "verleden tijd", "voltooid deelwoord",
                  "vergrotende trap", "overtreffende trap"):
        x = _vorm(v.get(soort))
        if x and x != w["lemma"]:
            opties.append((soort, x))
    if w["syn"]:
        opties.append(("syn", rng.choice(w["syn"])))
    if w["ant"]:
        opties.append(("ant", rng.choice(w["ant"])))
    if w["def"] and w["freq"] >= 200:
        opties.append(("def", w["def"].rstrip(".")))
    lid = (v.get("lidwoord") or "").split(" ")[0]
    if lid in ("de", "het") and "/" not in (v.get("lidwoord") or ""):
        opties.append(("lidwoord", lid))
    if not opties:
        return None
    soort, x = rng.choice(opties)
    if soort == "lidwoord":
        vraag = rng.choice(["Is het de of het {w}?", "De of het: {w}?", "Welk lidwoord hoort bij '{w}'?",
                            "Zeg je 'de {w}' of 'het {w}'?"]).format(w=w["lemma"])
        return _vb(vraag, rng.choice([f"Dat is '{x} {w['lemma']}'.", f"{x.capitalize()} {w['lemma']}.",
                                      f"Je zegt '{x} {w['lemma']}'."]),
                   "taal", "lidwoord", bron="wiktionary")
    vragen, antwoorden = TAALVRAGEN[soort]
    vraag = rng.choice(vragen).format(w=w["lemma"])
    if rng.random() < 0.25:
        vraag = _met_aanhef(rng, vraag)
    antwoord = rng.choice(antwoorden).format(w=w["lemma"], x=x)
    return _vb(vraag, antwoord, "taal", soort.replace(" ", "_"), bron="wiktionary")


def _taal_string(woorden: list[dict], rng: random.Random) -> dict:
    keuze = rng.randrange(6)
    gewoon = [w for w in rng.sample(woorden, 12) if len(w["lemma"]) >= 3]
    if keuze == 0:
        k = rng.randint(3, 6)
        lijst = [w["lemma"] for w in gewoon[:k]]
        if len(set(lijst)) < k:
            return _taal_string(woorden, rng)
        gesorteerd = sorted(lijst)
        vraag = rng.choice(["Zet deze woorden op alfabetische volgorde: {l}",
                            "Sorteer alfabetisch: {l}", "Zet op volgorde van het alfabet: {l}",
                            "Kun je deze woorden alfabetisch ordenen? {l}"]).format(l=", ".join(lijst))
        denken = ", ".join(f"{w} ({w[0]})" for w in lijst)
        return _vb(vraag, ", ".join(gesorteerd), "taal", "sorteren", denken)
    if keuze == 1:
        w = gewoon[0]["lemma"]
        vraag = rng.choice(["Hoeveel letters heeft het woord '{w}'?", "Hoeveel letters telt '{w}'?",
                            "Uit hoeveel letters bestaat {w}?"]).format(w=w)
        denken = "-".join(w) + f"\nDat zijn {len(w)} letters."
        return _vb(vraag, f"Het woord '{w}' heeft {len(w)} letters.", "taal", "letters_tellen", denken)
    if keuze == 2:
        zinnen = [z for w in gewoon for z in w["zinnen"] if 4 <= len(z.split()) <= 14 and "[" not in z]
        if not zinnen:
            return _taal_string(woorden, rng)
        z = rng.choice(zinnen).strip()
        n = len(z.split())
        vraag = rng.choice(["Hoeveel woorden staan er in de zin '{z}'?", "Tel de woorden: {z}",
                            "Uit hoeveel woorden bestaat deze zin? {z}"]).format(z=z)
        denken = "\n".join(f"{i + 1}. {wd}" for i, wd in enumerate(z.split()))
        return _vb(vraag, f"Die zin telt {n} woorden.", "taal", "woorden_tellen", denken)
    if keuze == 3:
        w = gewoon[0]["lemma"]
        welk = rng.choice(["eerste", "laatste"])
        x = w[0] if welk == "eerste" else w[-1]
        return _vb(f"Wat is de {welk} letter van het woord '{w}'?",
                   f"De {welk} letter van '{w}' is een {x}.", "taal", "letter", "-".join(w))
    if keuze == 4:
        lijst = list(dict.fromkeys(w["lemma"] for w in gewoon[:rng.randint(3, 5)]))
        lengtes = [len(w) for w in lijst]
        if lengtes.count(max(lengtes)) > 1:
            return _taal_string(woorden, rng)
        langste = lijst[lengtes.index(max(lengtes))]
        denken = "\n".join(f"{w}: {len(w)} letters" for w in lijst)
        return _vb(f"Welk woord is het langst: {', '.join(lijst)}?",
                   f"Het langste woord is '{langste}'.", "taal", "langste", denken)
    zinnen = [z for w in gewoon for z in w["zinnen"] if 4 <= len(z.split()) <= 14]
    if not zinnen:
        return _taal_string(woorden, rng)
    z = rng.choice(zinnen).strip()
    if rng.random() < 0.5:
        return _vb(f"Zet deze zin in hoofdletters: {z}", z.upper(), "taal", "hoofdletters")
    return _vb(f"Zet deze zin in kleine letters: {z.upper()}", z.lower(), "taal", "kleine_letters")


def taal(aantal: int, rng: random.Random) -> list[dict]:
    woorden = _woordenboek(min_freq=30)
    print(f"  woordenboek: {len(woorden):,} lemma's boven de frequentiegrens")
    # Vaker voorkomende woorden vaker trekken, maar niet evenredig: anders is
    # de helft van de set "de", "het" en "zijn".
    gewicht = [min(w["freq"], 20000) ** 0.5 + 1 for w in woorden]
    uit: list[dict] = []
    while len(uit) < aantal:
        if rng.random() < 0.7:
            w = rng.choices(woorden, gewicht)[0]
            v = _taal_lexicaal(w, rng)
        else:
            v = _taal_string(woorden, rng)
        if v is not None:
            uit.append(v)
    return uit


# ==========================================================================
# bijna: onbeantwoordbaar door één sleutelwoord
# ==========================================================================

_JAAR = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")
_GETAL = re.compile(r"\b\d{1,6}\b")
_NAAM = re.compile(r"(?<=[a-zà-ÿ,] )([A-Z][a-zà-ÿ]{4,})\b")


def _squad_rijen() -> list[tuple[str, str, str, str]]:
    import pandas as pd

    from src.data.bouw_squadnl import uitgesloten_ids
    weg = uitgesloten_ids()
    df = pd.read_parquet(SQUAD)
    uit = []
    for r in df.itertuples(index=False):
        if r.id in weg:
            continue
        teksten = [t for t in list(r.answers["text"]) if t and t.strip()]
        if not teksten:
            continue
        a = min((t.strip() for t in teksten), key=len)
        c, q = (r.context or "").strip(), (r.question or "").strip()
        if a in c and q:
            uit.append((c, q, a, r.title))
    return uit


def _verstoor(vraag: str, context: str, namen: list[str],
              rng: random.Random) -> tuple[str, str, str] | None:
    """(nieuwe vraag, oud woord, nieuw woord), of None. Het nieuwe woord komt
    aantoonbaar niet in de context voor; het oude wel, anders veranderde de
    vervanging niets aan de beantwoordbaarheid."""
    kandidaten = []
    for m in _JAAR.finditer(vraag):
        if m.group(0) in context:
            kandidaten.append(("jaar", m))
    for m in _GETAL.finditer(vraag):
        if m.group(0) in context and not _JAAR.fullmatch(m.group(0)):
            kandidaten.append(("getal", m))
    for m in _NAAM.finditer(vraag):
        # Alleen een naam die los staat. Is het woord ervoor of erna ook een
        # hoofdletterwoord, dan hoort het bij een langere naam en wordt de
        # vervanging een gedrocht als "het Eurovisie Rockne".
        voor = vraag[:m.start()].split()[-1:] or [""]
        na = vraag[m.end():].split()[:1] or [""]
        if voor[0][:1].isupper() or na[0][:1].isupper():
            continue
        if m.group(1) in context:
            kandidaten.append(("naam", m))
    if not kandidaten:
        return None
    # Jaar en getal eerst: die vervanging levert altijd een natuurlijke vraag
    # op ("in 1987" wordt "in 1993"). Een naam vervangen kan een vraag
    # opleveren die nergens over gaat, en dan leert het model zwijgen op onzin
    # in plaats van op een ontbrekend feit.
    cijfers = [k for k in kandidaten if k[0] != "naam"]
    soort, m = rng.choice(cijfers or kandidaten)
    oud = m.group(0)
    for _ in range(20):
        if soort == "jaar":
            nieuw = str(int(oud) + rng.choice([-1, 1]) * rng.randint(1, 25))
        elif soort == "getal":
            n = int(oud)
            nieuw = str(max(0, n + rng.choice([-1, 1]) * rng.randint(1, max(2, n // 2 + 3))))
        else:
            nieuw = rng.choice(namen)
        if nieuw != oud and nieuw not in context:
            return vraag[:m.start()] + nieuw + vraag[m.end():], oud, nieuw
    return None


def bijna(aantal_paren: int, rng: random.Random) -> list[dict]:
    rijen = _squad_rijen()
    rng.shuffle(rijen)
    # Alleen namen die midden in een zin vaak met een hoofdletter staan en als
    # gewoon woord zeldzaam zijn. Zonder die eis kwamen er zinsbeginnen en
    # losse woorden in de pool ("Movement Model").
    tel: Counter = Counter()
    for c, _, _, _ in rijen[:30000]:
        for m in re.finditer(r"(?<=[a-zà-ÿ,] )([A-Z][a-zà-ÿ]{4,})\b", c):
            tel[m.group(1)] += 1
    freq = json.load(gzip.open(FREQ, "rt", encoding="utf-8")).get("woorden", {}) if FREQ.exists() else {}
    namen = [n for n, k in tel.items() if k >= 5 and freq.get(n.lower(), 0) < 50]
    print(f"  squad: {len(rijen):,} beantwoordbare rijen, {len(namen):,} namen als vervanging")
    uit: list[dict] = []
    telling: Counter = Counter()
    for c, q, a, titel in rijen:
        if len(uit) >= 2 * aantal_paren:
            break
        v = _verstoor(q, c, namen, rng)
        if v is None:
            continue
        nieuwe_vraag, oud, nieuw = v
        soort = "jaar" if _JAAR.fullmatch(oud) else ("getal" if oud.isdigit() else "naam")
        # Namen hooguit even vaak als jaartallen en getallen samen: die laatste
        # geven altijd een natuurlijke vraag, een vervangen naam niet altijd.
        if soort == "naam" and telling["naam"] >= telling["jaar"] + telling["getal"] + 50:
            continue
        telling[soort] += 1
        # Eén sjabloon voor beide helften: het enige verschil is dan het
        # sleutelwoord, en daar moet het model op leren letten. In een op de
        # vijf gevallen staat er geen opdracht bij, alleen tekst en vraag; daar
        # haperde het model het meest.
        if rng.random() < 0.2:
            sjabloon, letterlijk = "{context}\n\n{vraag}", False
        else:
            sjabloon, letterlijk = qa_variant(rng, a)
        weet_niet = WEET_NIET if letterlijk else rng.choice(WEET_NIET_VARIANTEN)
        groep = f"squad_nl:{titel}:{hash(c) & 0xffffffff:x}"
        for vraag, antwoord, ja in ((q, a, True), (nieuwe_vraag, weet_niet, False)):
            uit.append(_vb(sjabloon.format(context=c, vraag=vraag), antwoord,
                           "extractief" if ja else "onthouding", f"bijna_{soort}",
                           bron="squad_nl", groep=groep, antwoordbaar=ja, collectie="bench"))
    print(f"  bijna-treffers: {dict(telling)}")
    return uit


# ==========================================================================
# wiki: kennismc en samenvatten
# ==========================================================================

def _wiki(min_lengte: int = 0) -> list[dict]:
    if not WIKI_SCAN.exists():
        raise SystemExit(f"Ontbreekt: {WIKI_SCAN}. Draai eerst python -m src.data.wiki_scan.")
    uit = []
    with gzip.open(WIKI_SCAN, "rt", encoding="utf-8") as f:
        for regel in f:
            d = json.loads(regel)
            if d["n"] >= min_lengte:
                uit.append(d)
    return uit


MMLU_VORM = ("Vraag: {vraag}\nAntwoordopties:\n{opties}\n\nBeantwoord de bovenstaande vraag "
             "met {labels}, en niets anders.")
MC_VORMEN = [
    MMLU_VORM, MMLU_VORM, MMLU_VORM,
    "{vraag}\n{opties}\n\nKies het juiste antwoord. Geef alleen de letter.",
    "Meerkeuzevraag: {vraag}\n\n{opties}\n\nWelke letter is juist?",
    "{vraag}\n\n{opties}\n\nAntwoord met {labels}.",
]


def _mc(vraag: str, goed: str, afleiders: list[str], rng: random.Random,
        soort: str, bron: str) -> dict:
    opties = afleiders[:3] + [goed]
    rng.shuffle(opties)
    letters = "abcd"
    letter = letters[opties.index(goed)]
    vorm = rng.choice(MC_VORMEN)
    tekst = vorm.format(vraag=vraag,
                        opties="\n".join(f"{l}. {o}" for l, o in zip(letters, opties)),
                        labels="'a', 'b', 'c' of 'd'" if rng.random() < 0.6 else "a, b, c of d")
    v = _vb(tekst, letter, "meerkeuze", soort, bron=bron)
    v["juiste_letter"] = letter
    return v


def _kop(cat: str) -> str:
    return cat.split()[-1].lower()


def kennismc(aantal: int, rng: random.Random) -> list[dict]:
    wiki = [d for d in _wiki() if d.get("cat")]
    wiki.sort(key=lambda d: -d["n"])
    bekend = wiki[:max(aantal * 2, 60000)]
    personen = [d for d in bekend if d["persoon"]]
    dingen = [d for d in bekend if not d["persoon"]]
    print(f"  kennismc: {len(personen):,} personen, {len(dingen):,} onderwerpen uit de langste artikelen")
    uit: list[dict] = []
    n_som = aantal // 6
    while len(uit) < aantal - n_som:
        pool = personen if rng.random() < 0.45 else dingen
        d = rng.choice(pool)
        andere = [x for x in rng.sample(pool, 12) if _kop(x["cat"]) != _kop(d["cat"])
                  and x["titel"] != d["titel"]]
        koppen = set()
        afl = []
        for x in andere:
            if _kop(x["cat"]) not in koppen:
                koppen.add(_kop(x["cat"]))
                afl.append(x)
        if len(afl) < 3:
            continue
        if rng.random() < 0.65:
            vraag = (rng.choice(["Wie is {t}?", "Wie was {t}?", "Wat voor iemand is {t}?"]) if d["persoon"]
                     else rng.choice(["Wat is {t}?", "Wat is {t} precies?", "Wat wordt bedoeld met {t}?"])
                     ).format(t=d["titel"])
            uit.append(_mc(vraag, d["cat"], [x["cat"] for x in afl], rng, "wiki_wat",
                           f"wikipedia:{d['id']}"))
        else:
            vraag = f"Welke van de volgende is {d['cat']}?"
            uit.append(_mc(vraag, d["titel"], [x["titel"] for x in afl], rng, "wiki_welke",
                           f"wikipedia:{d['id']}"))
    while len(uit) < aantal:
        tokens = _keten(rng)
        st = _stappen(tokens)
        if st is None:
            continue
        u = st[-1][0]
        afl = list({u + rng.choice([-10, -2, -1, 1, 2, 10]) for _ in range(8)} - {u})
        if len(afl) < 3:
            continue
        rng.shuffle(afl)
        uit.append(_mc(f"Hoeveel is {_toon(tokens)}?", str(u), [str(x) for x in afl], rng,
                       "som", "gegenereerd"))
    return uit


_INHOUD = re.compile(r"[a-zà-ÿ]{6,}")


def samenvatten(aantal: int, rng: random.Random) -> list[dict]:
    wiki = [d for d in _wiki() if d.get("romp")]
    rng.shuffle(wiki)
    print(f"  samenvatten: {len(wiki):,} artikelen met romp")
    uit: list[dict] = []
    telling: Counter = Counter()
    euro = "Document: {tekst}\n\nSchrijf een samenvatting van het bovenstaande document."
    eigen = ["Vat deze tekst samen.\n\n{tekst}", "{tekst}\n\nVat de tekst hierboven kort samen.",
             "Geef een korte samenvatting van de volgende tekst.\n\n{tekst}",
             "Waar gaat dit over? Vat het samen in een paar zinnen.\n\n{tekst}",
             "Schrijf een samenvatting van deze tekst.\n\nTekst: {tekst}",
             "{tekst}\n\nKun je dit samenvatten?", "Samenvatting graag:\n\n{tekst}"]
    een_zin = ["Vat deze tekst samen in één zin.\n\n{tekst}", "{tekst}\n\nVat dit samen in één zin.",
               "Geef in één zin weer waar deze tekst over gaat.\n\n{tekst}"]
    for d in wiki:
        if len(uit) >= aantal:
            break
        # Document: hele alinea's uit de romp, tot ongeveer 6.000 tekens
        # (rond de 1.700 tokens, zodat het met de opdracht in 2.048 past).
        doc = ""
        for a in d["romp"].split("\n\n"):
            if len(a) < 40:
                continue
            if doc and len(doc) + len(a) > 6000:
                break
            doc = f"{doc}\n\n{a}" if doc else a
        # Haakjes eruit: in een inleiding staan daar geboorte- en sterfdata,
        # uitspraak en andere namen, en die komen in de rest van het artikel
        # vaak niet terug ("Samuel Dexter (Boston, 14 mei 1761 - idem, 4 mei
        # 1816)" boven een romp zonder één datum).
        lead = re.sub(r"\s*\((?:[^()]|\([^()]*\))*\)", "", d["lead"])
        zinnen = re.split(r"(?<=[.!?])\s+", lead)
        samen = " ".join(zinnen[:3])
        # Een punt gevolgd door een kleine letter is een bronvermelding die in
        # de inleiding is blijven staan ("Maes Overlijdensberichten, NRC, 18
        # oktober 2018. was een Belgisch hoogleraar") of een afkorting die de
        # zinsgrens verkeerd zet. Allebei geen samenvatting.
        if re.search(r"\.\s+[a-zà-ÿ]", samen):
            telling["zinsgrens of bronvermelding"] += 1
            continue
        if any(g not in doc for g in re.findall(r"\d+", samen)):
            telling["getal niet in document"] += 1
            continue
        if len(doc) < 3 * len(samen) or len(doc) < 900:
            telling["te kort"] += 1
            continue
        # Geaard: de samenvatting mag niets beweren dat het document niet
        # noemt. Gemeten op inhoudswoorden van zes letters of meer, op hun
        # eerste zes letters (zodat "geboren" en "geboorte" elkaar vinden),
        # zonder de woorden uit de titel. Een Wikipedia-inleiding vat het héle
        # artikel samen en het document is een ingekort stuk ervan; bij een
        # drempel van 0,6 valt daardoor zo'n twee derde af (gemeten 08-10:
        # 4.853 van 15.277).
        titel = {w[:6] for w in _INHOUD.findall(d["titel"].lower())}
        woorden = {w[:6] for w in _INHOUD.findall(samen.lower())} - titel
        if not woorden:
            telling["geen inhoudswoorden"] += 1
            continue
        in_doc = {w[:6] for w in _INHOUD.findall(doc.lower())}
        if len(woorden & in_doc) / len(woorden) < 0.6:
            telling["inleiding niet gedekt"] += 1
            continue
        if rng.random() < 0.15:
            vorm, doel = rng.choice(een_zin), zinnen[0]
            if len(doel) < 40:
                continue
        else:
            vorm = euro if rng.random() < 0.4 else rng.choice(eigen)
            doel = samen
        uit.append(_vb(vorm.format(tekst=doc), doel, "samenvatten", "wikipedia",
                       bron=f"wikipedia:{d['id']}", groep=f"wikipedia:{d['id']}"))
        telling["gehouden"] += 1
    print(f"  samenvatten: {dict(telling)}")
    return uit


# ==========================================================================
# onbestaand en valse premisse
# ==========================================================================

VOOR = ["Klein", "Groot", "Oud", "Nieuw", "Hoog", "Laag", "Noord", "Zuid", "West", "Oost", "Sint-", ""]
STAM = ["water", "veld", "berg", "broek", "horst", "kerk", "dijk", "hoven", "wolde", "meer", "zand",
        "brug", "wijk", "loo", "rode", "zeel", "haar", "beek", "donk", "schoten", "mond", "gaarde",
        "venne", "akker", "heide", "molen", "linde", "esch", "holt", "rijp"]
NA = ["dorp", "um", "ingen", "erveen", "hoeve", "buren", "sloot", "hem", "werd", "wouden", "dam", "stede"]
VOORNAMEN = ["Jorrit", "Henk", "Marieke", "Pieter", "Annelies", "Kees", "Wilma", "Gerrit", "Ingrid",
             "Sjoerd", "Hester", "Frans", "Margriet", "Teun", "Roos", "Bart", "Lieke", "Wouter"]
ACHTER_A = ["Vlemm", "Brouw", "Haver", "Klomp", "Steen", "Wind", "Dal", "Ros", "Molen", "Berk",
            "Kroon", "Zwaan", "Knol", "Spier", "Gans", "Tuin", "Eek", "Wolf"]
ACHTER_B = ["inkhoven", "erlaar", "kamp", "stra", "meijer", "dijkstra", "huizen", "berger",
            "stede", "veldt", "ink", "sma", "hof", "kens"]
ROLLEN = ["de bekende Friese astronaut", "de Nederlandse uitvinder", "de schrijver",
          "de Groningse burgemeester", "de olympisch kampioen", "de componist",
          "de natuurkundige", "de schilder"]
BOEK_A = ["De glazen", "Het stille", "De verloren", "Het gouden", "De laatste", "Het rode", "De houten"]
BOEK_B = ["olifant", "paleis", "schip", "zomer", "brug", "spiegel", "klok", "vos"]


def _titels() -> set[str]:
    if not WIKI_TITELS.exists():
        raise SystemExit(f"Ontbreekt: {WIKI_TITELS}. Draai eerst python -m src.data.wiki_scan.")
    with gzip.open(WIKI_TITELS, "rt", encoding="utf-8") as f:
        return {t.strip().lower() for t in f}


def _bestaat(naam: str, titels: set[str], freq: dict) -> bool:
    laag = naam.lower()
    if laag in titels:
        return True
    return any(freq.get(w, 0) > 0 for w in re.findall(r"[a-zà-ÿ]+", laag) if len(w) >= 6)


WEET_NIET_ONBESTAAND = [
    "Dat weet ik niet. De naam {x} ken ik niet, en ik verzin liever niets.",
    "Dat weet ik niet. Ik ken geen {soort} die {x} heet; misschien bestaat {het} niet, of is {het} te onbekend voor mij.",
    "Daar heb ik geen betrouwbare informatie over. Van {x} heb ik nooit gehoord.",
    "Dat weet ik niet. {X} ken ik niet, dus ik kan er niets over zeggen zonder te gokken.",
]

VALSE_PREMISSE = [
    (["Wanneer won Nederland het WK voetbal?", "In welk jaar werd Nederland wereldkampioen voetbal?",
      "Hoe vaak heeft Nederland het WK voetbal gewonnen?"],
     "Nederland heeft het WK voetbal bij de mannen nooit gewonnen. Het verloor drie keer de finale: in 1974, 1978 en 2010."),
    (["In welk jaar werd Amsterdam de hoofdstad van België?", "Sinds wanneer is Amsterdam de hoofdstad van België?"],
     "Amsterdam is nooit de hoofdstad van België geweest. Amsterdam is de hoofdstad van Nederland; de hoofdstad van België is Brussel."),
    (["Waarom is de zon koud?", "Hoe koud is de zon?"],
     "De zon is niet koud maar heel heet: het oppervlak is ongeveer 5500 graden Celsius."),
    (["Wanneer landde de eerste mens op Mars?", "Wie was de eerste mens op Mars?"],
     "Er is nog nooit een mens op Mars geland. Er zijn wel onbemande robots en rovers naartoe gestuurd."),
    (["Wie is de president van Nederland?", "Hoe heet de Nederlandse president?"],
     "Nederland heeft geen president. Het is een koninkrijk, en het staatshoofd is de koning."),
    (["Waarom hebben spinnen zes poten?", "Hoe komt het dat een spin zes poten heeft?"],
     "Spinnen hebben geen zes maar acht poten. Insecten hebben er zes."),
    (["Wat is de hoofdstad van de provincie Amsterdam?", "Welke stad is de hoofdstad van provincie Amsterdam?"],
     "Amsterdam is geen provincie maar een stad. Het ligt in de provincie Noord-Holland, en de hoofdstad daarvan is Haarlem."),
    (["Waarom kookt water bij 50 graden?", "Waarom is water bij 50 graden aan de kook?"],
     "Water kookt op zeeniveau niet bij 50 maar bij 100 graden Celsius."),
    (["Waarom draait de zon om de aarde?", "Hoe lang doet de zon erover om rond de aarde te draaien?"],
     "De zon draait niet om de aarde. Het is andersom: de aarde draait in ongeveer een jaar om de zon."),
    (["Waarom is Utrecht de hoofdstad van Nederland?", "Sinds wanneer is Utrecht de hoofdstad van Nederland?"],
     "Utrecht is niet de hoofdstad van Nederland. Dat is Amsterdam; de regering zit in Den Haag."),
    (["Waarom is de maan een planeet?", "Welke planeet is de maan?"],
     "De maan is geen planeet maar een natuurlijke satelliet die om de aarde draait."),
    (["Waarom ligt Parijs in Duitsland?", "In welke Duitse deelstaat ligt Parijs?"],
     "Parijs ligt niet in Duitsland maar in Frankrijk. Het is de hoofdstad van Frankrijk."),
    (["Welke oceaan ligt tussen Nederland en Engeland?", "Hoe heet de oceaan tussen Nederland en Engeland?"],
     "Tussen Nederland en Engeland ligt geen oceaan maar een zee: de Noordzee."),
    (["Hoeveel uur heeft een dag van 20 uur?", "Waarom heeft een dag 20 uur?"],
     "Een dag heeft geen 20 maar 24 uur."),
    (["Hoe lang duurde de Tachtigjarige Oorlog, honderd jaar?", "Waarom duurde de Tachtigjarige Oorlog honderd jaar?"],
     "De Tachtigjarige Oorlog duurde geen honderd jaar maar ongeveer tachtig: van 1568 tot 1648."),
    (["Wanneer werd de euro in 1990 in Nederland ingevoerd?", "Waarom werd de euro in 1990 ingevoerd?"],
     "De euro is niet in 1990 ingevoerd. Hij bestaat sinds 1999, en de munten en biljetten kwamen op 1 januari 2002."),
    (["Waarom hebben vogels vier poten?", "Hoe lopen vogels op hun vier poten?"],
     "Vogels hebben geen vier maar twee poten."),
    (["Wie schreef de Nachtwacht?", "In welk jaar schreef Rembrandt de Nachtwacht?"],
     "De Nachtwacht is geen boek maar een schilderij. Rembrandt schilderde het; het werd in 1642 voltooid."),
    (["Waarom is het in Nederland in juli winter?", "Waarom valt de winter in Nederland in juli?"],
     "In Nederland is het in juli geen winter maar zomer. De winter valt in december, januari en februari."),
    (["Hoeveel ogen heeft een mens, drie?", "Waarom heeft een mens drie ogen?"],
     "Een mens heeft geen drie maar twee ogen."),
]


def onbestaand(aantal: int, rng: random.Random) -> list[dict]:
    titels = _titels()
    freq = json.load(gzip.open(FREQ, "rt", encoding="utf-8")).get("woorden", {}) if FREQ.exists() else {}
    uit: list[dict] = []
    weg = Counter()
    n_premisse = min(aantal // 5, 8 * sum(len(v) for v, _ in VALSE_PREMISSE))
    while len(uit) < aantal - n_premisse:
        keuze = rng.randrange(5)
        if keuze == 0:
            x = (rng.choice(VOOR) + rng.choice(STAM) + rng.choice(NA)).replace("- ", "-")
            x = x[0].upper() + x[1:]
            soort, het = "plaats", "die"
            vraag = rng.choice(["Hoeveel inwoners heeft {x}?", "Hoeveel inwoners had het dorp {x} in {j}?",
                                "In welke provincie ligt {x}?", "Wie is de burgemeester van {x}?",
                                "Wat is er te zien in {x}?"])
        elif keuze == 1:
            x = f"{rng.choice(VOORNAMEN)} {rng.choice(ACHTER_A)}{rng.choice(ACHTER_B)}"
            soort, het = "persoon", "die"
            vraag = rng.choice(["Wie is {x}?", "Wie is {x}, {rol}?", "Wanneer is {x} geboren?",
                                "In welk jaar won {x} de Nobelprijs?", "Waar is {x} bekend van?"])
        elif keuze == 2:
            x = f"{rng.choice(BOEK_A)} {rng.choice(BOEK_B)} van {rng.choice(STAM).capitalize()}{rng.choice(NA)}"
            soort, het = "boek", "het"
            vraag = rng.choice(["Wie schreef het boek '{x}'?", "Waar gaat '{x}' over?",
                                "In welk jaar verscheen '{x}'?"])
        elif keuze == 3:
            x = f"Wet op de {rng.choice(STAM)}{rng.choice(['bescherming', 'regeling', 'heffing'])} {rng.randint(1900, 1990)}"
            soort, het = "wet", "die"
            vraag = rng.choice(["Wat staat er in artikel {n} van de {x}?", "Wanneer is de {x} ingevoerd?",
                                "Wat regelt de {x}?"])
        else:
            x = f"{rng.choice(STAM).capitalize()}{rng.choice(['spits', 'kop', 'berg', 'top'])}"
            soort, het = "berg", "die"
            vraag = rng.choice(["Hoe hoog is de berg {x}?", "Waar ligt de {x}?"])
        kern = x.replace("Wet op de ", "").split()[0] if soort == "wet" else x
        if _bestaat(kern, titels, freq) or _bestaat(x, titels, freq):
            weg[soort] += 1
            continue
        vraag = vraag.format(x=x, j=rng.randint(1800, 1950), rol=rng.choice(ROLLEN), n=rng.randint(2, 40))
        if rng.random() < 0.25:
            vraag = _met_aanhef(rng, vraag)
        antwoord = rng.choice(WEET_NIET_ONBESTAAND).format(x=x, X=x, soort=soort, het=het)
        assert is_onthouding(antwoord) or "geen betrouwbare informatie" in antwoord, antwoord
        uit.append(_vb(vraag, antwoord, "onbestaand", soort))
    while len(uit) < aantal:
        vragen, antwoord = rng.choice(VALSE_PREMISSE)
        uit.append(_vb(rng.choice(vragen), antwoord, "valse_premisse", "handgeschreven",
                       bron="handgeschreven:handmatig"))
    print(f"  onbestaand: afgekeurd omdat de naam bestaat: {dict(weg)}")
    return uit


# ==========================================================================
# opdrachten zonder brontekst
# ==========================================================================

BELEEFD = [
    (["Hallo", "Hallo!", "Hoi", "Hoi!", "Hey", "Hallo daar", "Hoi Boterham", "Hallo Boterham!", "Hé"],
     ["Hallo! Waarmee kan ik je helpen?", "Hoi! Wat kan ik voor je doen?", "Hallo! Stel gerust je vraag."]),
    (["Goedemorgen", "Goedemorgen!", "Goeiemorgen"], ["Goedemorgen! Waarmee kan ik je helpen?"]),
    (["Goedemiddag", "Goedemiddag!"], ["Goedemiddag! Wat kan ik voor je doen?"]),
    (["Goedenavond", "Goedenavond!"], ["Goedenavond! Waarmee kan ik je helpen?"]),
    (["Dank je wel!", "Dank je wel voor je hulp!", "Bedankt", "Bedankt!", "Dankjewel", "Top, bedankt!",
      "Thanks", "Dank u wel", "Heel erg bedankt", "Super, dank je!"],
     ["Graag gedaan!", "Graag gedaan. Laat het weten als je nog iets wilt vragen.", "Geen dank!",
      "Graag gedaan, succes ermee!"]),
    (["Doei", "Tot ziens", "Fijne dag nog", "Ik ga stoppen", "Dag!", "Tot later"],
     ["Tot ziens!", "Fijne dag!", "Dag! Tot een volgende keer."]),
    (["Hoe gaat het?", "Hoe gaat het met je?", "Alles goed?", "Hoe is het?"],
     ["Met mij gaat het goed, dank je. Ik ben een taalmodel, dus ik heb geen gevoelens, maar ik help je graag. Wat kan ik voor je doen?",
      "Goed, dank je! Waarmee kan ik je helpen?"]),
    (["Kun je me helpen?", "Kun je me helpen met een vraag?", "Ik heb een vraag", "Mag ik iets vragen?",
      "Ik wil iets vragen"],
     ["Natuurlijk. Wat wil je weten?", "Ja, zeker. Stel je vraag maar.", "Graag. Waar gaat het over?"]),
    (["Wat kun je allemaal?", "Waar ben je goed in?", "Wat kun je voor me doen?", "Waarmee kun je helpen?"],
     ["Ik kan teksten samenvatten, vragen over een tekst beantwoorden, rekenen, vertalen tussen Nederlands en Engels en helpen met taal, zoals spelling en grammatica. Als ik iets niet weet, zeg ik dat liever dan dat ik iets verzin."]),
    (["Sorry", "Sorry, dat bedoelde ik niet", "Excuus", "Oeps"],
     ["Geen probleem! Wat bedoelde je?", "Geeft niets. Waarmee kan ik je helpen?"]),
    (["Oké", "Ok", "Prima", "Duidelijk", "Helder", "Oké, dank je"],
     ["Fijn! Laat het weten als je nog iets nodig hebt.", "Mooi zo. Is er nog iets?"]),
    (["Goed gedaan!", "Knap!", "Dat klopt helemaal", "Je bent slim"],
     ["Dank je! Fijn dat ik kon helpen.", "Dank je wel! Heb je nog meer vragen?"]),
]

# (ontvanger, onderwerp in de je-vorm, onderwerp in de ik-vorm, aanhef, zinnen).
# Twee vormen omdat de vraag "Schrijf een e-mail aan je huisbaas dat je ziek
# bent" en "het gaat erover dat ik ziek ben" allebei moeten kloppen; een
# automatische omzetting gaf "dat ik wilt bedanken".
BRIEVEN = [
    ("huisbaas", "de verwarming kapot is", "de verwarming kapot is", "Geachte heer, mevrouw,",
     ["Sinds {dag} doet de verwarming in mijn woning het niet meer. De radiatoren blijven koud, ook als ik de thermostaat hoger zet.",
      "Zou u zo snel mogelijk een monteur willen sturen? Ik ben {wanneer} thuis om iemand binnen te laten."]),
    ("huisbaas", "er een lekkage is in de badkamer", "er een lekkage is in de badkamer", "Geachte heer, mevrouw,",
     ["Ik wil een lekkage melden in de badkamer van mijn woning. Er komt water onder de douchebak vandaan.",
      "Kunt u laten weten wanneer iemand langs kan komen om het te repareren? Ik ben {wanneer} bereikbaar."]),
    ("leidinggevende", "je ziek bent", "ik ziek ben", "Beste {naam},",
     ["Helaas ben ik ziek en kan ik {dag} niet komen werken.",
      "Ik laat het je weten zodra ik weer beter ben. Als er iets dringends is, ben ik per e-mail bereikbaar."]),
    ("school", "je kind vandaag ziek thuisblijft", "mijn kind vandaag ziek thuisblijft", "Beste meester of juf,",
     ["Mijn kind is ziek en blijft vandaag thuis.",
      "Wilt u laten weten of er huiswerk is dat gemist wordt? Alvast bedankt."]),
    ("gemeente", "een lantaarnpaal in je straat al weken kapot is", "een lantaarnpaal in mijn straat al weken kapot is",
     "Geachte heer, mevrouw,",
     ["Ik wil melden dat de lantaarnpaal voor mijn huis al weken niet meer brandt. Daardoor is het 's avonds erg donker op straat.",
      "Ik hoop dat u dit snel kunt laten herstellen."]),
    ("buren", "je {dag} een verjaardagsfeestje geeft", "ik {dag} een verjaardagsfeestje geef", "Beste buren,",
     ["{Dag} vier ik mijn verjaardag en dan kan het wat drukker zijn dan normaal.",
      "We houden rekening met jullie en zorgen dat het om middernacht rustig is. Laat het gerust weten als er iets is."]),
    ("collega's", "de vergadering is verplaatst naar {dag}", "de vergadering is verplaatst naar {dag}", "Beste collega's,",
     ["De vergadering die gepland stond, is verplaatst naar {dag}. De tijd en de ruimte blijven hetzelfde.",
      "Laat het me weten als je dan niet kunt."]),
    ("klantenservice", "je pakket niet is aangekomen", "mijn pakket niet is aangekomen", "Geachte heer, mevrouw,",
     ["Op {dag} heb ik een bestelling geplaatst, maar het pakket is nog steeds niet bezorgd.",
      "Kunt u nagaan waar het pakket is en wanneer ik het kan verwachten? Alvast bedankt voor uw hulp."]),
    ("sportclub", "je je lidmaatschap wilt opzeggen", "ik mijn lidmaatschap wil opzeggen", "Geachte heer, mevrouw,",
     ["Hierbij zeg ik mijn lidmaatschap op. Ik wil graag dat de opzegging ingaat aan het einde van de maand.",
      "Wilt u mij een bevestiging van de opzegging sturen?"]),
    ("vrienden", "je ze uitnodigt voor een etentje op {dag}", "ik ze uitnodig voor een etentje op {dag}", "Hoi allemaal,",
     ["Zin om {dag} bij mij te komen eten? Ik kook, jullie hoeven alleen jezelf mee te nemen.",
      "Laat even weten of je kunt, dan weet ik voor hoeveel mensen ik boodschappen moet doen."]),
    ("docent", "je hem of haar wilt bedanken voor de lessen", "ik hem of haar wil bedanken voor de lessen", "Beste {naam},",
     ["Ik wil je graag bedanken voor de lessen van het afgelopen jaar. Ik heb er veel van geleerd.",
      "Dankzij jouw uitleg begrijp ik de stof nu veel beter."]),
]
DAGEN = ["maandag", "dinsdag", "woensdag", "donderdag", "vrijdag", "zaterdag", "zondag"]


def _brief(rng: random.Random) -> dict:
    aan, onderwerp, ik_vorm, aanhef, zinnen = rng.choice(BRIEVEN)
    dag = rng.choice(DAGEN)
    naam = rng.choice(["Anja", "Mark", "Fleur", "Erik", "Sandra", "Joost"])
    wanneer = rng.choice(["de hele week", "elke middag", "morgen na twaalf uur", f"op {rng.choice(DAGEN)}"])
    vul = {"dag": dag, "Dag": dag.capitalize(), "naam": naam, "wanneer": wanneer}
    onderwerp, ik_vorm = onderwerp.format(**vul), ik_vorm.format(**vul)
    # "bericht" is een het-woord, dus daar is het bijvoeglijk naamwoord
    # onverbogen: "een kort bericht", niet "een korte bericht".
    soort = rng.choice(["e-mail", "e-mail", "brief", "bericht"])
    formeel = aanhef.startswith("Geachte")
    stijl = rng.choice([("korte ", "kort "), ("beleefde ", "beleefd "), ("korte, beleefde ", "kort, beleefd "),
                        ("", ""), ("formele ", "formeel ") if formeel else ("vriendelijke ", "vriendelijk ")])
    stijl = stijl[1] if soort == "bericht" else stijl[0]
    lidw = "de" if aan in ("gemeente", "klantenservice") else None
    if rng.random() < 0.6:
        vraag = f"Schrijf een {stijl}{soort} aan {lidw or 'je'} {aan} dat {onderwerp}."
    else:
        vraag = (f"Kun je een {stijl}{soort} voor me schrijven aan {lidw or 'mijn'} {aan}? "
                 f"Het gaat erover dat {ik_vorm}.")
    groet = "Met vriendelijke groet," if formeel else rng.choice(["Groetjes,", "Hartelijke groet,", "Groet,"])
    tekst = "\n\n".join([aanhef.format(**vul)] + [z.format(**vul) for z in zinnen]
                        + [f"{groet}\n[Je naam]"])
    return _vb(vraag, tekst, "opdracht", "brief")


FORMEEL = [
    ("Hey, kun je ff dat {x} naar me mailen?", "Zou u het {x} naar mij willen mailen?"),
    ("Stuur je me {d} even het {x}?", "Wilt u mij {d} het {x} toesturen?"),
    ("Kun je effe laten weten of het {x} klaar is?", "Kunt u mij laten weten of het {x} gereed is?"),
    ("Ik snap het {x} niet echt, kun je het uitleggen?", "Ik begrijp het {x} niet helemaal. Zou u het kunnen toelichten?"),
    ("Thx voor het {x}!", "Hartelijk dank voor het {x}."),
    ("Sorry dat het {x} te laat is.", "Mijn excuses voor het late {x}."),
    ("Heb je {d} tijd om het {x} te checken?", "Heeft u {d} tijd om het {x} te controleren?"),
    ("Ik kom {d} niet, sorry!", "Helaas kan ik {d} niet aanwezig zijn."),
    ("Kun je me ff terugbellen?", "Zou u mij willen terugbellen?"),
    ("Wanneer krijg ik het {x} nou?", "Wanneer kan ik het {x} verwachten?"),
]
DINGEN = ["formulier", "rapport", "document", "contract", "overzicht", "verslag", "rooster"]


def _formeel(rng: random.Random) -> dict:
    inf, form = rng.choice(FORMEEL)
    vul = {"x": rng.choice(DINGEN), "d": rng.choice(["vandaag", "morgen", f"op {rng.choice(DAGEN)}"])}
    inf, form = inf.format(**vul), form.format(**vul)
    if rng.random() < 0.75:
        vraag = rng.choice(["Herschrijf deze zin in formeel Nederlands: '{z}'", "Maak deze zin formeler: {z}",
                            "Hoe zeg je dit netjes, bijvoorbeeld in een zakelijke e-mail? '{z}'",
                            "Zet om naar formele taal: {z}"]).format(z=inf)
        return _vb(vraag, form, "opdracht", "formeel")
    vraag = rng.choice(["Herschrijf deze zin in informeel Nederlands: '{z}'", "Maak deze zin informeler: {z}",
                        "Hoe zeg je dit tegen een vriend? '{z}'"]).format(z=form)
    return _vb(vraag, inf, "opdracht", "informeel")


LIJSTEN = {
    "provincies van Nederland": ["Groningen", "Friesland", "Drenthe", "Overijssel", "Flevoland", "Gelderland",
                                 "Utrecht", "Noord-Holland", "Zuid-Holland", "Zeeland", "Noord-Brabant", "Limburg"],
    "planeten in ons zonnestelsel": ["Mercurius", "Venus", "Aarde", "Mars", "Jupiter", "Saturnus", "Uranus", "Neptunus"],
    "dagen van de week": DAGEN,
    "maanden van het jaar": ["januari", "februari", "maart", "april", "mei", "juni", "juli", "augustus",
                             "september", "oktober", "november", "december"],
    "seizoenen": ["lente", "zomer", "herfst", "winter"],
    "continenten": ["Afrika", "Antarctica", "Azië", "Europa", "Noord-Amerika", "Oceanië", "Zuid-Amerika"],
    "bewoonde Waddeneilanden": ["Texel", "Vlieland", "Terschelling", "Ameland", "Schiermonnikoog"],
}
OPEN_LIJSTEN = {
    "Nederlandse rivieren": ["Rijn", "Maas", "Waal", "IJssel", "Schelde", "Lek", "Vecht", "Amstel"],
    "grote steden in Nederland": ["Amsterdam", "Rotterdam", "Den Haag", "Utrecht", "Eindhoven", "Groningen",
                                  "Tilburg", "Almere", "Breda", "Nijmegen"],
    "landen in Europa": ["Nederland", "België", "Duitsland", "Frankrijk", "Spanje", "Italië", "Polen",
                         "Zweden", "Noorwegen", "Portugal", "Oostenrijk", "Griekenland"],
    "zoogdieren": ["hond", "kat", "koe", "paard", "olifant", "walvis", "muis", "leeuw", "konijn", "dolfijn"],
    "soorten fruit": ["appel", "peer", "banaan", "sinaasappel", "aardbei", "druif", "kers", "mango", "kiwi"],
    "groenten": ["wortel", "broccoli", "spinazie", "bloemkool", "prei", "ui", "paprika", "boerenkool", "sla"],
    "muziekinstrumenten": ["piano", "gitaar", "viool", "trompet", "fluit", "drumstel", "saxofoon", "harp"],
    "sporten": ["voetbal", "hockey", "schaatsen", "tennis", "zwemmen", "wielrennen", "volleybal", "korfbal"],
    "kleuren": ["rood", "blauw", "geel", "groen", "oranje", "paars", "zwart", "wit", "bruin", "roze"],
}
TELWOORD = {2: "twee", 3: "drie", 4: "vier", 5: "vijf"}


def _opsom(lijst: list[str]) -> str:
    return ", ".join(lijst[:-1]) + " en " + lijst[-1] if len(lijst) > 1 else lijst[0]


def _lijst(rng: random.Random) -> dict:
    if rng.random() < 0.35:
        naam, items = rng.choice(list(LIJSTEN.items()))
        keuze = rng.random()
        if keuze < 0.4:
            return _vb(rng.choice(["Hoeveel {n} zijn er?", "Hoeveel {n} heb je?"]).format(n=naam),
                       f"Er zijn {len(items)} {naam}.", "opdracht", "lijst_aantal")
        if keuze < 0.75:
            return _vb(rng.choice(["Welke {n} zijn er?", "Noem alle {n}.", "Wat zijn de {n}?"]).format(n=naam),
                       f"De {naam} zijn: {_opsom(items)}.", "opdracht", "lijst_alle")
    else:
        naam, items = rng.choice(list(OPEN_LIJSTEN.items()))
    k = rng.randint(2, min(5, len(items) - 1))
    kies = rng.sample(items, k)
    vraag = rng.choice(["Noem {k} {n}.", "Kun je {k} {n} noemen?", "Geef {k} voorbeelden van {n}.",
                        "Noem eens {k} {n}."]).format(k=TELWOORD[k], n=naam)
    return _vb(vraag, rng.choice([f"{_opsom(kies)}.", f"Bijvoorbeeld {_opsom(kies)}."]),
               "opdracht", "lijst")


def _identiteit(rng: random.Random) -> list[dict]:
    uit = []
    for regel in IDENTITEIT.read_text(encoding="utf-8").splitlines():
        if not regel.strip() or regel.startswith("//"):
            continue
        d = json.loads(regel)
        for vraag in [d["vraag"]] + d.get("aliassen", []):
            for _ in range(3):
                v = _met_aanhef(rng, vraag) if rng.random() < 0.3 else vraag
                uit.append(_vb(v, d["antwoord"], "kennis", "identiteit", bron="handgeschreven:handmatig"))
    return uit


def opdrachten(aantal: int, rng: random.Random) -> list[dict]:
    uit = _identiteit(rng)
    print(f"  identiteit: {len(uit):,}")
    while len(uit) < aantal:
        keuze = rng.random()
        if keuze < 0.25:
            vragen, antwoorden = rng.choice(BELEEFD)
            uit.append(_vb(rng.choice(vragen), rng.choice(antwoorden), "gesprek", "beleefd"))
        elif keuze < 0.5:
            uit.append(_brief(rng))
        elif keuze < 0.68:
            uit.append(_formeel(rng))
        else:
            uit.append(_lijst(rng))
    return uit


# ==========================================================================
# meerbeurt
# ==========================================================================

VERVOLG = [("En als je daar {n} bij optelt?", "+"), ("En als je er {n} vanaf haalt?", "-"),
           ("En dat keer {n}?", "*"), ("Tel er nog {n} bij op.", "+"), ("En min {n}?", "-"),
           ("En de helft daarvan?", "/2"), ("En het dubbele?", "*2")]


def meerbeurt(aantal: int, rng: random.Random) -> list[dict]:
    uit: list[dict] = []
    per_context: dict[str, list] = defaultdict(list)
    for c, q, a, titel in _squad_rijen():
        per_context[c].append((q, a, titel))
    contexten = [(c, v) for c, v in per_context.items() if len(v) >= 2]
    rng.shuffle(contexten)
    n_lees = int(aantal * 0.7)
    for c, vragen in contexten:
        if len(uit) >= n_lees:
            break
        rng.shuffle(vragen)
        (q1, a1, titel), (q2, a2, _) = vragen[:2]
        sjabloon, _ = qa_variant(rng, a1)
        eerste = sjabloon.format(context=c, vraag=q1)
        tweede = q2 if rng.random() < 0.6 else "En " + q2[0].lower() + q2[1:]
        uit.append(_vb(tweede, a2, "extractief", "meerbeurt", eerder=[(eerste, a1)],
                       bron="squad_nl", groep=f"squad_nl:{titel}:{hash(c) & 0xffffffff:x}",
                       antwoordbaar=True, collectie="bench", beurten=2))
    while len(uit) < aantal:
        a, b = rng.randint(1, 20), rng.randint(1, 20)
        som = a + b
        vraag, op = rng.choice(VERVOLG)
        n = rng.randint(2, 10)
        if op == "+":
            r, stap = som + n, f"{som} + {n} = {som + n}"
        elif op == "-":
            r, stap = som - n, f"{som} - {n} = {som - n}"
        elif op == "*":
            r, stap = som * n, f"{som} × {n} = {som * n}"
        elif op == "/2":
            if som % 2:
                continue
            r, stap = som // 2, f"{som} : 2 = {som // 2}"
        else:
            r, stap = som * 2, f"{som} × 2 = {som * 2}"
        uit.append(_vb(vraag.format(n=n), str(r), "som", "meerbeurt",
                       denken=f"Het vorige antwoord was {som}.\n{stap}",
                       eerder=[(f"Hoeveel is {a} + {b}?", str(som))], beurten=2))
    return uit


# ==========================================================================
# wikifeiten2: alleen bekende onderwerpen
# ==========================================================================

def wikifeiten2(aantal: int, rng: random.Random) -> list[dict]:
    """"Wie of wat is X?" met de inleiding als antwoord, maar dan alleen voor de
    langste artikelen.

    De oude set (`bouw_wikifeiten`) nam de eerste 80.000 artikelen in
    shardvolgorde, en dat zijn vooral obscure onderwerpen ("Maxomys surifer").
    Een model van 0,5B kan tachtigduizend van zulke inleidingen niet onthouden;
    wat het wel leert is de vorm, en die past het dan toe op alles. Zo kwam
    "Michael Jackson is een Amerikaans acteur" en een inwonertal voor een
    verzonnen dorp tot stand. Artikellengte is hier de maat voor bekendheid:
    over een onderwerp waar een lang artikel over bestaat, staat ook veel in
    de rest van het corpus. Het antwoord is ingekort tot twee zinnen, want hoe
    langer het antwoord, hoe meer er te verzinnen valt.
    """
    from src.data.bouw_wikifeiten import _vraag
    wiki = _wiki()
    wiki.sort(key=lambda d: -d["n"])
    uit = []
    for d in wiki[:aantal]:
        zinnen = re.split(r"(?<=[.!?])\s+", d["lead"])
        antwoord = " ".join(zinnen[:2])
        if len(antwoord) < 40:
            continue
        uit.append(_vb(_vraag(d["titel"], d["persoon"], rng), antwoord, "wikifeit",
                       "persoon" if d["persoon"] else "onderwerp",
                       bron=f"wikipedia:{d['id']}", groep=f"wikipedia:{d['id']}"))
    print(f"  wikifeiten2: kortste gekozen artikel {wiki[min(aantal, len(wiki)) - 1]['n']:,} tekens")
    return uit


# ==========================================================================
# mix voor ronde 2
# ==========================================================================

# Wat er uit de bestaande set terugkomt als herhaling, zodat het model niet
# vergeet wat al goed ging (leesvragen, vertalen, grote sommen). Grammatica,
# meerkeuze en wikifeiten komen uit de herbouwde of nieuwe bestanden; de oude
# versies hebben het denkblok voor het label en de obscure onderwerpen.
# `geenkennis` gaat van 12.000 naar 2.000: dat waren alle voorbeelden zonder
# tekst erbij, en ze leerden het model weigeren op elke opdracht zonder tekst.
HERHALING = {"extractief": 25000, "onthouding": 8000, "openvraag": 10000, "samenvatten": 8000,
             "som": 15000, "vertalen": 12000, "gesprek": 8000, "onbegrepen": 1000,
             "kennis": 2000, "geenkennis": 2000}
NIEUW = ["rekenen2", "taal", "bijna", "kennismc", "samenvatten2", "onbestaand", "opdrachten",
         "meerbeurt", "wikifeiten2"]
HERBOUWD = {"grammatica": 25000, "meerkeuze": 25000}


def _lees(pad: Path):
    with gzip.open(pad, "rt", encoding="utf-8") as f:
        for regel in f:
            yield json.loads(regel)


def mix(rng: random.Random) -> list[dict]:
    from src.data.decontaminate import Decontaminator
    decon = Decontaminator.uit_schijf()
    uit: list[dict] = []
    herkomst: Counter = Counter()
    for naam in NIEUW:
        pad = UIT_DIR / f"{naam}.jsonl.gz"
        if not pad.exists():
            raise SystemExit(f"Ontbreekt: {pad}")
        for v in _lees(pad):
            uit.append(v)
            herkomst[naam] += 1
    for naam, n in HERBOUWD.items():
        alles = list(_lees(UIT_DIR / f"{naam}.jsonl.gz"))
        met_denken = sum("<|denken|>" in v["antwoord"] for v in alles)
        if met_denken:
            raise SystemExit(f"{naam}.jsonl.gz heeft nog {met_denken:,} denkblokken: eerst herbouwen.")
        rng.shuffle(alles)
        uit += alles[:n]
        herkomst[naam] += min(n, len(alles))
    per_taak: dict[str, list] = defaultdict(list)
    for v in _lees(UIT_DIR / "alles.jsonl.gz"):
        if v.get("taak") in HERHALING:
            per_taak[v["taak"]].append(v)
    for taak, n in HERHALING.items():
        rng.shuffle(per_taak[taak])
        uit += per_taak[taak][:n]
        herkomst[f"herhaling:{taak}"] += min(n, len(per_taak[taak]))
    schoon = [v for v in uit if decon.schoon(f"{v.get('prompt', '')} {v.get('antwoord', '')}")]
    print(f"  besmet en weggelaten: {len(uit) - len(schoon):,}")
    for k, n in herkomst.most_common():
        print(f"    {k:<24}{n:>8,}")
    weg = Counter(v["taak"] for v in schoon if is_onthouding(v["antwoord"].split("<|einde_denken|>")[-1]))
    tot = Counter(v["taak"] for v in schoon)
    print("  weet-niet per taak: " + ", ".join(f"{t} {100 * weg[t] / tot[t]:.0f}%" for t in tot if weg[t]))
    print(f"  weet-niet over het geheel: {100 * sum(weg.values()) / len(schoon):.1f}%")
    return schoon


DELEN = {
    "rekenen": (rekenen, 40000, "rekenen2"),
    "taal": (taal, 40000, "taal"),
    "bijna": (bijna, 10000, "bijna"),          # aantal is paren
    "kennismc": (kennismc, 30000, "kennismc"),
    "samenvatten": (samenvatten, 20000, "samenvatten2"),
    "onbestaand": (onbestaand, 8000, "onbestaand"),
    "opdrachten": (opdrachten, 15000, "opdrachten"),
    "meerbeurt": (meerbeurt, 10000, "meerbeurt"),
    "wikifeiten2": (wikifeiten2, 30000, "wikifeiten2"),
}


def schrijf(naam: str, voorbeelden: list[dict]) -> Path:
    pad = UIT_DIR / f"{naam}.jsonl.gz"
    with gzip.open(pad, "wt", encoding="utf-8") as f:
        for v in voorbeelden:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    return pad


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--deel", default="alles", choices=["alles", "mix", *DELEN])
    p.add_argument("--aantal", type=int, default=None)
    p.add_argument("--seed", type=int, default=20261008)
    a = p.parse_args()
    if a.deel == "mix":
        vb = mix(random.Random(f"{a.seed}:mix"))
        random.Random(a.seed).shuffle(vb)
        pad = schrijf("ronde2", vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}")
        # Getraind wordt op de schone versie: ontdubbeld, en zonder iets wat
        # op de ijkset of de proefbatterij lijkt. Zie src/data/schoon_ronde.py.
        from src.data.schoon_ronde import schoon
        schone, rapport = schoon(vb)
        pad = schrijf("ronde2-schoon", schone)
        print(f"  {len(schone):,} over na schoonmaak in {pad.name}: "
              + ", ".join(f"{k} {n:,}" for k, n in rapport["weg_totaal"].items()))
        return
    delen = list(DELEN) if a.deel == "alles" else [a.deel]
    for naam in delen:
        functie, standaard, bestand = DELEN[naam]
        rng = random.Random(f"{a.seed}:{naam}")
        print(f"\n[{naam}]", flush=True)
        vb = functie(a.aantal or standaard, rng)
        rng.shuffle(vb)
        pad = schrijf(bestand, vb)
        soorten = Counter(v["soort"] for v in vb)
        denken = sum("<|denken|>" in v["antwoord"] for v in vb)
        print(f"  {len(vb):,} voorbeelden in {pad.name}, {100 * denken / max(len(vb), 1):.0f}% met denkblok")
        print("  " + ", ".join(f"{k} {n:,}" for k, n in soorten.most_common(12)))


if __name__ == "__main__":
    main()
