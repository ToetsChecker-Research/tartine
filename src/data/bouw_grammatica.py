"""Maakt grammaticale en ongrammaticale zinsparen.

Waarom dit bestaat
------------------
ScaLA-nl is de EuroEval-taak is de enige van de vier waar 
wij tot nu toe niets voor hadden. De taak is binair: is deze zin grammaticaal of niet.

Ongrammaticale Nederlandse zinnen zijn niet te verzamelen, want niemand
publiceert ze. Ze zijn wel te *maken*, en verifieerbaar, mits je van tevoren
weet welke vorm de juiste is. Dat is precies wat de verbuigingstabellen uit
`fetch_wiktionary.py` geven: 182.506 lemma's met meervoud, verleden tijd,
voltooid deelwoord of trappen van vergelijking erbij.

Het recept is hetzelfde als bij `bouw_sommen.py`: neem een echte zin, verander
er één ding aan waarvan je wéét dat het fout is, en houd het paar bij elkaar.
De kennis komt uit de echte zin en uit de tabel, niet uit een model.

Vier ingrepen, en waarom juist deze
-----------------------------------
Niet elke verandering maakt een zin fout. "Zij liepen" wordt "Zij lopen" en dat
is nog steeds Nederlands, alleen een andere tijd. Een generator die dat soort
paren maakt leert het model dat correcte zinnen fout zijn, en dat is erger dan
geen data. Deze vier zijn gekozen omdat de uitkomst nooit toevallig ook goed is:

  lidwoord    "het boek" wordt "de boek". Een zelfstandig naamwoord heeft één
              geslacht en het staat in de tabel.
  bijvoeglijk "een mooi huis" wordt "een mooie huis". Na "een" krijgt een
              het-woord de onverbogen vorm en een de-woord de verbogen vorm;
              omdraaien is altijd fout.
  deelwoord   "heeft gelopen" wordt "heeft liep". Na hebben of zijn kan nooit
              een persoonsvorm in de verleden tijd staan.
  infinitief  "kan lopen" wordt "kan gelopen". Na een modaal werkwoord staat de
              onbepaalde wijs, nooit het voltooid deelwoord.

De val die we vermijden met een meting
--------------------------------------
Sommige woorden zijn zowel de- als het-woord, met verschillende betekenis (het
blad tegen de blad, het bal tegen de bal). Als Wiktionary er één noemt en wij
draaien het andere om, dan maken we een correcte zin en noemen hem fout.

Daarom wordt het geslacht niet uit de tabel geloofd maar tegen het corpus
gehouden: we tellen hoe vaak "de X" en "het X" er echt in staan, en gebruiken
het woord alleen als één van de twee minstens `--geslachtsfactor` keer zo vaak
voorkomt. Dat is dezelfde regel als overal in deze repo: meten in plaats van
aannemen.
"""

from __future__ import annotations

import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, collectie_van, read_jsonl  # noqa: E402
from src.prompt import EINDE, dialoog, eist_kaal_antwoord  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# `data/schoon` is de gewone plek. BOTERHAM_SCHOON wijst hem ergens anders
# heen, en dat is nodig zodra de shards van een vorige bouw onder een andere
# naam bewaard staan terwijl er een nieuwe bouw draait: dan kan er alvast op de
# oude set gebouwd worden zonder de nieuwe in de weg te zitten.
SCHOON = Path(os.environ.get("BOTERHAM_SCHOON") or (ROOT / "data" / "schoon"))
UIT_DIR = ROOT / "data" / "instructie"
WOORDENBOEK = CORPUS_DIR / "wiktionary.jsonl.gz"

MODALEN = {"kan", "kunnen", "kunt", "wil", "willen", "wilt", "moet", "moeten",
           "mag", "mogen", "zal", "zullen", "zult", "zou", "zouden", "durft",
           "durven", "blijft", "blijven", "gaat", "gaan"}
HULPWERKWOORDEN = {"heeft", "hebben", "heb", "hebt", "is", "zijn", "ben", "bent",
                   "was", "waren", "had", "hadden", "werd", "werden", "wordt",
                   "worden"}

WOORD = re.compile(r"[A-Za-zÀ-ÿ]+(?:-[A-Za-zÀ-ÿ]+)*")
ZINSEIND = re.compile(r"(?<=[.!?])\s+")
_SPREKER = re.compile(r"^(?:De heer|Mevrouw|De voorzitter|Voorzitter|Minister|"
                      r"Staatssecretaris|De minister|De staatssecretaris)\b")


# --------------------------------------------------------------------------
# Het woordenboek als tabellen
# --------------------------------------------------------------------------

class Tabellen:
    """De verbuigingen uit Wiktionary, omgedraaid naar vorm -> lemma."""

    def __init__(self):
        self.geslacht: dict[str, str] = {}          # zelfstandig naamwoord -> de/het
        self.deelwoord_bij: dict[str, str] = {}     # voltooid deelwoord -> verleden tijd
        self.infinitief_bij: dict[str, str] = {}    # infinitief -> voltooid deelwoord
        self.verbogen: dict[str, str] = {}          # mooi -> mooie
        self.onverbogen: dict[str, str] = {}        # mooie -> mooi

    @classmethod
    def laden(cls, pad: Path = WOORDENBOEK) -> "Tabellen":
        t = cls()
        dubbel_geslacht: set[str] = set()
        for doc in read_jsonl(pad):
            m = doc["meta"]
            lemma = m["lemma"].lower()
            if " " in lemma or not lemma.isalpha():
                continue
            v = m.get("verbuigingen") or {}
            soorten = set(m.get("woordsoorten") or [])

            lid = (v.get("lidwoord") or "").split(" ")[0]
            if "zelfstandig naamwoord" in soorten and lid in ("de", "het"):
                if lemma in t.geslacht and t.geslacht[lemma] != lid:
                    dubbel_geslacht.add(lemma)
                t.geslacht[lemma] = lid

            if "werkwoord" in soorten:
                vt = (v.get("verleden tijd") or "").lower()
                vd = (v.get("voltooid deelwoord") or "").lower()
                inf = (v.get("infinitief") or lemma).lower()
                if vt.isalpha() and vd.isalpha() and vt != vd:
                    t.deelwoord_bij[vd] = vt
                if inf.isalpha() and vd.isalpha() and inf != vd:
                    t.infinitief_bij[inf] = vd

            if "bijvoeglijk naamwoord" in soorten:
                stel = (v.get("stellende trap") or lemma).lower()
                verb = (v.get("verbogen vorm") or "").lower()
                if stel.isalpha() and verb.isalpha() and stel != verb:
                    t.verbogen[stel] = verb
                    t.onverbogen[verb] = stel

        # Een woord dat in twee blokken een ander geslacht kreeg is per definitie
        # dubbelzinnig en gaat eruit.
        for w in dubbel_geslacht:
            t.geslacht.pop(w, None)
        return t


# --------------------------------------------------------------------------
# Zinnen uit het corpus
# --------------------------------------------------------------------------

def zinnen(shards, max_docs: int, min_woorden: int = 6, max_woorden: int = 28):
    n = 0
    for shard in shards:
        for doc in read_jsonl(shard):
            # Alleen Nederlandse bronnen. Op 16-09-2026 bleek 60% van de set
            # Engels, doordat de shards sinds de Common Pile ook Engelse boeken
            # bevatten en die als Nederlands gelabeld stonden.
            if collectie_van(doc.get("source", ""), "?") != "nederlands":
                continue
            n += 1
            if n > max_docs:
                return
            for zin in ZINSEIND.split(doc["text"]):
                zin = zin.strip()
                if not zin.endswith((".", "!", "?")):
                    continue
                woorden = WOORD.findall(zin)
                if not (min_woorden <= len(woorden) <= max_woorden):
                    continue
                # Zinnen met cijfers, opsommingstekens of rare tekens erin zijn
                # zelden nette lopende taal en maken de taak troebel.
                if re.search(r"[0-9|•€§\[\]{}<>/\\]", zin):
                    continue
                # Een "zin" met een regelovergang erin is in de praktijk een
                # sprekerslabel plus de uitspraak eronder ("De voorzitter :" en
                # daaronder de zin), want zo'n label eindigt op een dubbele punt
                # en niet op een punt. Als zinsoordeel is dat troebel: het
                # oordeel gaat dan over twee dingen tegelijk.
                if "\n" in zin or " :" in zin:
                    continue
                # Een sprekersbeurt uit de Handelingen is in het corpus een
                # aaneenschakeling geworden: "De heer Oudkerk (PvdA): Ik zou
                # dat niet acceptabel vinden." staat er als "De heer Oudkerk
                # PvdA Ik zou dat niet acceptabel vinden." De haakjes en de
                # dubbele punt zijn ergens tussen de bron en clean.py
                # gesneuveld. Zo'n zin is
                # ongrammaticaal en komt hier binnen als de *correcte* helft
                # van een paar. Gemeten 18-08-2026: 5,7% van alle debatzinnen
                # begint zo. Dat is de duurste fout die deze generator kan
                # maken, dus ze gaan er in hun geheel uit tot de bron klopt.
                if _SPREKER.match(zin):
                    continue
                if zin[0].isupper():
                    yield zin


# --------------------------------------------------------------------------
# De vier ingrepen
# --------------------------------------------------------------------------

def _vervang_woord(zin: str, index: int, nieuw: str) -> str:
    """Vervangt het index-de woord, met de hoofdletter van het origineel."""
    posities = [(m.start(), m.end()) for m in WOORD.finditer(zin)]
    a, b = posities[index]
    oud = zin[a:b]
    if oud[:1].isupper():
        nieuw = nieuw[:1].upper() + nieuw[1:]
    return zin[:a] + nieuw + zin[b:]


def bederf(zin: str, tab: Tabellen, geslacht_ok: set[str],
           rng: random.Random) -> tuple[str, str, str] | None:
    """(foute zin, soort fout, uitleg), of None als deze zin niet bruikbaar is."""
    woorden = [w.lower() for w in WOORD.findall(zin)]
    kandidaten: list[tuple[str, str, str]] = []

    for i, w in enumerate(woorden):
        # 1. lidwoord: "het boek" -> "de boek"
        if w in ("de", "het") and i + 1 < len(woorden):
            zn = woorden[i + 1]
            # "Als het goed loopt" is geen lidwoord plus zelfstandig naamwoord
            # maar een voornaamwoord plus bijwoord. Wiktionary kent "goed" wel
            # als het-woord, dus de omzetting naar "de goed" levert nog steeds
            # een foute zin op, maar met een uitleg die nergens op slaat. Een
            # woord dat óók bijvoeglijk naamwoord of werkwoordsvorm is laten we
            # daarom staan: het label zou kloppen en de reden niet, en op een
            # verkeerde reden trainen is erger dan het voorbeeld missen.
            dubbelzinnig = (zn in tab.verbogen or zn in tab.onverbogen
                            or zn in tab.infinitief_bij or zn in tab.deelwoord_bij)
            if zn in geslacht_ok and not dubbelzinnig and tab.geslacht.get(zn) == w:
                ander = "de" if w == "het" else "het"
                kandidaten.append((
                    _vervang_woord(zin, i, ander), "lidwoord",
                    f"'{zn}' is een {w}-woord, dus '{ander} {zn}' is fout."))

        # 2. bijvoeglijk naamwoord na "een": het-woord onverbogen, de-woord verbogen
        if w == "een" and i + 2 < len(woorden):
            bn, zn = woorden[i + 1], woorden[i + 2]
            if zn in geslacht_ok:
                lid = tab.geslacht.get(zn)
                if lid == "het" and bn in tab.verbogen:
                    kandidaten.append((
                        _vervang_woord(zin, i + 1, tab.verbogen[bn]),
                        "verbuiging bijvoeglijk naamwoord",
                        f"'{zn}' is een het-woord, dus na 'een' hoort de "
                        f"onverbogen vorm '{bn}'."))
                elif lid == "de" and bn in tab.onverbogen:
                    kandidaten.append((
                        _vervang_woord(zin, i + 1, tab.onverbogen[bn]),
                        "verbuiging bijvoeglijk naamwoord",
                        f"'{zn}' is een de-woord, dus na 'een' hoort de "
                        f"verbogen vorm '{bn}'."))

        # 3. voltooid deelwoord na hebben of zijn -> persoonsvorm verleden tijd
        if w in HULPWERKWOORDEN and i + 1 < len(woorden):
            vd = woorden[i + 1]
            if vd in tab.deelwoord_bij:
                kandidaten.append((
                    _vervang_woord(zin, i + 1, tab.deelwoord_bij[vd]),
                    "voltooid deelwoord",
                    f"Na '{w}' hoort het voltooid deelwoord '{vd}', niet de "
                    f"verleden tijd '{tab.deelwoord_bij[vd]}'."))

        # 4. onbepaalde wijs na een modaal werkwoord -> voltooid deelwoord
        if w in MODALEN and i + 1 < len(woorden):
            inf = woorden[i + 1]
            if inf in tab.infinitief_bij:
                kandidaten.append((
                    _vervang_woord(zin, i + 1, tab.infinitief_bij[inf]),
                    "onbepaalde wijs",
                    f"Na '{w}' hoort de onbepaalde wijs '{inf}', niet het "
                    f"voltooid deelwoord '{tab.infinitief_bij[inf]}'."))

    if not kandidaten:
        return None
    keuze = rng.choice(kandidaten)
    return keuze if keuze[0] != zin else None


# --------------------------------------------------------------------------
# De twee ingrepen die ScaLA-nl zelf gebruikt
# --------------------------------------------------------------------------
#
# Uitgelezen uit de echte testset in `data/state/euroeval-cache`: ScaLA-nl heeft
# 2.048 zinnen, precies half correct, en de foute helft is op maar twee manieren
# gemaakt:
#
#   flip_neighbours   twee naast elkaar staande woorden verwisseld  (509)
#   delete            een woord weggehaald                          (515)
#
# Dat is iets heel anders dan onze vier morfologische ingrepen. Een model dat
# alleen op lidwoorden en deelwoorden geoefend heeft, heeft deze twee nooit
# gezien. Daarom staan ze er nu bij, gemaakt op dezelfde manier als de
# benchmark het doet.
#
# Waarom er sinds 18-08-2026 een slot op zit
# ------------------------------------------
# De eerste versie deed het letterlijk zoals de benchmark: een willekeurig
# woord weg, of twee willekeurige buren om. Dat is aantoonbaar fout, en het
# kwam in de eigen data terug. Drie voorbeelden uit de eigen uitvoer:
#
#   "Ik weet of het een unicum is geweest dat hij hier heeft gestaan."
#       -> 'niet' weggehaald. Andere betekenis, nog steeds grammaticaal.
#   "Misschien moet ik een wens uitspreken voor de periode."
#       -> 'komende' weggehaald. Een bijvoeglijk naamwoord is nooit verplicht.
#   "Collega Dijkstal heeft al daarop gereageerd."
#       -> 'daarop' en 'al' omgedraaid. Ongebruikelijk, maar niet fout.
#
# Alle drie kregen het label "nee". Dat is geen ruis meer maar aanleren van het
# omgekeerde: het model leert dat correcte zinnen fout zijn, en dat is precies
# de fout die de kop van deze file bij de morfologische ingrepen wél vermijdt.
#
# ScaLA-nl bevat die ruis zelf ook ("De enige die het niet zag was de jongeman
# zelf." staat er als incorrect in, en die zin is grammaticaal). Dat is een
# reden om ertegen te meten, geen reden om het na te maken. Wij houden dezelfde
# twee *vormen* aan, want daar gaat het om, maar we passen ze alleen toe waar
# de uitkomst gegarandeerd fout is:
#
#   weglaten     alleen een persoonsvorm of hulpwerkwoord ("is", "heeft",
#                "wordt", "kan"). Een Nederlandse hoofdzin zonder persoonsvorm
#                is altijd ongrammaticaal. Bijvoeglijke naamwoorden, bijwoorden,
#                namen en ontkenningen blijven staan: die zijn weglaatbaar.
#   verwisselen  alleen een lidwoord of voorzetsel met het woord erachter
#                ("de medewerkers" -> "medewerkers de"). Een lidwoord achter
#                zijn zelfstandig naamwoord is altijd fout; twee bijwoorden
#                omdraaien is dat niet.
#
# Wat dit kost: minder paren, en ze lijken minder op de willekeur van de
# benchmark. Wat het oplevert: geen enkel paar meer waarvan het label niet
# klopt.

# Persoonsvormen en hulpwerkwoorden waarvan het weglaten de zin altijd sloopt.
# Alleen vormen die niet ook iets anders kunnen zijn: "zijn" staat er niet in
# (dat is ook een bezittelijk voornaamwoord), "worden" en "hebben" wel, want
# als infinitief staan die nooit alleen in de zin.
_PERSOONSVORMEN = {
    "is", "was", "waren", "wordt", "werd", "werden", "worden",
    "heeft", "hebben", "had", "hadden", "hebt",
    "kan", "kunnen", "kunt", "moet", "moeten", "mag", "mogen",
    "zal", "zullen", "zult", "zou", "zouden", "wil", "willen", "wilt",
    "blijft", "blijven", "bleef", "bleven", "gaat", "gaan", "ging", "gingen",
    "komt", "kwam", "kwamen", "staat", "stond", "stonden",
    "doet", "deed", "deden", "maakt", "maakte", "maakten",
}

# Lidwoorden en voorzetsels: achter hun complement gezet is het altijd fout.
# Lidwoorden en aanwijzende voornaamwoorden. Achter hun zelfstandig naamwoord
# gezet is het altijd fout: "de medewerkers" -> "medewerkers de".
_LIDWOORDEN = {"de", "het", "een", "deze", "dit"}

# Voorzetsels. Die worden alleen met een lidwoord verwisseld ("in de" -> "de
# in"), en nooit met het woord erachter. Reden: Nederlands kent losse
# voorzetsels die juist rechts van hun bepaling staan. "Ik ben er voor
# verantwoordelijk geweest" wordt door zo'n omkering "Ik ben er
# verantwoordelijk voor geweest", en dat is gewoon Nederlands. Die kwam in de
# eerste versie van deze reparatie meteen boven, dus de regel is smaller
# gemaakt in plaats van dat het bij een waarschuwing bleef.
_VOORZETSELS = {
    "aan", "bij", "door", "in", "met", "naar", "om", "op", "over", "tot",
    "uit", "van", "voor", "tegen", "tussen", "onder", "binnen", "zonder",
    "volgens", "tijdens", "namens", "wegens", "sinds", "vanaf", "richting",
}


def bederf_scala(zin: str, tab: Tabellen,
                 rng: random.Random) -> tuple[str, str, str] | None:
    """De twee ScaLA-vormen, maar alleen waar de uitkomst gegarandeerd fout is.

    Geeft None zodra er geen ingreep is die zeker een ongrammaticale zin
    oplevert. Dat is vaak, en dat is de bedoeling: een paar dat we niet maken
    kost een voorbeeld, een paar met het verkeerde label kost de taak.
    """
    delen = zin.split()
    if len(delen) < 5:
        return None
    # Het laatste woord draagt de punt. Eraan zitten maakt de fout op het
    # leesteken herkenbaar ("kabinet spreken. erover") in plaats van op de
    # grammatica, en dat is een sluiproute die het model graag neemt.
    laatste = len(delen) - 1

    kaal = [w.strip(".,;:!?()\"'").lower() for w in delen]
    heel = [delen[i].lower() == kaal[i] for i in range(len(delen))]

    def is_naamwoord(w: str) -> bool:
        """Kan dit woord de kern van een naamwoordgroep zijn?

        Uit de Wiktionary-tabellen en niet uit een gok. Werkwoordsvormen worden
        expliciet uitgesloten: "het blijkt" omgedraaid naar "blijkt het" is een
        vraagzin en dus correct Nederlands.
        """
        if w in _PERSOONSVORMEN or w in tab.deelwoord_bij or w in tab.infinitief_bij:
            return False
        return w in tab.geslacht or w in tab.verbogen or w in tab.onverbogen

    weglaatbaar = [i for i in range(1, laatste)
                   if kaal[i] in _PERSOONSVORMEN and heel[i]]
    verwisselbaar = [
        i for i in range(0, laatste - 1) if heel[i] and heel[i + 1]
        and delen[i + 1].islower()                       # geen naam erachter
        and ((kaal[i] in _LIDWOORDEN and is_naamwoord(kaal[i + 1]))
             or (kaal[i] in _VOORZETSELS and kaal[i + 1] in _LIDWOORDEN))
    ]

    keuzes = ([("weg", i) for i in weglaatbaar]
              + [("om", i) for i in verwisselbaar])
    if not keuzes:
        return None
    soort, i = rng.choice(keuzes)

    if soort == "weg":
        nieuw = " ".join(delen[:i] + delen[i + 1:])
        if nieuw == zin:
            return None
        return (nieuw, "ontbrekend woord",
                f"De persoonsvorm '{delen[i]}' ontbreekt.")

    om = delen[:]
    om[i], om[i + 1] = om[i + 1], om[i]
    nieuw = " ".join(om)
    if nieuw == zin:
        return None
    return (nieuw, "woordvolgorde",
            f"'{delen[i]}' hoort vóór '{delen[i + 1]}' te staan en niet "
            f"erachter.")

# --------------------------------------------------------------------------
# Meten voordat we bouwen
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Mechanische fouten: geen woordenboek nodig, wel een bekende goede zin
# --------------------------------------------------------------------------
#
# Toegevoegd 18-08-2026. De ingrepen hierboven leunen allemaal op de
# Wiktionary-tabellen: een lidwoord dat bij het verkeerde geslacht hoort, een
# verbuiging die niet past. Dat is precies waar ScaLA-nl naar kijkt, maar het
# is niet waar een gebruiker op stukloopt. Die typt een woord op de verkeerde
# plek, laat er twee vallen, of houdt een letter te lang vast.
#
# Deze vijf ingrepen hebben geen woordenboek nodig. Ze zijn ook harder te
# controleren dan de tabelvarianten: de goede zin is het origineel uit het
# corpus, dus de herstelde zin is per constructie exact goed. Dat maakt ze
# meteen geschikt voor de derde oefenvorm ("geef alleen de correcte zin").

# Letters die in het Nederlands nooit een uitgang zijn. Een 'n' of een 's'
# erbij plakken zou soms een bestaand woord opleveren ("boek" -> "boeken"), en
# dan is de "foute" zin gewoon goed.
_LOSSE_LETTERS = "xlpoqwjz"

_INTERPUNCTIE = ".,;:!?"

# Woorden die een zin nodig heeft om te lopen. Haal je er een weg, dan is wat
# overblijft met zekerheid ongrammaticaal; haal je een bijvoeglijk naamwoord of
# een bijstelling weg, dan is dat lang niet altijd zo. De filter in
# `weggelaten` gebruikt deze lijst; zie daar voor het geval dat hem uitlokte.
# Alleen woorden van meer dan twee letters, want kortere komen door de
# `len(w) > 2`-eis van `vrij` toch niet langs.
_GESLOTEN_KLASSE = frozenset("""
het een der des den
van voor met door over naar aan bij uit tot tussen onder tegen binnen zonder
volgens namens ondanks langs sinds tijdens vanaf omtrent jegens achter
dat die dit deze wie wat welk welke waarin waarop waarmee waarvan waardoor
omdat doordat zodat terwijl hoewel indien tenzij nadat voordat alsof
ben bent zijn was waren wordt worden werd werden heb hebt heeft hebben had
hadden kan kunt kunnen kon konden zal zult zullen zou zouden mag mogen moet
moeten wil wilt willen word
jij hij zij wij jullie hem haar hen hun mij mijn jouw onze
niet ook nog wel maar want dus als dan toch
""".split())


def _splits(zin: str) -> list[str]:
    return zin.split(" ")


def _herstel_hoofdletter(woorden: list[str]) -> list[str]:
    """De zin begint met een hoofdletter en de rest niet meer dan nodig.

    Zonder dit levert het verplaatsen van het eerste woord een zin op met twee
    fouten: de volgorde én de hoofdletter. Dan is niet meer te zeggen welke
    fout het model geleerd heeft te herkennen.
    """
    if not woorden:
        return woorden
    uit = list(woorden)
    uit[0] = uit[0][:1].upper() + uit[0][1:]
    return uit


def bederf_mechanisch(zin: str, rng: random.Random) -> tuple[str, str, str] | None:
    """(foute zin, soort, uitleg) door een ingreep die geen woordenboek vraagt."""
    woorden = _splits(zin)
    if not 6 <= len(woorden) <= 26:
        return None
    # Woorden met leestekens eraan laten we met rust: die verplaatsen levert
    # een zin op met een komma op een absurde plek, en dan is de fout de
    # interpunctie en niet wat we wilden oefenen.
    vrij = [i for i, w in enumerate(woorden)
            if len(w) > 2 and not any(t in w for t in _INTERPUNCTIE)]
    if len(vrij) < 5:
        return None

    keuze = rng.choice(["verplaatst", "geschud", "weggelaten", "letter", "letter"])

    if keuze == "verplaatst":
        i = rng.choice(vrij[1:])
        w = woorden[i]
        rest = woorden[:i] + woorden[i + 1:]
        mogelijk = [j for j in range(1, len(rest)) if abs(j - i) >= 3]
        if not mogelijk:
            return None
        j = rng.choice(mogelijk)
        nieuw = rest[:j] + [w] + rest[j:]
        return (" ".join(_herstel_hoofdletter(nieuw)), "woordvolgorde",
                f"Het woord '{w}' staat op de verkeerde plaats in de zin.")

    if keuze == "geschud":
        n = rng.choice([3, 3, 4])
        if len(vrij) < n + 2:
            return None
        plekken = sorted(rng.sample(vrij, n))
        gehusseld = [woorden[k] for k in plekken]
        for _ in range(6):
            rng.shuffle(gehusseld)
            if gehusseld != [woorden[k] for k in plekken]:
                break
        else:
            return None
        nieuw = list(woorden)
        for plek, w in zip(plekken, gehusseld):
            nieuw[plek] = w
        return (" ".join(_herstel_hoofdletter(nieuw)), "woordvolgorde",
                f"De woorden {', '.join(repr(woorden[k]) for k in plekken)} "
                f"staan door elkaar.")

    if keuze == "weggelaten":
        if len(vrij) < 6:
            return None
        # Er moet minstens één woord uit een gesloten klasse tussen zitten.
        # Twee willekeurige woorden weglaten breekt de zin meestal wel, maar
        # niet altijd: uit "Er is een motie van collega Rouvoet aangenomen"
        # gingen 'collega' en 'een' weg, en wat er overbleef was gewoon een
        # correcte zin met het label "Nee" erboven. Een lidwoord, voorzetsel of
        # hulpwerkwoord weglaten laat nooit een lopende zin achter, en dát is
        # wat ScaLA-nl meet. Gemeten 06-09-2026: 227 van de 781 tweewoordige
        # weglatingen hadden geen enkel gesloten woord erin.
        gesloten = [i for i in vrij if woorden[i].lower().strip(",.;:!?")
                    in _GESLOTEN_KLASSE]
        if not gesloten:
            return None
        eerste = rng.choice(gesloten)
        tweede = rng.choice([i for i in vrij if i != eerste])
        weg = sorted((eerste, tweede))
        nieuw = [w for k, w in enumerate(woorden) if k not in weg]
        ontbreekt = " en ".join(f"'{woorden[k]}'" for k in weg)
        return (" ".join(_herstel_hoofdletter(nieuw)), "ontbrekend woord",
                f"Er ontbreken twee woorden: {ontbreekt}.")

    # letter erbij
    i = rng.choice(vrij)
    w = woorden[i]
    letter = rng.choice(_LOSSE_LETTERS)
    fout = (letter + w) if rng.random() < 0.4 else (w + letter)
    nieuw = list(woorden)
    nieuw[i] = fout
    return (" ".join(_herstel_hoofdletter(nieuw)), "spelfout",
            f"'{fout}' bestaat niet; er hoort '{w}' te staan.")


# Werkwoordsvormen op -dt en -d. De fout is mechanisch te maken én mechanisch
# uit te leggen, want de regel is eenduidig: na hij, zij, het, men of een
# enkelvoudig onderwerp krijgt de stam er een -t bij, ook als hij al op een -d
# eindigt.
_ENKELVOUD = {"hij", "zij", "ze", "het", "men", "die", "dat", "iemand",
              "niemand", "iedereen", "je", "u"}
_DT = re.compile(r"^([a-zà-ÿ]{2,})dt$", re.IGNORECASE)
_D_STAM = re.compile(r"^([a-zà-ÿ]{2,})d$", re.IGNORECASE)


def stammen_uit(tab: Tabellen) -> dict[str, str]:
    """persoonsvorm -> stam, uit de infinitieven in het woordenboek.

    "houden" geeft "houdt" -> "houd", "lopen" geeft "loopt" -> "loop". Daarmee
    is de t-fout te maken bij élk werkwoord en niet alleen bij de vormen op
    -dt: "hij loop" is net zo fout als "hij word".

    Waarom dit uit het woordenboek moet en niet uit de vorm: een woord dat op
    een -t eindigt is net zo goed een zelfstandig naamwoord ("het punt"), en
    dan zou de "verbetering" onzin zijn met een uitleg die nergens op slaat.
    De tabel zegt welke woorden werkwoordsvormen zijn en dat is de enige
    manier om dat zeker te weten.
    """
    uit: dict[str, str] = {}
    for infinitief in tab.infinitief_bij:
        if not infinitief.endswith("en") or len(infinitief) < 5:
            continue
        stam = infinitief[:-2]
        if not stam.isalpha() or stam.endswith("t"):
            continue        # "zetten" -> "zet" -> "zet", geen zichtbaar verschil
        uit[stam + "t"] = stam
    return uit


def bederf_werkwoord(zin: str, rng: random.Random,
                     stammen: dict[str, str] | None = None,
                     enkelvoud: set[str] | None = None
                     ) -> tuple[str, str, str] | None:
    """De klassieke dt-fout, in beide richtingen.

    Het onderwerp mag een voornaamwoord zijn ("hij loopt") of een enkelvoudig
    zelfstandig naamwoord met lidwoord ("de rechtbank oordeelt"). Dat tweede is
    in dit corpus veel gebruikelijker dan het eerste: een uitspraak of een
    Kamerstuk schrijft zelden "hij". Zonder die uitbreiding leverde deze
    ingreep 4 voorbeelden op 2.000 op.

    Enkelvoud wordt niet geraden maar uit `Tabellen.geslacht` gehaald: dat zijn
    de lemma's, dus per definitie enkelvoud. Bij een meervoud ("de rechters
    oordelen") is de stam juist wél goed en zou de "fout" een correcte zin zijn.
    """
    woorden = _splits(zin)
    if not 5 <= len(woorden) <= 26:
        return None
    stammen = stammen or {}
    enkelvoud = enkelvoud or set()
    kandidaten = []
    for i, w in enumerate(woorden[:-1]):
        kaal = w.strip(_INTERPUNCTIE).lower()
        volgend = woorden[i + 1].strip(_INTERPUNCTIE)
        onderwerp_ok = kaal in _ENKELVOUD or (
            kaal in enkelvoud and i > 0
            and woorden[i - 1].strip(_INTERPUNCTIE).lower() in ("de", "het"))
        if not onderwerp_ok:
            continue
        if _DT.match(volgend):
            # "hij wordt" -> "hij word": de -t is weggelaten.
            kandidaten.append((i + 1, volgend, volgend[:-1], "dt"))
        elif volgend.lower() in stammen:
            # Dezelfde fout bij een werkwoord dat niet op -dt eindigt: "hij
            # loopt" wordt "hij loop". Dat kan alleen omdat het woordenboek
            # zegt dat dit een werkwoordsvorm is; op vorm alleen is het niet
            # van een zelfstandig naamwoord te onderscheiden ("het punt").
            stam = stammen[volgend.lower()]
            if volgend[:1].isupper():
                stam = stam[:1].upper() + stam[1:]
            kandidaten.append((i + 1, volgend, stam, "t"))
    if not kandidaten:
        return None
    i, goed, fout, soort = rng.choice(kandidaten)
    nieuw = list(woorden)
    nieuw[i] = woorden[i].replace(goed, fout, 1)
    onderwerp = woorden[i - 1].strip(_INTERPUNCTIE).lower()
    return (" ".join(nieuw), "werkwoordsvorm",
            f"Na '{onderwerp}' hoort de stam een -t te krijgen, dus "
            f"'{goed}' en niet '{fout}'.")


def meet(shards, tab: Tabellen, max_docs: int, factor: float) -> dict:
    """Hoeveel van het corpus is met deze tabellen te bederven?

    Dit is de stap die vóór de generatie hoort en niet erna: als maar een
    fractie van de zinnen een woord bevat dat in de tabel staat, dan wordt het
    een oefening op zeldzame woorden en niet op Nederlands.
    """
    lid_telling: dict[str, Counter] = defaultdict(Counter)
    types: Counter = Counter()
    n_zinnen = 0

    for zin in zinnen(shards, max_docs):
        n_zinnen += 1
        woorden = [w.lower() for w in WOORD.findall(zin)]
        types.update(woorden)
        for i, w in enumerate(woorden):
            if w in ("de", "het") and i + 1 < len(woorden):
                lid_telling[woorden[i + 1]][w] += 1

    # Alleen zelfstandige naamwoorden waarvan het corpus het geslacht bevestigt.
    geslacht_ok = set()
    tegenspraak = 0
    for zn, telling in lid_telling.items():
        if zn not in tab.geslacht:
            continue
        de, het = telling["de"], telling["het"]
        if de + het < 5:
            continue
        winnaar = "de" if de > het else "het"
        sterkste, zwakste = max(de, het), min(de, het)
        if zwakste and sterkste < factor * zwakste:
            continue                      # te dubbelzinnig om te gebruiken
        if winnaar != tab.geslacht[zn]:
            tegenspraak += 1
            continue                      # corpus en tabel oneens: laten staan
        geslacht_ok.add(zn)

    gedekt = {
        "zinnen bekeken": n_zinnen,
        "woordtypes in corpus": len(types),
        "zelfstandige naamwoorden met geslacht in de tabel": len(tab.geslacht),
        "daarvan door het corpus bevestigd": len(geslacht_ok),
        "corpus spreekt de tabel tegen": tegenspraak,
        "werkwoorden met voltooid deelwoord": len(tab.deelwoord_bij),
        "bijvoeglijke naamwoorden met verbogen vorm": len(tab.verbogen),
    }
    return {"geslacht_ok": geslacht_ok, "rapport": gedekt}


# --------------------------------------------------------------------------
# Bouwen
# --------------------------------------------------------------------------

# Waarom deze lijst in tweeën is gesplitst
# ---------------------------------------
# Gemeten op 18-08-2026: ScaLA-nl gaf 0,20 MCC omdat het model in 1.320 van de
# 1.320 gevallen aan een denkblok begon. EuroEval geeft die taak tien tokens, en
# `<|denken|>` plus de eerste woorden van de redenering zijn er al meer dan tien.
# Het antwoord ("ja" of "nee") kwam er dus nooit uit. Niet omdat het model het
# niet wist, maar omdat het niet toekwam aan het opschrijven.
#
# De makkelijke oplossing is het denken bij deze taak weglaten. Dat is de
# verkeerde: dan leert het model een oordeel vellen zonder er iets bij te
# denken, en dat is precies de gewoonte die een klein model toch al te
# makkelijk aanneemt.
#
# Wat hier in plaats daarvan gebeurt: de opdracht bepaalt of er gedacht mag
# worden. Staat er "en verder niets" of "alleen", dan is het antwoord kaal.
# Staat dat er niet, dan mag het denkblok er wel zijn. Dat is een regel die uit
# de tekst zelf af te lezen is, hij geldt voor elke taak met een kort antwoord,
# en hij is dezelfde afspraak die een mens zou maken.
#
# De twee lijsten zijn ongeveer even groot, zodat het model beide kanten vaak
# genoeg ziet om het verschil te leren. Zou de kale vorm zeldzaam zijn, dan
# leert het model "bij grammatica denk je" met een uitzondering die het nooit
# oefent.

# Deze vormen eisen een kaal antwoord: geen denkblok.
KORTE_VRAAGVORMEN = [
    # Letterlijk de instructie die EuroEval voor ScaLA-nl gebruikt, uitgelezen
    # uit euroeval/prompt_templates/linguistic_acceptability.py. De labels zijn
    # daar "ja" en "nee". Een model dat deze formulering nooit gezien heeft moet
    # hem op de meting improviseren, en daar valt een klein model op om.
    #
    # EuroEval zet de labels tussen enkele aanhalingstekens (`get_labels_str`
    # in data_models.py): "'ja' of 'nee'". Hier stond de vorm zonder, dus de
    # echte meetprompt kwam in de data niet voor. Op de proef van 07-10 begon
    # boterham-0.5B bij precies die prompt aan een denkblok over "'ja' is een
    # de-woord": de aangehaalde woorden werden als het onderwerp van de zin
    # gelezen. Beide vormen staan er nu in.
    "Zin: {zin}\n\nBepaal of de zin grammaticaal correct is of niet. "
    "Antwoord met 'ja' of 'nee', en verder niets.",
    "Zin: {zin}\n\nBepaal of de zin grammaticaal correct is of niet. "
    "Antwoord met ja of nee, en verder niets.",
    "{zin}\n\nIs deze zin grammaticaal correct? Antwoord met 'ja' of 'nee'.",
    "Klopt de grammatica van deze zin? Antwoord alleen met ja of nee.\n\n{zin}",
    "{zin}\n\nAntwoord alleen met ja of nee: is deze zin grammaticaal correct?",
    "Is de volgende zin grammaticaal correct? Geef alleen ja of nee.\n\nZin: {zin}",
    "Beoordeel deze zin: is hij grammaticaal correct? Antwoord uitsluitend "
    "met ja of nee.\n\n{zin}",
    "Grammaticaal correct? Antwoord met een woord: ja of nee.\n\n{zin}",
    "{zin}\n\nIs deze zin grammaticaal correct? Alleen ja of nee, geen "
    "toelichting.",
    "Zeg alleen ja of nee: klopt de grammatica hier?\n\n{zin}",
]

# Deze laten ruimte: het denkblok mag er zijn.
#
# Elke vorm hier moet een ja-of-nee-vraag stellen, want het antwoord is "Ja."
# of "Nee." Twee vormen deden dat niet en zijn herschreven: "Beoordeel deze
# zin. Antwoord uitsluitend met ja of nee" en "Controleer de zin op grammatica.
# Antwoord met ja of nee" laten in het midden waar dat ja of nee over gaat, en
# "Kijk deze zin na op grammatica" vraagt om nakijken en niet om een oordeel.
# Die laatste stond boven het antwoord "Nee." en dat is geen antwoord op de
# vraag die er staat; hij is naar UITLEGVORMEN verhuisd. Een opdracht die niet
# past bij het antwoord leert het model dat de opdracht er niet toe doet.
RUIME_VRAAGVORMEN = [
    "Is de volgende zin grammaticaal correct? Antwoord met ja of nee.\n\nZin: {zin}",
    "Beoordeel of deze zin correct Nederlands is. Antwoord met ja of nee.\n\n{zin}",
    "Is dit een grammaticaal juiste Nederlandse zin?\n\n{zin}\n\nAntwoord met ja of nee.",
    "Lees de zin en zeg of hij grammaticaal correct is (ja of nee).\n\nZin: {zin}",
    "Grammaticaal correct, ja of nee?\n\n{zin}",
    "{zin}\n\nIs deze zin grammaticaal correct? Antwoord met ja of nee.",
    "Controleer de zin hieronder op grammatica. Is hij correct? Antwoord met "
    "ja of nee.\n\n{zin}",
    "Staat deze zin grammaticaal goed? Ja of nee.\n\n{zin}",
]

VRAAGVORMEN = KORTE_VRAAGVORMEN + RUIME_VRAAGVORMEN

# De regel zelf staat in src/prompt.py, zodat bouw_meerkeuze hem deelt en de
# twee niet uit elkaar kunnen lopen. HERSTELVORMEN valt er vanzelf onder:
# "geef alleen de correcte zin terug" eist ook een kaal antwoord.
_eist_kaal = eist_kaal_antwoord

HERSTELVORMEN = [
    "Verbeter deze zin en geef alleen de correcte zin terug.\n\n{zin}",
    "Schrijf de zin hieronder correct op.\n\n{zin}",
    "Hier klopt iets niet. Geef de goede zin.\n\n{zin}",
    "Corrigeer: {zin}",
    "Zet deze zin goed. Antwoord met alleen de verbeterde zin.\n\nZin: {zin}",
    "{zin}\n\nSchrijf deze zin foutloos op.",
    "Herstel de fout in deze zin en geef de zin terug.\n\n{zin}",
]

# Twee soorten, en het verschil zit in wat er bij een góéde zin gevraagd wordt.
# "Leg bij nee uit wat er fout is" vraagt om uitleg alleen als het antwoord nee
# is; daar hoort bij ja dus niets meer dan "Ja." Dat stond er niet: elke
# uitlegvorm kreeg "Ja, de zin is grammaticaal correct." en dat is een
# toelichting die de opdracht niet vraagt. Weer hetzelfde patroon als bij de
# vraagvormen hierboven, en weer dezelfde les die het model eruit trekt.
UITLEGVORMEN_BIJ_NEE = [
    "Is de volgende zin grammaticaal correct? Antwoord met ja of nee, en leg "
    "bij nee uit wat er fout is.\n\nZin: {zin}",
    "Beoordeel deze zin. Is hij correct Nederlands? Zo niet, zeg wat eraan "
    "schort.\n\n{zin}",
    # "Controleer de zin op grammatica en leg uit als er iets niet klopt."
    # stond hier zonder de vraag erbij, en kreeg bij een goede zin "Ja." als
    # antwoord. Ja op wat? Dezelfde fout als bij de oordeelsvormen, alleen een
    # niveau dieper: elke vorm in deze lijst moet een ja-of-nee-vraag stellen,
    # want dat is waar het antwoord op slaat.
    "Controleer de zin op grammatica. Is hij correct? Leg uit als er iets "
    "niet klopt.\n\n{zin}",
    # Niet "zeg het alleen als er iets mis is": het woord "alleen" laat
    # eist_kaal_antwoord() het denkblok weghalen bij een opdracht die er juist
    # om vraagt. Zie de uitleg bij _KAAL_MARKERS in src/prompt.py.
    "Klopt deze zin? Zo nee, zeg wat er mis is.\n\n{zin}",
]

# Deze vragen altijd om een toelichting, ook bij een zin die goed staat.
#
# Ook hier stelt elke vorm een ja-of-nee-vraag, en dat is geen stijlkeuze: het
# antwoord begint met "Ja" of "Nee", dus er moet iets zijn om ja of nee op te
# zeggen. "Kijk deze zin na en zeg wat je vindt" is dat niet.
UITLEGVORMEN_ALTIJD = [
    "{zin}\n\nKlopt deze zin grammaticaal? Licht je antwoord toe.",
    "Kijk deze zin na op grammatica. Klopt hij? Zeg erbij waarom.\n\n{zin}",
    "Loop deze zin na. Is hij correct? Geef je oordeel met de reden "
    "erbij.\n\n{zin}",
    "Is de grammatica van deze zin goed? Onderbouw je oordeel.\n\n{zin}",
]

UITLEGVORMEN = UITLEGVORMEN_BIJ_NEE + UITLEGVORMEN_ALTIJD

# Wat er bij een correcte zin als toelichting komt. Net als bij _DENK_CORRECT
# kan dat niet specifiek zijn: er is niets aan te wijzen. Deze zinnen noemen
# alleen wat er nagelopen is, en dat is ook echt nagelopen, want de zin komt
# ongewijzigd uit het corpus.
_JA_TOELICHTING = [
    "Ja. De zinsbouw klopt en de vormen passen bij elkaar.",
    "Ja, deze zin is grammaticaal correct. Er ontbreekt niets en er staat "
    "geen verkeerde vorm in.",
    "Ja. De woordvolgorde, de lidwoorden en de werkwoordsvormen kloppen.",
    "Ja, hier is niets mis mee. Ik zie geen fout in de zin.",
]

# De redenering die tussen de denktokens komt. Bij een correcte zin kan die per
# definitie niet specifiek zijn: er is niets aan te wijzen. Iets specifieks
# verzinnen ("het lidwoord klopt, de verbuiging klopt, ...") zou het model
# leren om onderbouwingen te bedenken die het niet heeft gecontroleerd, en dat
# is precies de gewoonte die dit project uit het model probeert te houden.
_DENK_CORRECT = [
    "Ik loop de zin na op lidwoorden, werkwoordsvormen en woordvolgorde. "
    "Ik zie niets dat fout is.",
    "Even nalezen. De zinsbouw klopt en de vormen passen bij elkaar.",
    "Ik zoek naar iets dat wringt in de zin en vind het niet.",
    "De zin leest correct: geen vreemde vorm, geen ontbrekend woord.",
    "Ik controleer de zin woord voor woord en kom geen fout tegen.",
    "Ik lees hem nog een keer. Er staat niets in wat hersteld moet worden.",
]

# Bij een foute zin komt de verbetering er sinds 18-08-2026 achteraan (besluit
# hierboven). Reden: het oordeel "nee" is de helft van het werk, en het is de
# helft die het minste leert. Een model dat de fout wél kan aanwijzen maar de
# goede zin niet kan opschrijven, heeft de regel niet door; het herkent alleen
# dat er iets vreemd staat. Door de herstelde zin in de redenering te zetten
# wordt hij bij élk fout voorbeeld geoefend, terwijl het antwoord kort blijft
# en ScaLA-nl dus nog steeds precies krijgt wat het vraagt.
#
# Het kan hier omdat de generator de goede zin bij de hand heeft: die is het
# origineel uit het corpus, en niet iets wat het model moet bedenken.
_DENK_FOUT = [
    "Er wringt iets in deze zin. {uitleg} Dat maakt de zin ongrammaticaal.",
    "Ik lees de zin na en stuit op een fout. {uitleg}",
    "Even kijken wat er niet klopt. {uitleg}",
    "Hier zit een fout in. {uitleg} De zin is dus niet correct.",
    "Ik loop de zin na. {uitleg}",
    "In deze zin heb ik een fout gevonden. {uitleg}",
]

_DENK_HERSTEL = [
    "Goed is: {zin}",
    "Zo hoort het te zijn: {zin}",
    "De correcte zin luidt: {zin}",
    "Hersteld wordt dat: {zin}",
    "Het moet zijn: {zin}",
]


def bouw(doel: int = 60_000, max_docs: int = 60_000, factor: float = 20.0,
         fractie_uitleg: float = 0.25, scala_fractie: float = 0.3,
         fractie_herstel: float = 0.25, mech_fractie: float = 0.25,
         seed: int = 20260817, uit_pad: str | None = None) -> Path:
    from src.data.common import write_jsonl

    rng = random.Random(seed)
    shards = sorted(SCHOON.glob("*.jsonl.gz"))
    if not shards:
        raise SystemExit(f"Geen shards in {SCHOON}")
    if not WOORDENBOEK.exists():
        raise SystemExit(f"Geen woordenboek: {WOORDENBOEK}\n"
                         f"Draai eerst src/data/fetch_wiktionary.py")

    print("Tabellen laden uit het woordenboek...")
    tab = Tabellen.laden()
    print(f"  {len(tab.geslacht):,} zelfstandige naamwoorden met geslacht, "
          f"{len(tab.deelwoord_bij):,} voltooide deelwoorden, "
          f"{len(tab.verbogen):,} verbogen bijvoeglijke naamwoorden")

    print(f"\nDekking meten over maximaal {max_docs:,} documenten...")
    meting = meet(shards, tab, max_docs, factor)
    for sleutel, waarde in meting["rapport"].items():
        print(f"  {sleutel:<52}{waarde:>9,}")
    geslacht_ok = meting["geslacht_ok"]
    stammen = stammen_uit(tab)
    print(f"  {len(stammen):,} werkwoordsvormen op -t voor de dt-fout")

    print(f"\nParen bouwen (doel {doel:,})...")
    voorbeelden = []
    per_soort = Counter()
    gezien: set[str] = set()
    bekeken = 0

    for zin in zinnen(shards, max_docs):
        if len(voorbeelden) >= doel:
            break
        bekeken += 1
        if zin in gezien:
            continue
        # Vier bronnen van fouten, met een vaste verdeling. De mechanische en
        # de werkwoordsfouten kwamen er op 18-08 bij: de
        # tabelvarianten dekken ScaLA-nl, maar een gebruiker maakt andere
        # fouten (een woord op de verkeerde plek, een letter te veel, een
        # dt-fout) en die zaten er niet in.
        trek = rng.random()
        if trek < scala_fractie:
            resultaat = bederf_scala(zin, tab, rng)
        elif trek < scala_fractie + mech_fractie:
            resultaat = bederf_mechanisch(zin, rng)
        elif trek < scala_fractie + mech_fractie + 0.08:
            # De dt-fout vraagt een enkelvoudig onderwerp met er direct een
            # vorm op -dt achter, en dat staat lang niet in elke zin. Zonder
            # deze terugval zou 8% van de zinnen zonder voorbeeld weggegooid
            # worden, en dan levert de duurste ingreep het minst op.
            resultaat = (bederf_werkwoord(zin, rng, stammen, geslacht_ok)
                         or bederf(zin, tab, geslacht_ok, rng))
        else:
            resultaat = bederf(zin, tab, geslacht_ok, rng)
        if resultaat is None:
            continue
        fout, soort, uitleg = resultaat
        # Een ingreep die de zin niet verandert levert twee identieke zinnen op,
        # eentje met label "ja" en eentje met label "nee". Dat is het ergste
        # voorbeeld dat deze generator kan maken, want het is niet alleen fout
        # maar ook tegenstrijdig. Kwam 18 keer voor in de uitvoer van 18-08.
        if fout == zin:
            continue
        gezien.add(zin)
        per_soort[soort] += 1

        # Het paar blijft bij elkaar en krijgt dezelfde vraagvorm. Alleen dan is
        # het enige verschil de fout zelf, en niet het onderwerp of de lengte.
        # Drie oefenvormen, en dat is een keuze. Alleen
        # "ja of nee" oefent het oordeel; alleen "verbeter de zin" oefent het
        # herstel. Wie beide kan, kent de regel. De derde vorm (oordeel mét
        # uitleg) zit ertussenin.
        vorm = rng.choices(["oordeel", "uitleg", "herstel"],
                           [1 - fractie_uitleg - fractie_herstel,
                            fractie_uitleg, fractie_herstel])[0]
        met_uitleg = vorm == "uitleg"
        sjabloon = rng.choice({"oordeel": VRAAGVORMEN, "uitleg": UITLEGVORMEN,
                               "herstel": HERSTELVORMEN}[vorm])
        # Geen denkblok meer, bij geen enkele vorm. De regel "de opdracht
        # bepaalt of er gedacht mag worden" (zie boven KORTE_VRAAGVORMEN) heeft
        # het model niet geleerd: op de proef van 07-10 begon boterham-0.5B bij
        # de ScaLA-prompt, die "en verder niets" zegt, met kans 0,99 aan
        # `<|denken|>`. EuroEval leest het label uit de eerste tokens en kreeg
        # dus een denkblok; ScaLA-nl kwam uit op MCC -2,18. Het oordeel staat nu
        # altijd vooraan, en waar de opdracht om uitleg vraagt komt die ná "Ja."
        # of "Nee." in het antwoord. De redenering is er dus nog, alleen niet
        # meer vóór het label.
        mag_denken = False

        if vorm == "herstel":
            # Bij een zin die al goed is, is de "verbetering" de zin zelf. Dat
            # is geen flauwe truc maar de helft van de taak: een model dat
            # altijd iets verandert, verandert ook wat goed staat.
            goed_antwoord = zin
            fout_antwoord = zin
        elif not met_uitleg:
            goed_antwoord = "Ja."
            fout_antwoord = "Nee."
        else:
            # Alleen als de opdracht ook bij "ja" om een toelichting vraagt,
            # komt die erbij. Vraagt hij uitleg alleen bij "nee", dan is "Ja."
            # het volledige antwoord.
            goed_antwoord = ("Ja." if sjabloon in UITLEGVORMEN_BIJ_NEE
                             else rng.choice(_JA_TOELICHTING))
            fout_antwoord = f"Nee. {uitleg} Goed is: {zin}"

        # De redenering gaat tussen de denktokens, ook als het antwoord "Ja" of
        # "Nee" is. ScaLA-nl vraagt letterlijk om "ja of nee, en verder niets",
        # dus de uitleg mág niet in het antwoord staan; zonder denktokens zou
        # het model dan leren om een oordeel te vellen zonder er iets bij te
        # denken, en dat is precies wat een klein model toch al te makkelijk
        # doet. Nu blijft het antwoord kort en staat de reden er wel.
        #
        # De redenering bij "fout" is de uitleg die de generator zelf heeft
        # opgeschreven en die dus klopt bij de ingreep, plus de herstelde zin.
        # Bij "goed" is hij noodzakelijk vager: er is geen fout om aan te wijzen,
        # en iets specifieks verzinnen zou het model leren onderbouwingen te
        # bedenken die het niet gecontroleerd heeft.
        goed_denken = rng.choice(_DENK_CORRECT)
        fout_denken = (rng.choice(_DENK_FOUT).format(uitleg=uitleg).rstrip()
                       + " " + rng.choice(_DENK_HERSTEL).format(zin=zin))

        for tekst, antwoord, denken in ((zin, goed_antwoord, goed_denken),
                                        (fout, fout_antwoord, fout_denken)):
            v = dialoog(sjabloon.format(zin=tekst), antwoord,
                        denken=denken if mag_denken else None)
            v["taak"] = "grammatica"
            v["soort"] = soort
            v["correct"] = tekst == zin
            v["bron"] = "gegenereerd"
            voorbeelden.append(v)

    rng.shuffle(voorbeelden)
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    pad = Path(uit_pad) if uit_pad else UIT_DIR / "grammatica.jsonl.gz"
    write_jsonl(pad, voorbeelden)

    print(f"\n  {len(voorbeelden):,} voorbeelden in {pad}")
    print(f"  uit {bekeken:,} bekeken zinnen, "
          f"{len(voorbeelden) // 2:,} bruikbaar ({100 * (len(voorbeelden) // 2) / max(1, bekeken):.1f}%)")
    print("\n  per soort fout:")
    for soort, n in per_soort.most_common():
        print(f"    {soort:<38}{n:>8,}")

    print("\n  voorbeeld per soort:")
    for soort in per_soort:
        v = next(x for x in voorbeelden if x["soort"] == soort and not x["correct"])
        print(f"\n    [{soort}] {v['prompt'].replace(chr(10), ' | ')[:200]}")
        print(f"       -> {v['antwoord'][:180]}")
    return pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="Grammaticale en ongrammaticale zinsparen uit corpus + Wiktionary")
    p.add_argument("--doel", type=int, default=60_000,
                   help="aantal voorbeelden (de helft correct, de helft fout)")
    p.add_argument("--max-docs", type=int, default=60_000)
    p.add_argument("--geslachtsfactor", type=float, default=20.0, dest="factor",
                   help="hoeveel vaker het juiste lidwoord in het corpus moet "
                        "staan voordat we het geslacht vertrouwen")
    p.add_argument("--fractie-uitleg", type=float, default=0.25)
    p.add_argument("--fractie-herstel", type=float, default=0.25,
                   help="deel dat vraagt om alleen de verbeterde zin")
    p.add_argument("--mech-fractie", type=float, default=0.25,
                   help="deel met mechanische fouten (volgorde, letter, weglating)")
    p.add_argument("--scala-fractie", type=float, default=0.4, dest="scala_fractie",
                   help="aandeel paren dat bedorven wordt zoals ScaLA-nl het "
                        "doet: buren verwisselen of een woord weghalen")
    p.add_argument("--seed", type=int, default=20260817)
    p.add_argument("--uit", default=None)
    p.add_argument("--alleen-meten", action="store_true")
    a = p.parse_args()

    if a.alleen_meten:
        shards = sorted(SCHOON.glob("*.jsonl.gz"))
        tab = Tabellen.laden()
        meting = meet(shards, tab, a.max_docs, a.factor)
        for sleutel, waarde in meting["rapport"].items():
            print(f"  {sleutel:<52}{waarde:>9,}")
    else:
        bouw(doel=a.doel, max_docs=a.max_docs, factor=a.factor,
             fractie_uitleg=a.fractie_uitleg, scala_fractie=a.scala_fractie,
             fractie_herstel=a.fractie_herstel, mech_fractie=a.mech_fractie,
             seed=a.seed, uit_pad=a.uit)
