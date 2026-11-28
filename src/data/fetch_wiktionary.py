"""Bouwt een Nederlands-Nederlands woordenboek uit de nl.wiktionary-dump.

Waarom dit meer is dan een woordenlijst
---------------------------------------
Nederlandse Wiktionary heeft 1.051.610 pagina's, en het grootste deel daarvan
beschrijft woorden uit andere talen. Wat we hier uithalen is alleen de
Nederlandse sectie (`{{=nld=}}`), en die bevat per lemma:

  definities        genummerd, met een domeinlabel als "(voeding)" ervoor
  voorbeeldzinnen   door de redactie geschreven, één per betekenis
  verbuigingen      meervoud en verkleinwoord bij zelfstandige naamwoorden,
                    verleden tijd en voltooid deelwoord bij werkwoorden,
                    vergrotende en overtreffende trap bij bijvoeglijke naamwoorden
  synoniemen        en antoniemen, hyperoniemen, verwante woorden
  uitdrukkingen     `{{expr|zegswijze|betekenis}}`, dus mét de betekenis erbij

Die laatste is bijzonder. "Een goede boterham verdienen: geld verdienen" is een
paar dat je nergens anders gratis krijgt, en idioom is precies waar een klein
model op stukloopt omdat het letterlijk gaat vertalen.

Waar het wel en niet voor helpt
-------------------------------
Niet overschatten: dit is geen lopende tekst en het gaat geen samenvattingstaak
verbeteren. Wat het wél is:

  - de morfologie van het Nederlands, expliciet en machineleesbaar. Daar zijn
    later grammatica-oefeningen uit te genereren op dezelfde manier als de
    sommen: verifieerbaar, want de juiste vorm staat erbij.
  - betekenisvragen ("Wat betekent X?") met een kort, controleerbaar antwoord.
  - een lijst van honderdduizenden Nederlandse lemma's. Dat is het materiaal
    voor onthouding buiten context: vragen over woorden die in het
    corpus niet voorkomen.

De citaten blijven er standaard uit
-----------------------------------
Naast de eigen voorbeeldzinnen staan er `{{citeer|boek|...|citaat=...}}`-blokken
in: letterlijke zinnen uit uitgegeven romans, met auteur, titel en isbn erbij.
Dat is prachtig hedendaags Nederlands en het is een citaat uit werk van een
ander. Wiktionary publiceert het onder CC BY-SA en het valt onder het citaatrecht
(art. 15a Aw), maar wij verspreiden een dataset en dan is "waarschijnlijk mag
het" niet genoeg. Ze gaan daarom mét hun bronvermelding in de meta en niet in de
tekst, tenzij je `--met-citaten` meegeeft.

De dump
-------
`nlwiktionary-latest-pages-articles.xml.bz2`, ongeveer 147 MB, staat op
dumps.wikimedia.org. Streamend gelezen, dus hij hoeft niet uitgepakt te worden.
"""

from __future__ import annotations

import bz2
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import CORPUS_DIR, Document, Progress, write_jsonl  # noqa: E402
from src.wakker import blijf_wakker  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DUMP = ROOT / "data" / "raw" / "nlwiktionary-latest-pages-articles.xml.bz2"
DUMP_URL = ("https://dumps.wikimedia.org/nlwiktionary/latest/"
            "nlwiktionary-latest-pages-articles.xml.bz2")
LICENTIE = "cc-by-sa-4.0"

# De codes die Wiktionary voor woordsoorten gebruikt, met de naam die een
# Nederlander ervoor zou gebruiken. Wat hier niet in staat wordt overgeslagen.
WOORDSOORTEN = {
    "noun": "zelfstandig naamwoord",
    "verb": "werkwoord",
    "adjc": "bijvoeglijk naamwoord",
    "adverb": "bijwoord",
    "prep": "voorzetsel",
    "pronom": "voornaamwoord",
    "num": "telwoord",
    "conj": "voegwoord",
    "interj": "tussenwerpsel",
    "prov": "spreekwoord",
    "abbr": "afkorting",
    "name": "eigennaam",
    "phrase": "uitdrukking",
    "art": "lidwoord",
    "prefix": "voorvoegsel",
    "suffix": "achtervoegsel",
    "acron": "letterwoord",
    "onomatopoeia": "klanknabootsing",
}

# Secties met woorden die bij het lemma horen.
RELATIES = {
    "syn": "Synoniemen",
    "ant": "Antoniemen",
    "hypo": "Hyponiemen",
    "hyper": "Hyperoniemen",
    "drv": "Afgeleide woorden",
    "rel": "Verwante woorden",
}

# Sjablonen die structuur zijn en geen inhoud. Wat hier niet in staat en er
# uitziet als `{{woord|nld}}` wordt als domeinlabel gelezen: "(voeding)".
STRUCTUUR = {
    "pn", "sound", "audio", "ipa", "wikiw", "ipa-nl-standaard", "sijs", "ebank",
    "onw-r", "wnt-r", "erfwoord", "leenwoord", "samen", "afl", "q", "refs",
    "rel-top", "rel-bottom", "trans-top", "trans-mid", "trans-bottom", "trad",
    "wel-gb", "crr13", "intens", "l", "nlsterk7", "((", "))", "==", "fras",
    "citeer", "nl-adjc-form", "auxl", "erga", "inerg", "ergat", "trans", "refl",
}

_TAAL_KOP = re.compile(r"\{\{=([a-z]{2,3})=\}\}")
_WOORDSOORT_KOP = re.compile(r"\{\{-(" + "|".join(WOORDSOORTEN) + r")-\|?[^}]*\}\}")
_SECTIE_KOP = re.compile(r"\{\{-([a-z]+)-\}\}")


# --------------------------------------------------------------------------
# Wikitekst opschonen
# --------------------------------------------------------------------------

def sjablonen(tekst: str, naam: str) -> list[list[str]]:
    """Alle `{{naam|...}}` uit de tekst, als lijst van hun parameters.

    Met de hand geteld in plaats van met een regex, want sjablonen zitten in
    elkaar: `{{-nlnoun-|{{pn}}|[[{{pn}}men]]}}`. Een regex op `\\{\\{[^}]*\\}\\}`
    stopt bij de eerste binnenste sluitaccolade en levert onzin.
    """
    uit = []
    kop = "{{" + naam
    i = 0
    while True:
        i = tekst.find(kop, i)
        if i < 0:
            return uit
        j = i + 2
        diepte = 1
        while j < len(tekst) and diepte:
            if tekst.startswith("{{", j):
                diepte += 1
                j += 2
            elif tekst.startswith("}}", j):
                diepte -= 1
                j += 2
            else:
                j += 1
        binnen = tekst[i + 2:j - 2]
        # Splitsen op | maar niet binnen geneste sjablonen of links.
        delen, diep, huidig = [], 0, []
        for k, c in enumerate(binnen):
            if binnen.startswith("{{", k) or binnen.startswith("[[", k):
                diep += 1
            elif binnen.startswith("}}", k) or binnen.startswith("]]", k):
                diep = max(0, diep - 1)
            if c == "|" and diep == 0:
                delen.append("".join(huidig))
                huidig = []
            else:
                huidig.append(c)
        delen.append("".join(huidig))
        uit.append(delen[1:])
        i = j


_BENOEMD = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_\-]{0,20}\s*=")


def positioneel(params: list[str]) -> list[str]:
    """Alleen de parameters zonder naam, in volgorde.

    Nodig omdat een benoemde parameter alle posities erna opschuift:
    `{{expr|num=1|ja en amen zeggen|met alles akkoord gaan}}` gaf anders de
    zegswijze "num=1" en de betekenis "ja en amen zeggen". Gevonden op het
    lemma "ja", waar alle vijf de uitdrukkingen zo verschoven waren, en het
    viel alleen op omdat er "- n" in het artikel stond.
    """
    return [p for p in params if not _BENOEMD.match(p)]


def ontdoe(tekst: str, lemma: str) -> str:
    """Wikitekst naar leesbaar Nederlands."""
    t = tekst.replace("{{pn}}", lemma)
    # In een woordenboek staat de tilde voor het trefwoord: "zich ~ met" betekent
    # "zich bemoeien met". Een lezer weet dat; een model dat dit als
    # trainingsdata krijgt leert alleen dat er een golfje in Nederlandse zinnen
    # voorkomt. Dus invullen.
    t = re.sub(r"(?<![\w~])~(?![\w~])", lemma, t)
    t = re.sub(r"(?s)<ref[^>]*>.*?</ref>", "", t)
    t = re.sub(r"<ref[^>]*/>", "", t)
    t = re.sub(r"(?s)<!--.*?-->", "", t)
    # Wiktionary-redacteuren zetten er soms rauwe html in: <br/> tussen twee
    # betekenissen, <sub> in scheikundige formules. Dat hoort niet in een
    # woordenboekartikel en al helemaal niet in een antwoordoptie.
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"</?[a-zA-Z][^>]{0,40}>", "", t)

    # Domeinlabels blijven staan, de rest van de sjablonen verdwijnt. Herhalen
    # omdat sjablonen genest zijn en de binnenste eerst weg moeten.
    for _ in range(6):
        def vervang(m):
            binnen = m.group(1)
            naam = binnen.split("|")[0].strip().lower()
            if naam in STRUCTUUR or not naam:
                return ""
            if re.fullmatch(r"[a-zà-ÿ][a-zà-ÿ \-]{1,24}", naam) and \
                    binnen.split("|")[-1].strip() in ("nld", naam):
                return f"({naam}) "
            return ""
        nieuw = re.sub(r"\{\{([^{}]*)\}\}", vervang, t)
        if nieuw == t:
            break
        t = nieuw

    t = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", t)
    t = re.sub(r"\[\[([^\]]+)\]\]", r"\1", t)
    t = re.sub(r"'{2,5}", "", t)
    t = re.sub(r"^\s*[*:;]+\s*", "", t, flags=re.MULTILINE)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


# --------------------------------------------------------------------------
# Een lemma ontleden
# --------------------------------------------------------------------------

def nederlandse_sectie(wikitekst: str) -> str:
    """Alleen het stuk onder `{{=nld=}}`, tot de volgende taalkop."""
    m = _TAAL_KOP.search(wikitekst)
    while m:
        if m.group(1) == "nld":
            volgende = _TAAL_KOP.search(wikitekst, m.end())
            return wikitekst[m.end():volgende.start() if volgende else len(wikitekst)]
        m = _TAAL_KOP.search(wikitekst, m.end())
    return ""


def verbuigingen(sectie: str, lemma: str) -> dict[str, str]:
    """Meervoud, verkleinwoord, verleden tijd, trappen van vergelijking."""
    uit: dict[str, str] = {}

    for p in (positioneel(x) for x in sjablonen(sectie, "-nlnoun-")):
        namen = ["enkelvoud", "meervoud", "verkleinwoord", "verkleinwoord meervoud"]
        for naam, waarde in zip(namen, p):
            w = ontdoe(waarde, lemma)
            if w and w != "-":
                uit[naam] = w
        break

    for p in (positioneel(x) for x in sjablonen(sectie, "-nlstam-")):
        namen = ["infinitief", "verleden tijd", "voltooid deelwoord"]
        for naam, waarde in zip(namen, p):
            w = ontdoe(waarde, lemma)
            if w and w != "-":
                uit[naam] = w
        break

    for p in sjablonen(sectie, "adjcomp"):
        waarden = positioneel(p)
        namen = ["stellende trap", "verbogen vorm", "vergrotende trap",
                 "verbogen vergrotende trap", "overtreffende trap",
                 "verbogen overtreffende trap"]
        for naam, waarde in zip(namen, waarden):
            w = ontdoe(waarde, lemma)
            if w and w != "-":
                uit[naam] = w
        break

    for p in (positioneel(x) for x in sjablonen(sectie, "-l-")):
        geslacht = {"m": "de (mannelijk)", "f": "de (vrouwelijk)",
                    "fm": "de", "mf": "de", "n": "het",
                    "p": "meervoud"}.get((p[0] if p else "").strip())
        if geslacht:
            uit["lidwoord"] = geslacht
        break
    return uit


def betekenissen(blok: str, lemma: str, met_citaten: bool) -> list[dict]:
    """De genummerde definities uit een woordsoortblok, met voorbeelden erbij."""
    uit: list[dict] = []
    huidig: dict | None = None
    for regel in blok.split("\n"):
        kaal = regel.strip()
        if kaal.startswith("#") and not kaal.startswith(("#*", "#:")):
            tekst = ontdoe(kaal.lstrip("#").strip(), lemma)
            # Wiktionary heeft sjabloonpagina's waarin de definitieregels nog
            # letterlijk "eerste betekenisomschrijving" zeggen. Dat is geen
            # betekenis maar een gat dat niemand heeft ingevuld, en het stond
            # 274 keer als juist antwoord in de meerkeuzeset.
            if re.fullmatch(r"[\(\[]?\s*(eerste|tweede|derde|vierde|vijfde)\s+"
                            r"betekenisomschrijving\s*[\)\]]?\s*[.;:]?",
                            tekst.strip(), re.IGNORECASE):
                tekst = ""
            if tekst:
                huidig = {"definitie": tekst, "voorbeelden": [], "citaten": []}
                uit.append(huidig)
        elif huidig is not None and "{{bijv-" in kaal:
            for p in (positioneel(x) for x in sjablonen(kaal, "bijv-")):
                v = ontdoe(p[0] if p else "", lemma)
                if v:
                    huidig["voorbeelden"].append(v)
        elif huidig is not None and "{{citeer" in kaal:
            for p in sjablonen(kaal, "citeer"):
                velden = {}
                for deel in p:
                    if "=" in deel:
                        k, _, v = deel.partition("=")
                        velden[k.strip()] = v.strip()
                citaat = ontdoe(velden.get("citaat", ""), lemma)
                if citaat:
                    huidig["citaten"].append({
                        "citaat": citaat,
                        "auteur": velden.get("auteur", ""),
                        "titel": velden.get("titel", ""),
                        "jaar": velden.get("jaar", ""),
                    })
                    if met_citaten:
                        huidig["voorbeelden"].append(citaat)
    return uit


def uitdrukkingen(sectie: str, lemma: str) -> list[tuple[str, str]]:
    """`{{expr|zegswijze|betekenis}}`. Zonder betekenis heeft het geen waarde."""
    uit = []
    for p in (positioneel(x) for x in sjablonen(sectie, "expr")):
        if len(p) >= 2:
            zegswijze, betekenis = ontdoe(p[0], lemma), ontdoe(p[1], lemma)
            # Een zegswijze van één kort woord is een restant van een sjabloon
            # dat we niet goed hebben gelezen, geen uitdrukking.
            if len(zegswijze) >= 5 and len(betekenis) >= 4:
                uit.append((zegswijze, betekenis))
    return uit


def relaties(sectie: str, lemma: str) -> dict[str, list[str]]:
    """Synoniemen en de rest, per sectie."""
    uit: dict[str, list[str]] = {}
    koppen = list(_SECTIE_KOP.finditer(sectie))
    for i, m in enumerate(koppen):
        code = m.group(1)
        if code not in RELATIES:
            continue
        eind = koppen[i + 1].start() if i + 1 < len(koppen) else len(sectie)
        blok = sectie[m.end():eind]
        woorden = []
        for w in re.findall(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]", blok):
            w = w.split("#")[0].strip()
            if w and w != lemma and w not in woorden:
                woorden.append(w)
        if woorden:
            uit[RELATIES[code]] = woorden[:12]
    return uit


def ontleed(lemma: str, wikitekst: str, met_citaten: bool) -> dict | None:
    sectie = nederlandse_sectie(wikitekst)
    if not sectie:
        return None

    koppen = list(_WOORDSOORT_KOP.finditer(sectie))
    if not koppen:
        return None

    blokken = []
    for i, m in enumerate(koppen):
        eind = koppen[i + 1].start() if i + 1 < len(koppen) else len(sectie)
        # Alles vanaf de vertaalsectie hoort niet meer bij de definities.
        blok = sectie[m.end():eind]
        for stop in ("{{-trans-}}", "{{-preval-}}", "{{-writ-}}"):
            blok = blok.split(stop)[0]
        defs = betekenissen(blok, lemma, met_citaten)
        if defs:
            blokken.append({"woordsoort": WOORDSOORTEN[m.group(1)],
                            "betekenissen": defs})
    if not blokken:
        return None

    return {"lemma": lemma,
            "woordsoorten": blokken,
            "verbuigingen": verbuigingen(sectie, lemma),
            "uitdrukkingen": uitdrukkingen(sectie, lemma),
            "relaties": relaties(sectie, lemma)}


# --------------------------------------------------------------------------
# Renderen
# --------------------------------------------------------------------------

def naar_artikel(w: dict) -> str:
    """Het lemma als leesbaar woordenboekartikel."""
    regels = [w["lemma"]]

    verb = w["verbuigingen"]
    for blok in w["woordsoorten"]:
        kop = blok["woordsoort"]
        extra = []
        if kop == "zelfstandig naamwoord":
            if verb.get("lidwoord"):
                extra.append(verb["lidwoord"])
            if verb.get("meervoud"):
                extra.append(f"meervoud: {verb['meervoud']}")
            if verb.get("verkleinwoord"):
                extra.append(f"verkleinwoord: {verb['verkleinwoord']}")
        elif kop == "werkwoord":
            if verb.get("verleden tijd"):
                extra.append(f"verleden tijd: {verb['verleden tijd']}")
            if verb.get("voltooid deelwoord"):
                extra.append(f"voltooid deelwoord: {verb['voltooid deelwoord']}")
        elif kop == "bijvoeglijk naamwoord":
            if verb.get("vergrotende trap"):
                extra.append(f"vergrotende trap: {verb['vergrotende trap']}")
            if verb.get("overtreffende trap"):
                extra.append(f"overtreffende trap: {verb['overtreffende trap']}")
        regels.append("")
        regels.append(f"{kop}" + (f" ({'; '.join(extra)})" if extra else ""))

        for n, bet in enumerate(blok["betekenissen"], 1):
            regels.append(f"{n}. {bet['definitie']}")
            for v in bet["voorbeelden"][:2]:
                regels.append(f"   Voorbeeld: {v}")

    for naam, woorden in w["relaties"].items():
        regels.append("")
        regels.append(f"{naam}: {', '.join(woorden)}")

    if w["uitdrukkingen"]:
        regels.append("")
        regels.append("Uitdrukkingen:")
        for zegswijze, betekenis in w["uitdrukkingen"][:8]:
            regels.append(f"- {zegswijze}: {betekenis}")

    return "\n".join(regels).strip()


# --------------------------------------------------------------------------
# De dump doorlopen
# --------------------------------------------------------------------------

def _lokaal(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def haal_op(dump: Path | None = None, met_citaten: bool = False,
            min_betekenissen: int = 1, doel: int | None = None) -> Path:
    dump = Path(dump) if dump else DUMP
    if not dump.exists():
        raise SystemExit(
            f"Dump niet gevonden: {dump}\n"
            f"Haal hem op met:\n  curl -L -o {dump} {DUMP_URL}")

    uit_pad = CORPUS_DIR / "wiktionary.jsonl.gz"
    if uit_pad.exists():
        uit_pad.unlink()

    print(f"nl.wiktionary uit {dump.name} ({dump.stat().st_size / 1e6:.0f} MB)")
    print(f"  citaten uit uitgegeven werk: "
          f"{'in de tekst' if met_citaten else 'alleen in de meta'}")

    prog = Progress("wiktionary", every=3.0)
    buffer: list[Document] = []
    gezien = 0
    weg = Counter()
    per_woordsoort = Counter()
    met_uitdrukking = 0
    n = 0

    with bz2.open(dump, "rb") as fh:
        titel = None
        ns = None
        for gebeurtenis, el in ET.iterparse(fh, events=("end",)):
            tag = _lokaal(el.tag)
            if tag == "title":
                titel = el.text
            elif tag == "ns":
                ns = el.text
            elif tag == "text":
                gezien += 1
                if ns != "0" or not titel or not el.text:
                    weg["geen artikel"] += 1
                else:
                    w = ontleed(titel, el.text, met_citaten)
                    if w is None:
                        weg["geen Nederlandse sectie met definities"] += 1
                    elif sum(len(b["betekenissen"]) for b in w["woordsoorten"]) \
                            < min_betekenissen:
                        weg["te weinig betekenissen"] += 1
                    else:
                        tekst = naar_artikel(w)
                        citaten = [c for b in w["woordsoorten"]
                                   for bet in b["betekenissen"]
                                   for c in bet["citaten"]]
                        buffer.append(Document(
                            id=f"wiktionary:{titel}",
                            text=tekst,
                            source="wiktionary",
                            license=LICENTIE,
                            url=f"https://nl.wiktionary.org/wiki/"
                                f"{titel.replace(' ', '_')}",
                            meta={"lemma": titel,
                                  "woordsoorten": [b["woordsoort"]
                                                   for b in w["woordsoorten"]],
                                  "verbuigingen": w["verbuigingen"],
                                  "betekenissen": [
                                      {"woordsoort": b["woordsoort"],
                                       "definitie": bet["definitie"],
                                       "voorbeelden": bet["voorbeelden"]}
                                      for b in w["woordsoorten"]
                                      for bet in b["betekenissen"]],
                                  "uitdrukkingen": [
                                      {"zegswijze": z, "betekenis": b}
                                      for z, b in w["uitdrukkingen"]],
                                  "relaties": w["relaties"],
                                  "citaten": citaten},
                        ))
                        for b in w["woordsoorten"]:
                            per_woordsoort[b["woordsoort"]] += 1
                        if w["uitdrukkingen"]:
                            met_uitdrukking += 1
                        n += 1
                        prog.update(1, len(tekst.encode("utf-8")))
                        if len(buffer) >= 2000:
                            write_jsonl(uit_pad, buffer, append=True)
                            buffer.clear()
                titel = ns = None
                if doel and n >= doel:
                    el.clear()
                    break
            el.clear()

    if buffer:
        write_jsonl(uit_pad, buffer, append=True)
    prog.done()

    print(f"\n  {gezien:,} pagina's gelezen, {n:,} Nederlandse lemma's in {uit_pad}")
    print(f"  met minstens één uitdrukking: {met_uitdrukking:,}")
    print("\n  per woordsoort:")
    for soort, aantal in per_woordsoort.most_common():
        print(f"    {soort:<26}{aantal:>8,}")
    print(f"\n  overgeslagen ({sum(weg.values()):,}):")
    for reden, aantal in weg.most_common():
        print(f"    {reden:<40}{aantal:>8,}")
    return uit_pad


if __name__ == "__main__":
    import argparse
    blijf_wakker("boterham-wiktionary")
    p = argparse.ArgumentParser(
        description="Nederlands-Nederlands woordenboek uit nl.wiktionary")
    p.add_argument("--dump", default=None)
    p.add_argument("--met-citaten", action="store_true",
                   help="citaten uit uitgegeven boeken ook in de tekst zetten "
                        "(standaan staan ze alleen in de meta)")
    p.add_argument("--min-betekenissen", type=int, default=1)
    p.add_argument("--doel", type=int, default=None,
                   help="stop na dit aantal lemma's (om te proeven)")
    a = p.parse_args()
    haal_op(dump=a.dump, met_citaten=a.met_citaten,
            min_betekenissen=a.min_betekenissen, doel=a.doel)
