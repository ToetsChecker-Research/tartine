"""Verwijdert persoonsgegevens uit Nederlandse tekst.

Waarom dit meer moet zijn dan een e-mailregex: Rechtspraak.nl pseudonimiseert
alleen de *procespartijen* ("[verzoeker]", "[L]"). Advocaten, procureurs,
rechters, griffiers, deskundigen, notarissen en bedrijfsnamen blijven volledig
uitgeschreven staan, inclusief initialen. Dat zijn identificeerbare natuurlijke
personen, en een taalmodel dat ze memoriseert lekt ze later terug.

Elke vervanging gebruikt een placeholder die als los token overleeft, zodat het
model leert dat er *iets* stond zonder te leren wát.

Precisie boven volledigheid: liever een naam laten staan die geen naam is dan
half Nederland uit het corpus knippen. De regels hieronder zijn daarom
gebonden aan expliciete context (aanhef, functiebenaming, checksum).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# --------------------------------------------------------------------------
# Nummers met een checksum: die kunnen we met zekerheid herkennen.
# --------------------------------------------------------------------------

_BSN = re.compile(r"(?<!\d)(\d{9})(?!\d)")
_IBAN = re.compile(r"\b([A-Z]{2}\d{2}[ ]?(?:[A-Z0-9]{4}[ ]?){2,7}[A-Z0-9]{1,4})\b")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")


def _elfproef(digits: str) -> bool:
    """Officiele BSN-controle: som(9,8,...,2,-1 * cijfer) deelbaar door 11."""
    if len(digits) != 9 or digits == "000000000":
        return False
    weights = [9, 8, 7, 6, 5, 4, 3, 2, -1]
    return sum(int(d) * w for d, w in zip(digits, weights)) % 11 == 0


def _iban_geldig(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not (15 <= len(s) <= 34):
        return False
    rearranged = s[4:] + s[:4]
    try:
        num = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return False
    return int(num) % 97 == 1


def _luhn(raw: str) -> bool:
    digits = [int(c) for c in raw if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total, alt = 0, False
    for d in reversed(digits):
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


# --------------------------------------------------------------------------
# Patronen zonder checksum: strak houden om valse treffers te voorkomen.
# --------------------------------------------------------------------------

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Nederlandse telefoonnummers: +31.., 0031.., 06-........, 0xx-.......
_TELEFOON = re.compile(
    r"(?<![\w.])(?:\+31|0031)[\s-]?\(?0?\)?[\s-]?\d(?:[\s-]?\d){7,8}(?![\w])"
    r"|(?<![\w.])0[1-9]\d?[\s-]?\d{6,8}(?![\w])")

# Postcode: 1234 AB. Alleen met hoofdletters, dat is de officiele schrijfwijze.
#
# Waarom er een adrescontext bij moet, gemeten 05-09-2026 op 4.000 documenten
# per bron. De vorm "vier cijfers, spatie, twee hoofdletters" komt in gewone
# Nederlandse tekst veel vaker voor als iets anders dan als postcode:
#
#   bron           treffers   waarvan een adres
#   kamerstukken        106                   0    "post-2020 EU", "1-6-2008 AZ"
#   wikipedia            68                   4    "1994 US Open", "1811CA-Regional"
#   rechtspraak         536                 122    "1255 ZW", "R 1200 GS Adventure"
#   handelingen          13                   2    "Belastingplan 2002 II"
#
# Drie op de vier vervangingen wisten dus geen postcode maar een jaartal met
# een afkorting erachter. Het duurste geval stond in `wikifeiten.jsonl.gz`:
#
#   "Hij verruilde in september 2020 FC Groningen voor Brescia Calcio."
#   -> "Hij verruilde in september [POSTCODE] Groningen voor Brescia Calcio."
#
# Een model dat daarop traint leert dat jaartallen weggelakt worden. Sinds
# 05-09 moet er binnen veertig tekens ervoor een adres staan: "Postbus 950,",
# "Kerkstraat 14," of het woord postcode zelf. Dat is dezelfde afweging als
# boven in dit bestand staat: liever een postcode laten staan die in een
# briefadres van een rechtbank hoort dan elk jaartal in het corpus slopen.
_POSTCODE = re.compile(r"(?<![\w])([1-9]\d{3})\s?([A-Z]{2})(?![\w])")

# Wat er vlak voor een postcode moet staan wil het er een zijn. Het venster
# mag een regelovergang bevatten, want een adres wordt bijna altijd over twee
# regels afgedrukt: "Postbus 950" op de ene regel, "6040 AZ Roermond" op de
# volgende.
_ADRESCONTEXT = re.compile(
    r"(?:postbus|postcode|postadres|bezoekadres|correspondentieadres|"
    # Geen punt in het gat: "Postbus 20303, 2500 EH Den Haag. In 1994 US Open"
    # matchte anders op het woord Postbus dat twee zinnen eerder stond, en dan
    # is "1994 US" alsnog een postcode. Een zinseinde tussen het adreswoord en
    # de code betekent dat het adres al af is.
    r"antwoordnummer|p/a|p\.a\.)[^.]{0,25}$"
    r"|[A-ZÀ-Þ][a-zà-ÿ]+(?:straat|laan|weg|plein|kade|gracht|dijk|singel|hof|"
    r"pad|dreef|steeg|baan|park|boulevard)\s+\d{1,4}[-\s]?[a-zA-Z]?[,\s]{1,3}$",
    re.IGNORECASE)

# Kenteken: de Nederlandse sidecodes, met streepjes.
_KENTEKEN = re.compile(
    r"\b(?:[A-Z]{2}-\d{2}-\d{2}|\d{2}-[A-Z]{2}-\d{2}|\d{2}-\d{2}-[A-Z]{2}"
    r"|[A-Z]{2}-\d{2}-[A-Z]{2}|\d{2}-[A-Z]{2}-[A-Z]{2}|[A-Z]{2}-[A-Z]{2}-\d{2}"
    r"|\d{2}-[A-Z]{3}-\d|\d-[A-Z]{3}-\d{2}|[A-Z]{3}-\d{2}-[A-Z]|[A-Z]-\d{3}-[A-Z]{2})\b")

# Naam met initialen na een aanhef of beroepstitel. Dit is het patroon dat in
# rechtspraak-uitspraken massaal voorkomt: "mr. E.W.A. Krantz-Cornelis".
# (?i:...) en niet re.IGNORECASE op de hele regex: de achternaam zelf moet juist
# wel met een hoofdletter beginnen, anders wordt "de heer sprak" ook een naam.
# Zonder deze plaatselijke ongevoeligheid mist "De heer" aan het begin van een
# zin, en dat is precies waar sprekerlabels staan.
_TITEL = (r"(?i:mr\.?|prof\.?\s*mr\.?|prof\.?\s*dr\.?|prof\.?|dr\.?|drs\.?|ir\.?|"
          r"ing\.?|mevrouw|mevr\.?|meneer|de\s?heer|dhr\.?|mw\.?)")
# Tussenvoegsels: langste varianten eerst, want regex-alternatie kiest de
# meest linkse die past. Met "van" voor "van der" strandt de match op "van" en
# blijft "der Meulen" in de tekst staan.
# Ook hier plaatselijk hoofdletterongevoelig: een tussenvoegsel aan het begin
# van een naam krijgt een hoofdletter ("De Vries", "Van Aalst"). Zonder dit
# strandde de match op die hoofdletter en bleef de achternaam in de tekst staan,
# want dan pakte de regex alleen "De" als naam en niet "De Vries".
_TUSSENVOEGSEL = (r"(?i:van\s+der|van\s+den|van\s+de|van\s+'t|van\s+het|"
                  r"op\s+den|aan\s+de|in\s+'t|in\s+de|uit\s+de|"
                  r"van|de|den|der|ten|ter|te|het|'t)")
_ACHTERNAAM = (rf"(?:{_TUSSENVOEGSEL}\s+)*"
               r"[A-ZÀ-Þ][a-zà-ÿ]+(?:[-'][A-ZÀ-Þ]?[a-zà-ÿ]+)*")

_NAAM_MET_TITEL = re.compile(
    rf"\b({_TITEL})\s+((?:[A-ZÀ-Þ]\.\s*){{0,5}}{_ACHTERNAAM})", re.UNICODE)

# Naam na een functiebenaming: "griffier J. de Vries", "de rechter mr. Jansen".
_FUNCTIE = (r"(?:griffier|rechter|raadsheer|kantonrechter|voorzitter|advocaat|"
            r"procureur|gemachtigde|deskundige|notaris|deurwaarder|curator|"
            r"bewindvoerder|officier\s+van\s+justitie|raadsman|raadsvrouw|"
            r"tolk|getuige|verbalisant|behandelend\s+ambtenaar)")
_NAAM_NA_FUNCTIE = re.compile(
    rf"\b({_FUNCTIE})\s+(?:{_TITEL}\s+)?((?:[A-ZÀ-Þ]\.\s*){{1,5}}{_ACHTERNAAM})",
    re.IGNORECASE | re.UNICODE)

# Losse initialenreeks gevolgd door achternaam: "J.P.M. van Dijk".
_INITIALEN_NAAM = re.compile(
    rf"(?<![\w.])((?:[A-ZÀ-Þ]\.){{2,5}}\s*{_ACHTERNAAM})(?![\w])")

# Geboortedatum in combinatie met "geboren".
_GEBOREN = re.compile(
    r"\bgeboren\s+(?:op\s+)?(\d{1,2}[\s-]\w+[\s-]\d{4}|\d{1,2}-\d{1,2}-\d{4})",
    re.IGNORECASE)

# Adres: straatnaam + huisnummer. Alleen met een straat-achtig achtervoegsel.
_ADRES = re.compile(
    r"\b([A-ZÀ-Þ][a-zà-ÿ]+(?:straat|laan|weg|plein|kade|gracht|dijk|singel|"
    r"hof|pad|dreef|steeg|baan|park|boulevard))\s+(\d{1,4}\s?[a-zA-Z]?)\b")


@dataclass
class Redaction:
    bsn: str = "[BSN]"
    iban: str = "[IBAN]"
    card: str = "[BETAALKAART]"
    email: str = "[EMAIL]"
    phone: str = "[TELEFOON]"
    postcode: str = "[POSTCODE]"
    plate: str = "[KENTEKEN]"
    name: str = "[NAAM]"
    birthdate: str = "[GEBOORTEDATUM]"
    address: str = "[ADRES]"


def _kern(naam: str) -> str:
    """Naam terugbrengen tot iets vergelijkbaars: initialen en titel eraf."""
    n = re.sub(r"\b[A-ZÀ-Þ]\.\s*", "", naam)
    n = re.sub(rf"^\s*{_TITEL}\s+", "", n, flags=re.IGNORECASE)
    return " ".join(n.split()).casefold()


def behoud_uit(doc: dict) -> set[str]:
    """Namen die in dit document mogen blijven staan.

    Alleen bronnen die hun sprekers gestructureerd meeleveren komen hiervoor in
    aanmerking. In de VLOS-verslagen van de Tweede Kamer staat met zoveel
    woorden wie er aan het woord is, inclusief functie en fractie. Dat is iets
    heel anders dan een naam die toevallig in een zin voorkomt: van de eerste
    weet je dat het een ambtsdrager in functie is, van de tweede niet.

    Dat onderscheid is het hele punt. "Alle namen blijven staan" bewaart naast
    de bewindspersoon ook het slachtoffer, de klokkenluider en de indiener van
    een petitie, en die hebben er niet voor gekozen om in de Handelingen te
    staan. "Alle namen weg" sloopt de sprekerstructuur die deze bron juist
    waardevol maakt. Met een lijst uit de metadata hoef je niet te kiezen.
    """
    return {n for n in ((doc.get("meta") or {}).get("sprekers") or ()) if n}


class PIIScrubber:
    """Vervangt persoonsgegevens door placeholders en telt wat er gebeurde."""

    def __init__(self, redaction: Redaction | None = None,
                 scrub_names: bool = True, scrub_addresses: bool = True):
        self.r = redaction or Redaction()
        self.scrub_names = scrub_names
        self.scrub_addresses = scrub_addresses
        self.counts: Counter = Counter()

    def _hit(self, kind: str, n: int = 1) -> None:
        self.counts[kind] += n

    def scrub(self, text: str, behoud: set[str] | None = None) -> str:
        """`behoud` is een set namen die mag blijven staan; zie `behoud_uit`."""
        if not text:
            return text
        r = self.r
        houden = {_kern(n) for n in behoud} if behoud else set()

        # 1. Gevalideerde nummers eerst: die zijn zeker.
        def _bsn(m):
            if _elfproef(m.group(1)):
                self._hit("bsn")
                return r.bsn
            return m.group(0)
        text = _BSN.sub(_bsn, text)

        def _iban(m):
            if _iban_geldig(m.group(1)):
                self._hit("iban")
                return r.iban
            return m.group(0)
        text = _IBAN.sub(_iban, text)

        def _card(m):
            if _luhn(m.group(0)):
                self._hit("betaalkaart")
                return r.card
            return m.group(0)
        text = _CARD.sub(_card, text)

        # 2. Directe contactgegevens.
        text, n = _EMAIL.subn(r.email, text);      self._hit("email", n)
        text, n = _TELEFOON.subn(r.phone, text);   self._hit("telefoon", n)
        # De tekst zoals hij nu is, want `m.start()` wijst in dít exemplaar en
        # `sub` bouwt er een nieuw van. Het venster kijkt zestig tekens terug;
        # zie `_ADRESCONTEXT` voor wat daar moet staan.
        voor_postcode = text

        def _postcode(m):
            venster = voor_postcode[max(0, m.start() - 60):m.start()]
            if _ADRESCONTEXT.search(venster):
                self._hit("postcode")
                return r.postcode
            return m.group(0)
        text = _POSTCODE.sub(_postcode, text)
        text, n = _KENTEKEN.subn(r.plate, text);   self._hit("kenteken", n)

        # 3. Namen. Titel en functie blijven staan, alleen de persoon verdwijnt,
        #    zodat de zin grammaticaal en informatief blijft:
        #    "de advocaat mr. [NAAM] heeft betoogd dat ..."
        if self.scrub_names:
            # Per treffer beslissen in plaats van in een keer vervangen: een naam
            # uit `houden` is een geverifieerde ambtsdrager en blijft staan.
            def _bewaar(m, groep: int, soort: str, prefix: bool):
                if _kern(m.group(groep)) in houden:
                    return m.group(0)
                self._hit(soort)
                return f"{m.group(1)} {r.name}" if prefix else r.name

            text = _NAAM_NA_FUNCTIE.sub(
                lambda m: _bewaar(m, 2, "naam_na_functie", True), text)
            text = _NAAM_MET_TITEL.sub(
                lambda m: _bewaar(m, 2, "naam_met_titel", True), text)
            text = _INITIALEN_NAAM.sub(
                lambda m: _bewaar(m, 1, "initialen_naam", False), text)

        if self.scrub_addresses:
            text, n = _ADRES.subn(r.address, text)
            self._hit("adres", n)

        text, n = _GEBOREN.subn(f"geboren op {r.birthdate}", text)
        self._hit("geboortedatum", n)

        return text

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def report(self) -> str:
        if not self.total:
            return "  geen persoonsgegevens aangetroffen"
        width = max(len(k) for k in self.counts)
        return "\n".join(f"      {k:<{width}}  {v:>10,}"
                         for k, v in self.counts.most_common() if v)


def scrub(text: str) -> str:
    return PIIScrubber().scrub(text)


# --------------------------------------------------------------------------
# Beleid per bron
# --------------------------------------------------------------------------
#
# Namen wissen is niet altijd de juiste keuze, en het klakkeloos overal doen
# maakt het corpus slechter zonder iemand te beschermen.
#
#   rechtspraak   Procespartijen zijn burgers in hun zwaarste momenten. Namen,
#                 adressen en nummers gaan er allemaal uit.
#   handelingen   Kamerleden spreken als ambtsdrager in een verslag dat de
#                 Staten-Generaal juist publiceert om controleerbaar te zijn.
#                 Hun naam wissen sloopt de sprekerstructuur ("De heer Wolfsen
#                 (PvdA): Voorzitter, ...") die het model nodig heeft om dialoog
#                 te leren, en beschermt niemand. Contactgegevens gaan er wel uit.
#   wikipedia     Encyclopedische artikelen over publieke personen. Namen zijn
#                 hier de feitelijke inhoud zelf.

BELEID: dict[str, dict] = {
    "rechtspraak":   dict(scrub_names=True,  scrub_addresses=True),
    "handelingen":   dict(scrub_names=False, scrub_addresses=True),
    # Anders dan handelingen: hier weten we uit de VLOS-metadata precies wie de
    # sprekers zijn, dus we hoeven niet te kiezen tussen "alle namen blijven" en
    # "alle namen weg". Namen worden gewist, behalve de geverifieerde sprekers
    # uit `behoud_uit()`. Genoemde burgers verdwijnen dus wel, ambtsdragers in
    # functie niet.
    "kamerdebatten": dict(scrub_names=True, scrub_addresses=True),
    "kamerstukken":  dict(scrub_names=False, scrub_addresses=True),
    "staatscourant": dict(scrub_names=True,  scrub_addresses=True),
    "staatsblad":    dict(scrub_names=False, scrub_addresses=True),
    "tractatenblad": dict(scrub_names=False, scrub_addresses=False),
    "wetten":        dict(scrub_names=False, scrub_addresses=False),
    "wikipedia":     dict(scrub_names=False, scrub_addresses=False),
    "wikisource":    dict(scrub_names=False, scrub_addresses=False),
    "wikibooks":     dict(scrub_names=False, scrub_addresses=False),
    "wikivoyage":    dict(scrub_names=False, scrub_addresses=True),
    # De Engelse bronnen vielen tot 14-09-2026 onder `_standaard`, en de
    # naamherkenning is gebouwd op Nederlandse procesdossiers. In de steekproef
    # leverde dat "[NAAM] de Brandão" als titel van een voetbalclub op, "Mr.
    # [NAAM] nomination" in een Lincoln-biografie en "[NAAM]. The Bible and
    # Islam" in een literatuurlijst uit 1909. Het zijn gepubliceerde werken over
    # publieke personen en auteurs, dezelfde afweging als bij `wikipedia`.
    # Nieuws houdt de adresfilter, omdat een lokaal bericht een huisadres kan
    # noemen.
    "wikipedia_en":  dict(scrub_names=False, scrub_addresses=False),
    "wikibooks_en":  dict(scrub_names=False, scrub_addresses=False),
    "wikinews_en":   dict(scrub_names=False, scrub_addresses=True),
    "news_en":       dict(scrub_names=False, scrub_addresses=True),
    "gutenberg_en":  dict(scrub_names=False, scrub_addresses=False),
    "doab_en":       dict(scrub_names=False, scrub_addresses=False),
    "pubmed_en":     dict(scrub_names=False, scrub_addresses=False),
    "libretexts_en": dict(scrub_names=False, scrub_addresses=False),
    "pressbooks_en": dict(scrub_names=False, scrub_addresses=False),
    "europarl_en":   dict(scrub_names=False, scrub_addresses=False),
    "europarl":      dict(scrub_names=False, scrub_addresses=False),
    "eurlex":        dict(scrub_names=False, scrub_addresses=False),
    "_standaard":    dict(scrub_names=True,  scrub_addresses=True),
}


def scrubber_voor(bron: str) -> PIIScrubber:
    """Geeft een scrubber met het beleid dat bij deze bron hoort.

    Onbekende bronnen krijgen het strengste beleid: bij twijfel wissen.
    """
    return PIIScrubber(**BELEID.get(bron, BELEID["_standaard"]))


if __name__ == "__main__":
    proef = """
    BESCHIKKING van de rechtbank Leeuwarden, in de zaak van [verzoeker],
    wonende te [L], procureur mr. E.W.A. Krantz-Cornelis, tegen [verweerster],
    bijgestaan door haar advocaat mr. J.P.M. van der Meulen.
    De griffier J. de Vries heeft de zitting genotuleerd. Deskundige
    drs. A. Bakker-Jansen bracht verslag uit.
    Verzoeker (BSN 111222333, geboren op 12 maart 1975) woont aan de
    Kerkstraat 14, 8911 AB Leeuwarden, telefoon 06-12345678 en
    058-2334455, e-mail j.devries@voorbeeld.nl. Betaling geschiedde per
    NL91ABNA0417164300. Het voertuig met kenteken 12-AB-34 is in beslag genomen.
    Het bedrag van 111222334 euro is geen BSN en moet blijven staan.
    """
    s = PIIScrubber()
    print(s.scrub(proef))
    print("\naangetroffen:")
    print(s.report())
