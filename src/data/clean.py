"""Tekstnormalisatie en kwaliteitsfilters voor Nederlands.

Twee lagen:

  normalize(text)  -> repareert encoding, unicode en witruimte zonder de
                      Nederlandse typografie (é, ë, ij, „ ", ƒ, €) te slopen.
  QualityFilter    -> gooit documenten weg die geen bruikbaar Nederlands proza
                      zijn: navigatiemenu's, tabellen, linklijsten, herhaling,
                      andere talen, OCR-brij.

De drempels komen uit Gopher (Rae e.a. 2021) en C4, maar zijn opnieuw geijkt op
Nederlands. Dat is niet cosmetisch: Nederlandse woorden zijn gemiddeld ~15%
langer dan Engelse door samenstellingen ("arbeidsongeschiktheidsverzekering"),
dus de Engelse bovengrens van 10 tekens per woord gooit hier goed proza weg.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# 1. Normalisatie
# --------------------------------------------------------------------------

# Onzichtbare rommel die niets toevoegt maar wel tokens kost.
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­᠎"), None)

# Alle unicode-spaties naar een gewone spatie.
_SPACES = {ord(c): " " for c in "        "
                                "       　"}

_CONTROL = {c: None for c in range(0x20) if c not in (0x09, 0x0a)}
_CONTROL.update({c: None for c in range(0x7f, 0xa0)})

_TRANSLATE = {**_ZERO_WIDTH, **_SPACES, **_CONTROL}

# Mojibake: UTF-8 dat ooit als cp1252 is gelezen. Komt veel voor in oudere
# overheids- en rechtspraakbestanden.
_MOJIBAKE_MARKERS = ("Ã©", "Ã«", "Ã¯", "Ã¶", "Ã¼", "Ã¨", "Ã¡", "Ãº", "Ã³",
                     "â€™", "â€œ", "â€", "Ã‰", "Ã„", "Ãœ")

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG = re.compile(r"<[^>\n]{1,200}>")
# Benoemde entiteiten buiten de vaste zes gingen tot 14-09-2026 niet mee:
# "(16 December 1868 &ndash; 10 July 1921)" en "The Empire Strikes Back &mdash;
# something" stonden zo in 8,2% van wikipedia_en, 7,8% van wikinews_en en 8,0%
# van wikibooks_en. Die komen nu via `html.unescape`.
_HTML_ENTITY = re.compile(r"&([a-zA-Z][a-zA-Z0-9]{1,9}|#\d{1,5}|#x[0-9a-fA-F]{1,4});")
_MULTI_NL = re.compile(r"\n{3,}")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")

# Losse helften van een surrogaatpaar. Ze komen binnen via bronnen die hun
# JSON of XML met UTF-16-escapes vullen en daarbij een emoji halveren.
# Python laat ze in een str toe, maar `str.encode("utf-8")` weigert ze, dus
# de fout valt pas bij het wegschrijven en ver van de bron: zo viel de
# rechtspraak-fetcher op 21-08 om na 505 seconden. Betekenis dragen ze niet,
# dus eruit, en meteen bij binnenkomst.
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_SURROGAATPAAR = re.compile(r"[\ud800-\udbff][\udc00-\udfff]")

_ENTITIES = {"nbsp": " ", "amp": "&", "lt": "<", "gt": ">", "quot": '"', "apos": "'"}


def _fix_mojibake(text: str) -> str:
    if not any(m in text for m in _MOJIBAKE_MARKERS):
        return text
    try:
        repaired = text.encode("cp1252", errors="strict").decode("utf-8", errors="strict")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
    # Alleen accepteren als het echt beter wordt.
    return repaired if repaired.count("�") <= text.count("�") else text


def _unescape(match: re.Match) -> str:
    name = match.group(1)
    if name in _ENTITIES:
        return _ENTITIES[name]
    if not name.startswith("#"):
        # Onbekende naam: html.unescape laat hem dan staan, en dat is goed,
        # want "&foo;" kan gewoon tekst zijn.
        return html.unescape(match.group(0))
    try:
        cp = int(name[2:], 16) if name.lower().startswith("#x") else int(name[1:])
        # Surrogaten (0xD800-0xDFFF) komen hier bewust wel doorheen: bronnen
        # die uit een UTF-16-wereld exporteren schrijven een emoji als
        # &#55357;&#56832;, en die twee helften horen bij elkaar. Ze worden
        # direct hierna door _ontsurrogaat samengevoegd of weggegooid.
        return chr(cp) if 0 < cp < 0x110000 else ""
    except (ValueError, OverflowError):
        return ""


def _ontsurrogaat(text: str) -> str:
    """Voegt surrogaatparen samen tot het teken dat ze bedoelen en gooit de
    losse helften weg. Een paar terugdraaien houdt de emoji heel; een eenling
    is niet te redden en maakt de hele string onschrijfbaar naar utf-8."""
    if not _SURROGATE.search(text):
        return text
    text = _SURROGAATPAAR.sub(
        lambda m: chr(0x10000 + ((ord(m.group()[0]) - 0xD800) << 10)
                      + (ord(m.group()[1]) - 0xDC00)), text)
    return _SURROGATE.sub("", text)


def normalize(text: str, strip_html: bool = True, strip_urls: bool = False) -> str:
    """Maakt tekst schoon zonder betekenis of Nederlandse typografie te verliezen."""
    if not text:
        return ""

    text = _ontsurrogaat(text)
    text = _fix_mojibake(text)
    if strip_html:
        text = _HTML_TAG.sub(" ", text)
    text = _HTML_ENTITY.sub(_unescape, text)
    text = _ontsurrogaat(text)
    if strip_urls:
        text = _URL.sub(" ", text)

    text = unicodedata.normalize("NFC", text)
    text = text.translate(_TRANSLATE)

    # Alinea-structuur behouden. De oude pijplijn deed hier `\s+ -> ' '` en
    # gooide daarmee elke documentstructuur weg die een LM juist moet leren.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Unicode kent nog vier andere regelovergangen, en die zijn hier niets
    # anders dan een gewone regelovergang. Ze staan er zelden in (vier keer
    # U+2028 op 120.000 documenten, gemeten 06-09-2026 op rechtspraak en
    # wikiwijs) en ze breken alles wat per regel leest: `str.splitlines()` snijdt
    # erop, `json.dumps` laat ze staan, en een jsonl-regel valt dan in tweeen.
    # Precies dat gebeurde bij het schrijven van de instructiedata.
    for teken in (" ", " ", "", "\x0b", "\x0c"):
        text = text.replace(teken, "\n")
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_SPACE.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


# --------------------------------------------------------------------------
# 2. Taalherkenning
# --------------------------------------------------------------------------

# Hoogfrequente Nederlandse functiewoorden. Bewust woorden die in het Duits,
# Engels en Afrikaans niet of nauwelijks voorkomen.
_NL_STOPWORDS = frozenset("""
de het een en van is dat op te voor met in die niet zijn aan er ook als maar om
door over bij naar uit dan zo deze wordt worden werd waren heeft hebben had
kan kunnen moet moeten zal zullen zou zouden mag mogen wel geen nog al veel
haar hun onze jullie hij zij wij ons mijn jouw welke waarbij waarvan hierbij
echter tevens daarnaast bovendien vanwege tussen tegen zonder onder binnen
volgens omdat terwijl hoewel indien tenzij zodat opdat nadat voordat
""".split())

# Woorden die sterk op Duits of Afrikaans wijzen, de twee talen die het vaakst
# als Nederlands worden aangezien.
_NOT_NL = frozenset("""
der die das und ist nicht mit auf für sich auch eine einen dem den ich sie wir
werden wurde haben hatte sein seine kann muss soll wird noch nur aber oder
die was jy nie ons hulle het'n gewees kon moes sal
""".split())

# Hoogfrequente Engelse functiewoorden, met dezelfde opzet. De correctielijst
# is hier Nederlands en Duits: een Nederlandse tekst haalt op "in", "is", "of",
# "was" en "over" anders een score die op Engels lijkt.
_EN_STOPWORDS = frozenset("""
the of and to in a is that for it as was with be by on not this are or from at
which but have has had they you were their one all we can will would there been
if when who so no its may then do than into could such after our some other what
up out only over also two how many well way even because through between while
during both each about these those his her him she them us your my more most
should must shall before under against within without upon among since
""".split())

_NOT_EN = frozenset("""
de het een van dat zijn niet voor met die aan ook als maar om door naar uit dan
zo deze wordt worden werd waren heeft hebben kan kunnen moet moeten zal zullen
zou zouden mag mogen wel geen nog veel haar hun onze jullie hij wij ons mijn
der das und ist nicht mit auf für sich eine einen dem den ich sie werden wurde
haben hatte sein seine muss soll wird nur aber oder
""".split())

# Per taal: de functiewoorden, de correctielijst, en hoe de afkeurreden heet.
_TALEN: dict[str, tuple[frozenset, frozenset, str]] = {
    "nl": (_NL_STOPWORDS, _NOT_NL, "niet_nederlands"),
    "en": (_EN_STOPWORDS, _NOT_EN, "niet_engels"),
}

_WORD = re.compile(r"[a-zà-öø-ÿA-ZÀ-ÖØ-Þ]+(?:['’][a-zà-ÿ]+)?")


def taal_score(text: str, taal: str = "nl", sample_chars: int = 4000) -> float:
    """Fractie functiewoorden van `taal`, gecorrigeerd voor de buurtalen.

    Boven ~0.20 is het vrijwel zeker proza in die taal; onder 0.10 vrijwel
    zeker niet. Op documenten van >100 tekens is dit betrouwbaarder dan
    langdetect en het kost geen extra afhankelijkheid.

    Gemeten 25-08-2026 over 200 documenten per bron, `taal="en"`: de p05 van de
    Engelse bronnen ligt tussen 0.10 (wikibooks_en) en 0.44 (europarl_en), en
    de mediaan van elke Nederlandse bron is 0.000. De twee talen liggen dus ver
    genoeg uit elkaar om er één drempel voor te gebruiken.
    """
    stop, tegen, _ = _TALEN[taal]
    words = [w.lower() for w in _WORD.findall(text[:sample_chars])]
    if len(words) < 10:
        return 0.0
    hits = sum(1 for w in words if w in stop)
    misses = sum(1 for w in words if w in tegen)
    return max(0.0, (hits - misses)) / len(words)


def dutch_score(text: str, sample_chars: int = 4000) -> float:
    """Fractie Nederlandse functiewoorden, gecorrigeerd voor Duits/Afrikaans."""
    return taal_score(text, "nl", sample_chars)


# --------------------------------------------------------------------------
# 3. Kwaliteitsfilters
# --------------------------------------------------------------------------

@dataclass
class FilterConfig:
    # In welke taal dit proza hoort te zijn. Bepaalt tegen welke lijst
    # `min_stopword_types` en `min_taal_score` meten. Dit veld bestaat sinds
    # 25-08-2026: daarvoor was de standaard hard Nederlands, en dat betekende
    # dat elke Engelse bron zonder eigen profiel voor 100% werd afgekeurd op
    # `geen_stopwoorden` en `niet_nederlands` zonder dat iets dat meldde.
    taal: str = "nl"
    min_chars: int = 200
    max_chars: int = 500_000
    min_words: int = 40
    # Nederlands: gemiddeld 5.0 tekens/woord, samenstellingen trekken de staart
    # ver omhoog. Engelse Gopher-grens van 10 is hier te streng.
    min_mean_word_len: float = 3.0
    max_mean_word_len: float = 12.0
    min_taal_score: float = 0.14
    # Aandeel woorden dat minstens een letter bevat. Laag = tabel of cijferbrij.
    min_alpha_word_frac: float = 0.70
    # Aandeel tekens dat een letter is.
    min_alpha_char_frac: float = 0.60
    max_symbol_word_ratio: float = 0.10       # '#' en '...' per woord
    max_bullet_line_frac: float = 0.50
    max_ellipsis_line_frac: float = 0.30
    max_dup_line_frac: float = 0.30
    max_dup_line_char_frac: float = 0.35
    # Regels korter dan dit tellen niet mee bij het zoeken naar dubbele regels.
    # In een Kamerdebat herhaalt "De voorzitter :" zich tientallen keren; dat is
    # de sprekerstructuur van een dialoog, niet gekopieerde boilerplate. Zonder
    # deze ondergrens keurt het filter juist de rijkste bron af.
    min_dup_line_words: int = 8
    max_top_2gram_frac: float = 0.20
    max_top_3gram_frac: float = 0.18
    # Aandeel tekens in herhaalde n-grammen, per n.
    dup_ngram_char_frac: dict = field(default_factory=lambda: {
        5: 0.25, 6: 0.24, 7: 0.23, 8: 0.22, 9: 0.21, 10: 0.20})
    max_uppercase_frac: float = 0.35
    max_digit_frac: float = 0.25
    min_stopword_types: int = 3               # minstens N verschillende stopwoorden
    max_non_latin_frac: float = 0.10


_BULLET = re.compile(r"^\s*(?:[-*•‣●◦⁃∙]|\d+[.)])\s")
_SYMBOLS = re.compile(r"#|…|\.\.\.")


# --------------------------------------------------------------------------
# Profielen per bron
# --------------------------------------------------------------------------
#
# Een enkele drempelset voor het hele corpus werkt niet. Encyclopedisch proza,
# wetgeving en woordelijke debatverslagen hebben aantoonbaar andere statistiek:
#
#   wetgeving  is per definitie een opsomming van artikelen en leden, met veel
#              vaste formules ("Onze Minister van...", "in afwijking van het
#              eerste lid") en veel cijfers. Op Wikipedia-drempels sneuvelt het.
#   debatten   herhalen sprekerlabels en vergaderformules, en bevatten lange
#              stemmingslijsten tussen het proza.
#   wikipedia  is het schoonste materiaal en mag het strengst beoordeeld worden.
#
# De ondergrenzen die echt over taalkwaliteit gaan (Nederlands, lettertekens,
# woordlengte) blijven overal gelijk. Alleen wat over vorm gaat schuift mee.

# De herhalingsdrempels hieronder zijn gemeten, niet gegokt. Over steekproeven
# van 800-1300 documenten per bron is de verdeling van de 5-gram-herhaling:
#
#   bron           mediaan    p90     p95     p99
#   wikipedia        0.005   0.046   0.082   0.197
#   rechtspraak      0.101   0.276   0.379   0.603
#   handelingen      0.091   0.716   1.168   1.847
#
# Juridisch Nederlands herhaalt zich van nature twintig keer zo vaak als
# encyclopedisch: vaste formules ("de rechtbank is van oordeel dat", "op grond
# van artikel"), plus de inhoudsindicatie die de uitspraak samenvat en dus
# noodzakelijk woorden uit de body herhaalt. Debatverslagen gaan nog verder door
# sprekerbeurten en het voorlezen van moties.
#
# Een enkele drempel over alle bronnen meet dus niet "is dit herhalend", maar
# "is dit juridisch". Met 0.32 overal verwierp het filter 22% van de
# Handelingen en 7% van de rechtspraak, en dat was de gezonde massa: de
# afgekeurde uitspraken waren stukken van twaalfduizend tekens met echte
# juridische redenering.
#
# Daarom ligt de drempel per bron rond p95 van die bron: de echte uitschieters
# eruit, de bulk erin.
_HERHALING_STRENG = {5: 0.25, 6: 0.24, 7: 0.23, 8: 0.22, 9: 0.21, 10: 0.20}
_HERHALING_FORMEEL = {5: 0.45, 6: 0.43, 7: 0.41, 8: 0.39, 9: 0.37, 10: 0.35}
_HERHALING_DEBAT = {5: 0.60, 6: 0.57, 7: 0.54, 8: 0.51, 9: 0.48, 10: 0.45}

# Wetgevingsbladen gaan nog een stap verder dan `_HERHALING_FORMEEL`, en de
# meting van 25-08-2026 (400 documenten per bron, stride 23) laat zien hoeveel:
#
#   bron                 5-gram p50   p90     p95     10-gram p95
#   staatsblad               0.483   1.215   1.717      2.43
#   belgischstaatsblad       0.517   1.164   1.501      1.95
#   eurlex                   0.306   0.726   1.118      1.04
#   wetten                   0.054   0.347   0.571      0.63
#
# Op `_HERHALING_FORMEEL` sneuvelde daarmee 49% van het Staatsblad en 70% van
# het Belgisch Staatsblad, en dat was geen sjabloonspam: de afgekeurde stukken
# zijn wetsbesluiten waarin de volledige naam van een verdrag of een regeling
# in elk artikel opnieuw wordt uitgeschreven ("het op 27 september 2012 te
# Straatsburg tot stand gekomen Verdrag ... (CLNI 2012)"). Dat uitschrijven ís
# de norm van het genre; het weglaten zou de tekst juridisch onbruikbaar maken.
#
# De reeks loopt hier op in plaats van af. Bij de andere bronnen is een lang
# herhaald n-gram verdachter dan een kort, maar in een publicatieblad is het
# omgekeerd: hoe langer het herhaalde fragment, hoe waarschijnlijker dat het
# een geciteerde regelingsnaam of een artikelkop is. De p95 loopt daar mee op.
_HERHALING_BLAD = {5: 1.20, 6: 1.25, 7: 1.30, 8: 1.35, 9: 1.40, 10: 1.45}

PROFIELEN: dict[str, dict] = {
    "wikipedia": dict(),
    "wikisource": dict(min_chars=300, max_dup_line_frac=0.35),
    # Nieuwsberichten zijn kort; de standaard van 500 tekens zou een derde van
    # de berichten wegzetten terwijl ze prima lopende tekst zijn.
    "wikinews": dict(min_chars=250),
    # Leerboeken staan vol opsommingen (ingrediëntenlijsten, stappenplannen) en
    # herhalen hun kopstructuur per hoofdstuk. Dat is de vorm van het genre en
    # geen kwaliteitsprobleem.
    "wikibooks": dict(min_chars=300, max_bullet_line_frac=0.75,
                      max_dup_line_frac=0.40),
    # Europarl is per document een brok van 4.000 tekens uit een doorlopend
    # debat, met dezelfde beleefdheidsformules in elke zitting ("Mijnheer de
    # Voorzitter"). Dezelfde soepele drempels als bij de Handelingen, en om
    # dezelfde reden.
    "europarl": dict(max_bullet_line_frac=0.70, max_dup_line_frac=0.40,
                     max_dup_line_char_frac=0.45, min_dup_line_words=10,
                     dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    # Citaten- en taxonomiepagina's zijn per definitie lijstachtig. Ze staan
    # niet in de standaardselectie, maar wie ze ophaalt moet ze niet meteen
    # door het regelfilter zien sneuvelen.
    "wikiquote": dict(min_chars=200, max_dup_line_frac=0.50),
    "species": dict(min_chars=200, max_bullet_line_frac=0.85,
                    max_dup_line_frac=0.50),
    "rechtspraak": dict(
        max_bullet_line_frac=0.70, max_digit_frac=0.30,
        dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    "handelingen": dict(
        max_bullet_line_frac=0.70, max_dup_line_frac=0.40,
        max_dup_line_char_frac=0.45, min_dup_line_words=10,
        dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    # Zelfde soort tekst als handelingen, maar uit het VLOS-formaat van de Kamer.
    # De sprekerlabels staan op eigen regels en herhalen zich per spreekbeurt,
    # dus dezelfde soepele drempels voor dubbele regels gelden hier ook.
    "kamerdebatten": dict(
        max_bullet_line_frac=0.70, max_dup_line_frac=0.40,
        max_dup_line_char_frac=0.45, min_dup_line_words=10,
        dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    "kamervragen": dict(
        max_bullet_line_frac=0.70, max_digit_frac=0.30,
        dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    "kamervragen_open": dict(
        max_bullet_line_frac=0.70, max_digit_frac=0.30, min_chars=300,
        dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    "kamerstukken": dict(
        max_bullet_line_frac=0.75, max_digit_frac=0.30,
        dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # Op 14-09-2026 van `_HERHALING_FORMEEL` naar `_HERHALING_BLAD`. De meting
    # in de tabel hierboven (wetten p95 0,571) ging over het oude bestand, dat
    # voor 74% uit gemeentebladen bestond en geen enkele wet bevatte. Op 600
    # echte BWB-regelingen keurde het oude profiel 42% af op herhaling en dat
    # van het Staatsblad 2,3%: een wet schrijft de naam van de regeling in elk
    # artikel voluit, net als een Staatsbladbesluit.
    "wetten": dict(
        max_bullet_line_frac=0.85, max_digit_frac=0.30, min_chars=300,
        max_dup_line_frac=0.40, dup_ngram_char_frac=dict(_HERHALING_BLAD)),
    # Op `_HERHALING_FORMEEL` viel 49% van het Staatsblad af, en de steekproef
    # van 25-08 liet zien dat dat wetsbesluiten waren en geen sjabloonspam.
    # Zie de kop van `_HERHALING_BLAD`.
    "staatsblad": dict(max_bullet_line_frac=0.80, max_digit_frac=0.30,
                       dup_ngram_char_frac=dict(_HERHALING_BLAD)),
    # Belgisch Staatsblad. Zelfde genre als het Nederlandse, en de
    # herhalingsstatistiek is bijna gelijk (5-gram p90 1,16 tegen 1,22). Zonder
    # profiel kwam 26% er doorheen, en 70% sneuvelde op de herhaling alleen.
    "belgischstaatsblad": dict(max_bullet_line_frac=0.80, max_digit_frac=0.30,
                               dup_ngram_char_frac=dict(_HERHALING_BLAD)),
    # EUR-Lex, Nederlandse kolom. Verordeningen en richtlijnen: nummering,
    # overwegingen die elkaar citeren, en tabellen met bedragen en codes.
    # Daarom staan de letterdrempels lager dan elders (gemeten p05: 0,64 van de
    # woorden bevat een letter, 0,56 van de tekens is er een).
    "eurlex": dict(max_bullet_line_frac=0.80, max_digit_frac=0.30,
                   min_alpha_word_frac=0.60, min_alpha_char_frac=0.52,
                   dup_ngram_char_frac=dict(_HERHALING_BLAD)),
    "staatscourant": dict(max_bullet_line_frac=0.75, max_digit_frac=0.30,
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    "tractatenblad": dict(max_bullet_line_frac=0.80, max_digit_frac=0.30,
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # De vier bronnen van 17-08. Zonder eigen profiel krijgen ze het strengste
    # (wikipedia), en dat is voor geen van de vier de juiste maatstaf. Deze
    # drempels zijn beredeneerd en nog níet gemeten zoals die hierboven; dat
    # hoort te gebeuren voordat ze gewicht krijgen in mix.py.
    #
    # examens   : een vraag is kort, staat vol getallen en eenheden, en de
    #             opsommingstekens in het correctievoorschrift zijn de
    #             antwoordelementen. Op wikipedia-drempels sneuvelt vrijwel
    #             alles wat exact is.
    "examens": dict(min_chars=120, min_words=25, max_digit_frac=0.35,
                    max_bullet_line_frac=0.80, min_alpha_char_frac=0.50,
                    dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # rijksoverheid: gewone uitlegtaal, maar met veel opsommingen.
    "rijksoverheid": dict(max_bullet_line_frac=0.65, max_dup_line_frac=0.35),
    # wikiwijs : lesmateriaal met opgaven, dus korte regels en herhaling
    #            ("Opdracht 1", "Opdracht 2") die didactisch is en geen
    #            boilerplate.
    "wikiwijs": dict(min_chars=300, max_bullet_line_frac=0.70,
                     max_dup_line_frac=0.40, max_digit_frac=0.30,
                     dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # wiktionary: een lemma is per definitie een lijst korte regels met veel
    #             herhaalde structuur. Het kwaliteitsfilter meet hier niets
    #             zinnigs, dus alles staat wijd open en de kwaliteit zit in
    #             fetch_wiktionary zelf.
    "wiktionary": dict(min_chars=120, min_words=20, max_bullet_line_frac=0.95,
                       max_dup_line_frac=0.60, max_dup_line_char_frac=0.70,
                       min_alpha_char_frac=0.45, min_stopword_types=1,
                       min_taal_score=0.05,
                       dup_ngram_char_frac=dict(_HERHALING_DEBAT)),

    # ----------------------------------------------------------------------
    # Engelstalige bronnen
    # ----------------------------------------------------------------------
    #
    # Deze stonden tot 25-08-2026 alle zestien zonder profiel, en dat kostte
    # ze alles: het standaardprofiel meet Nederlands, dus ze werden voor 100%
    # afgekeurd op `geen_stopwoorden` en `niet_nederlands`. Gemeten over 250
    # documenten per bron kwam er van geen enkele Engelse bron één document
    # doorheen, terwijl 17,7 GB van de 24,5 GB aan bronbestanden Engels is.
    #
    # De vormdrempels hieronder komen uit dezelfde steekproef en staan op of
    # net onder de p05 van de bron, zoals bij de Nederlandse profielen. Wat
    # niet over vorm gaat maar over taal (`taal="en"`) staat er expliciet bij,
    # zodat een bron nooit stilzwijgend als Nederlands beoordeeld wordt.
    "wikipedia_en": dict(taal="en"),
    "wikinews_en": dict(taal="en", min_chars=250),
    # p05 van de Engelse score is hier 0,10, de laagste van alle Engelse
    # bronnen: wikibooks bevat veel formule- en codefragmenten met weinig
    # functiewoorden. De drempel gaat mee omlaag in plaats van de bron eruit.
    "wikibooks_en": dict(taal="en", min_chars=300, max_bullet_line_frac=0.75,
                         max_dup_line_frac=0.40, min_taal_score=0.10),
    "europarl_en": dict(taal="en", max_bullet_line_frac=0.70,
                        max_dup_line_frac=0.40, max_dup_line_char_frac=0.45,
                        min_dup_line_words=10,
                        dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    # Gutenberg levert hele boeken: mediaan 277.000 tekens en 22% van de
    # steekproef sneuvelde op `te_lang` bij de standaard van 500.000. Een boek
    # afkappen op een willekeurige grens maakt er geen beter document van, dus
    # de grens gaat omhoog en het knippen gebeurt in de tokenizerpijplijn.
    "gutenberg_en": dict(taal="en", max_chars=5_000_000),
    # EUR-Lex, Engelse kolom. Zelfde documenten als `eurlex`, zelfde vorm.
    "eurlex_en": dict(taal="en", max_bullet_line_frac=0.80, max_digit_frac=0.30,
                      min_alpha_word_frac=0.60, min_alpha_char_frac=0.52,
                      dup_ngram_char_frac=dict(_HERHALING_BLAD)),
    # Open-access boeken. Herhalen hun kopstructuur, hun literatuurlijst en hun
    # copyrightregel per hoofdstuk: 26% van de steekproef viel op 5-gram-
    # herhaling. Dat is de vorm van het genre.
    "doab_en": dict(taal="en", max_chars=2_000_000,
                    dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # Open lesmateriaal: opgaven, stappenplannen en oefenreeksen, dus veel
    # opsommingen (p95 van het opsommingsaandeel 0,55 tot 0,63) en herhaalde
    # instructieformules.
    "pressbooks_en": dict(taal="en", max_bullet_line_frac=0.75,
                          max_dup_line_frac=0.40,
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    "libretexts_en": dict(taal="en", max_bullet_line_frac=0.75,
                          max_dup_line_frac=0.40, min_alpha_char_frac=0.55,
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    "oercommons_en": dict(taal="en", max_bullet_line_frac=0.75,
                          max_dup_line_frac=0.40,
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # Wetenschappelijke artikelen: lange stukken met methodesecties die zich
    # binnen het artikel herhalen, en veel meetwaarden.
    "pubmed_en": dict(taal="en", max_chars=2_000_000, max_digit_frac=0.30,
                      dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    "news_en": dict(taal="en"),
    "pdreview_en": dict(taal="en"),
    # Vraag-en-antwoordpagina's met codeblokken ertussen. Het proza eromheen is
    # gewoon Engels, en de statistiek is dat ook (p05 van de Engelse score
    # 0,34, de hoogste na europarl_en).
    "stackexchange": dict(taal="en",
                          dup_ngram_char_frac=dict(_HERHALING_FORMEEL)),
    # IRC-logs: dialoog met tijdstempels en nicknames, dus veel cijfers en
    # weinig lettertekens per regel (p05 0,60 tegen de standaard van 0,60, en
    # 4% viel er precies op af). Dezelfde soepele herhalingsdrempels als bij de
    # andere dialoogbronnen.
    "ubuntu_irc": dict(taal="en", min_alpha_char_frac=0.50, max_digit_frac=0.30,
                       max_dup_line_frac=0.40, max_dup_line_char_frac=0.45,
                       min_dup_line_words=10,
                       dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
    # Broncode met commentaar en docstrings. Het kwaliteitsfilter meet hier
    # nauwelijks iets zinnigs: inspringing en operatoren drukken het aandeel
    # lettertekens, identifiers als `getUserByEmail` trekken de woordlengte
    # omhoog (p95 10,6), en `#` is een commentaarteken en geen symboolbrij.
    # Wat er wél toe doet is dat er natuurlijke taal in staat, en daar blijft
    # een lage taaldrempel voor over. Deze bron heeft geen gewicht in de mix;
    # zie mix.UITGESLOTEN voor waarom hij toch de pijplijn door gaat.
    "code": dict(taal="en", min_taal_score=0.05, min_stopword_types=1,
                 max_mean_word_len=16.0, max_symbol_word_ratio=0.30,
                 max_bullet_line_frac=0.75, min_alpha_char_frac=0.50,
                 max_uppercase_frac=0.45,
                 dup_ngram_char_frac=dict(_HERHALING_DEBAT)),
}


def config_voor(bron: str) -> FilterConfig:
    """Filterinstellingen voor deze bron; onbekende bronnen krijgen de strengste."""
    return FilterConfig(**PROFIELEN.get(bron, {}))


class QualityFilter:
    """Voert alle heuristieken uit en vertelt waarom een document sneuvelt."""

    def __init__(self, config: FilterConfig | None = None):
        self.cfg = config or FilterConfig()
        self.rejections: Counter = Counter()
        self.kept = 0
        self.seen = 0

    # -- losse controles ----------------------------------------------------

    def _reject(self, reason: str) -> str:
        self.rejections[reason] += 1
        return reason

    def check(self, text: str) -> str | None:
        """Geeft None als het document goed is, anders de reden van afkeuring."""
        cfg = self.cfg
        self.seen += 1

        n = len(text)
        if n < cfg.min_chars:
            return self._reject("te_kort")
        if n > cfg.max_chars:
            return self._reject("te_lang")

        words = text.split()
        if len(words) < cfg.min_words:
            return self._reject("te_weinig_woorden")

        mean_len = sum(len(w) for w in words) / len(words)
        if not (cfg.min_mean_word_len <= mean_len <= cfg.max_mean_word_len):
            return self._reject("woordlengte")

        alpha_words = sum(1 for w in words if any(c.isalpha() for c in w))
        if alpha_words / len(words) < cfg.min_alpha_word_frac:
            return self._reject("weinig_letterwoorden")

        alpha_chars = sum(1 for c in text if c.isalpha())
        if alpha_chars / n < cfg.min_alpha_char_frac:
            return self._reject("weinig_lettertekens")

        digits = sum(1 for c in text if c.isdigit())
        if digits / n > cfg.max_digit_frac:
            return self._reject("te_veel_cijfers")

        uppers = sum(1 for c in text if c.isupper())
        if alpha_chars and uppers / alpha_chars > cfg.max_uppercase_frac:
            return self._reject("schreeuwt")

        # Niet-Latijns schrift (Cyrillisch, Arabisch, CJK, ...).
        non_latin = sum(1 for c in text[:4000] if c.isalpha() and ord(c) > 0x24F)
        sample_alpha = sum(1 for c in text[:4000] if c.isalpha()) or 1
        if non_latin / sample_alpha > cfg.max_non_latin_frac:
            return self._reject("ander_schrift")

        if _SYMBOLS.findall(text).__len__() / len(words) > cfg.max_symbol_word_ratio:
            return self._reject("te_veel_symbolen")

        lines = [l for l in text.split("\n") if l.strip()]
        if lines:
            bullets = sum(1 for l in lines if _BULLET.match(l))
            if bullets / len(lines) > cfg.max_bullet_line_frac:
                return self._reject("opsomming")
            ellipsis = sum(1 for l in lines if l.rstrip().endswith(("...", "…")))
            if ellipsis / len(lines) > cfg.max_ellipsis_line_frac:
                return self._reject("afgekapte_regels")

            lang = [l.strip() for l in lines
                    if len(l.split()) >= cfg.min_dup_line_words]
            if lang:
                counts = Counter(lang)
                dup_lines = sum(c - 1 for c in counts.values() if c > 1)
                if dup_lines / len(lang) > cfg.max_dup_line_frac:
                    return self._reject("dubbele_regels")
                dup_chars = sum(len(l) * (c - 1) for l, c in counts.items() if c > 1)
                if dup_chars / max(sum(len(l) for l in lang), 1) > cfg.max_dup_line_char_frac:
                    return self._reject("dubbele_regels_tekens")

        # Herhaling op n-gram-niveau: vangt gegenereerde en geplakte troep.
        #
        # Over de eerste 6000 woorden in plaats van het hele document. De zes
        # Counters over 5- t/m 10-grammen zijn de duurste stap van de hele
        # pijplijn, en de kosten groeien lineair met de documentlengte terwijl
        # de meetwaarde dat niet doet: een Kamerdebat van 25.000 woorden dat in
        # de eerste 6000 geen herhalingsprobleem heeft, heeft het verderop ook
        # niet. Scheelt op onze langste bron ruim een factor vier.
        lower = [w.lower() for w in words[:6000]]
        n_gram_chars = sum(len(w) for w in lower) or 1
        for k, limit in ((2, cfg.max_top_2gram_frac), (3, cfg.max_top_3gram_frac)):
            if len(lower) > k:
                grams = Counter(tuple(lower[i:i + k]) for i in range(len(lower) - k + 1))
                top, cnt = grams.most_common(1)[0]
                if cnt * sum(len(w) for w in top) / n_gram_chars > limit:
                    return self._reject(f"herhaald_{k}gram")

        total_chars = n_gram_chars
        for k, limit in cfg.dup_ngram_char_frac.items():
            if len(lower) <= k:
                continue
            grams = Counter(tuple(lower[i:i + k]) for i in range(len(lower) - k + 1))
            dup = sum(sum(len(w) for w in g) * (c - 1) for g, c in grams.items() if c > 1)
            if total_chars and dup / total_chars > limit:
                return self._reject(f"herhaald_{k}gram_tekens")

        stopwoorden, _, niet_deze_taal = _TALEN[cfg.taal]
        types = {w.lower() for w in words[:500]} & stopwoorden
        if len(types) < cfg.min_stopword_types:
            return self._reject("geen_stopwoorden")

        if taal_score(text, cfg.taal) < cfg.min_taal_score:
            return self._reject(niet_deze_taal)

        self.kept += 1
        return None

    def keep(self, text: str) -> bool:
        return self.check(text) is None

    # -- rapportage ---------------------------------------------------------

    def report(self) -> str:
        if not self.seen:
            return "  (niets beoordeeld)"
        lines = [f"  beoordeeld : {self.seen:,}",
                 f"  behouden   : {self.kept:,} ({100*self.kept/self.seen:.1f}%)",
                 f"  afgekeurd  : {self.seen-self.kept:,}"]
        for reason, count in self.rejections.most_common():
            lines.append(f"      {reason:<26} {count:>9,} ({100*count/self.seen:5.2f}%)")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# 4. Regelniveau-opschoning binnen een document
# --------------------------------------------------------------------------

_JUNK_LINE = re.compile(
    r"^\s*(?:cookie|privacybeleid|lees meer|klik hier|deel dit|print deze pagina"
    r"|copyright|alle rechten voorbehouden|inloggen|abonneer|volg ons"
    r"|javascript|©\s*\d{4}|home\s*[|>]|\d+\s*reacties?"
    # Interface-resten van de Engelse lesmateriaalplatforms. Gemeten 25-08-2026
    # over 400 documenten per bron: 3,8% van pressbooks_en is een pagina die
    # niets anders bevat dan deze navigatie, en 2,5% van libretexts_en draagt
    # de twee foutmeldingen van de wiki-viewer mee. Na het strippen blijft er
    # van zo'n pagina te weinig over voor `min_chars`, en dat is de bedoeling.
    r"|primary navigation|book contents navigation|previous/next navigation"
    r"|want to create or adapt books like this\?"
    r"|selected template will load here|this action is not available\."
    r")\b", re.IGNORECASE)

# Een navigatieregel is een kruimelpad: drie of meer korte segmenten met |, >
# of › ertussen. Dit stond hier als regex en dat kostte een corpusrun van
# negen uur:
#
#     ^\s*(?:[\w\s]{1,25}\s*[|>›]\s*){2,}[\w\s]{1,25}\s*$
#
# `[\w\s]{1,25}` en de `\s*` erachter overlappen op spaties, en die
# dubbelzinnigheid zit in een herhaalde groep. Op een regel die bijna matcht
# maar op het laatst afketst moet de engine elke verdeling van de spaties over
# de segmenten proberen. Gemeten 25-08-2026: 8 segmenten 34 ms, 10 segmenten
# 0,61 s, 12 segmenten 11,3 s, een factor 4,3 per extra segment. Broncode zit
# vol regels met twintig pijpen erin, en daar loopt dit in de weken. Zeven
# werkers stonden er negen uur lang op 100% CPU op vast, zonder één document
# verder te komen, en er was niets aan te zien: de voortgangsteller schrijft
# pas na 2.000 documenten.
#
# Splitsen op de scheidingstekens en de segmenten los bekijken doet hetzelfde
# in één keer door de regel. Zie test_schoonmaak.py voor de gelijkheid met de
# oude vorm en voor de tijdmeting die terugval bewaakt.
_NAV_SCHEIDING = re.compile(r"[|>›]")
_NAV_MAX_SEGMENT = 25


def is_navigatieregel(regel: str) -> bool:
    """True voor een kruimelpad: 3+ korte woordsegmenten, gescheiden door |>›."""
    delen = _NAV_SCHEIDING.split(regel)
    if len(delen) < 3:
        return False
    for deel in delen:
        if not deel:            # "a||b": twee scheidingen op rij is geen menu
            return False
        kern = deel.strip()
        if len(kern) > _NAV_MAX_SEGMENT:
            return False
        if not all(t.isalnum() or t == "_" or t.isspace() for t in deel):
            return False
    return True


# Een regel die alleen uit tabelpijpen bestaat is wat er overblijft als een
# html-tabel wordt platgeslagen: de celscheiding zonder de cellen.
#
# Bewust alleen pijpen, en geen streepje of underscore erbij. Een regel met
# alleen "-" is in een uitspraak of een Kamerstuk een opsommingsteken waar de
# inhoud achter op de volgende regel staat, en die weghalen kostte in de
# steekproef van 25-08 1,2% van de rechtspraak zonder er iets voor terug te
# geven.
_LOSSE_TABELPIJP = re.compile(r"^\s*[|¦]{1,4}\s*$")


# Een openingsregel die alleen uit leestekens bestaat. Gemeten 05-09-2026 met
# scripts/doorlicht.py: 80,5% van de rechtspraakdocumenten begint met een losse
# "-". Dat is de rest van een opsommingsteken uit de bron-xml, en het is het
# eerste dat het model van elk vonnis te zien krijgt.
_KALE_OPENING = re.compile(r"^(?:[\s\-–—·*_=.:;|]+\n)+")

# Gespatieerde kapitalen: "G E R E C H T S H O F". Komt in 18,6% van de
# rechtspraakdocumenten voor en is de manier waarop de bron koppen benadrukt.
# Voor een tokenizer is elke letter een eigen token en is het woord onvindbaar.
# Alleen hoofdletters en minstens vier op een rij, want dat is de vorm die in
# gewoon Nederlands niet voorkomt; kleine letters zouden "e n" en losse
# initialen meenemen.
_GESPATIEERD = re.compile(r"\b(?:[A-ZÀ-Þ] ){3,}[A-ZÀ-Þ]\b")


def herstel_gespatieerd(text: str) -> str:
    """Plakt "G E R E C H T S H O F" weer aan elkaar."""
    return _GESPATIEERD.sub(lambda m: m.group().replace(" ", ""), text)


def strip_boilerplate(text: str, min_line_words: int = 3) -> str:
    """Gooit navigatie-, cookie- en footerregels weg maar laat proza staan."""
    text = herstel_gespatieerd(_KALE_OPENING.sub("", text))
    out, dropped = [], 0
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            out.append("")
            continue
        if (_JUNK_LINE.match(s) or is_navigatieregel(s)
                or _LOSSE_TABELPIJP.match(s)):
            dropped += 1
            continue
        # Losse korte regels zonder eindleesteken zijn meestal menu-items, maar
        # koppen willen we houden: die staan direct voor een alinea.
        out.append(line)
    return _MULTI_NL.sub("\n\n", "\n".join(out)).strip()


# --------------------------------------------------------------------------
# 5. Encyclopedie-eigen opschoning
# --------------------------------------------------------------------------

# Een kop is een korte regel zonder eindleesteken. In de tekst uit de
# Wikimedia-dumps is de opmaak al weg, dus "Levensloop" staat er als kale regel,
# soms met een lege regel erna en soms direct tegen de alinea aan.
_KOP = re.compile(r"^[A-ZÀ-Þ][^.!?:;]{0,60}$")

# Regels die uit een infobox of tabel komen: "Geboren | 6 april 1890", of een
# opsomming van waarden zonder werkwoord.
_TABELREGEL = re.compile(r"^[^|]{0,40}\|")
_SLEUTELWAARDE = re.compile(r"^[A-ZÀ-Þa-zà-ÿ ]{2,25}:\s*\S.{0,60}$")


# --------------------------------------------------------------------------
# 5b. Parlementaire eigenaardigheden
# --------------------------------------------------------------------------
#
# Gemeten op 17-08-2026 over 400 documenten per bron. Deze vier kwamen door het
# kwaliteitsfilter heen omdat ze statistisch gezien nette tekst zijn, terwijl
# een mens er in één oogopslag ziet dat er geen taal in zit.

# "Aanwezig zijn 144 leden der Kamer, te weten:" gevolgd door 144 achternamen.
# Staat bovenaan élk debatverslag. Het filter keurde zo'n document soms af als
# 'niet_nederlands', en dat klopte, maar dan verlies je het hele debat eronder.
# Knippen is dus beter dan weigeren.
_PRESENTIELIJST = re.compile(
    r"^Aanwezig(?: zijn| waren)[^\n]{0,80}(?:leden der Kamer|leden)[^\n]{0,20}"
    r"te weten\s*:\s*(?:\n+[^\n]+)+", re.MULTILINE | re.IGNORECASE)

# De koptekst die op elk Kamerstuk staat: vergaderjaar, kamer, dossiernummer en
# een intern bestandsnummer. Informatie voor een archivaris, geen Nederlands.
_STUK_KOP = re.compile(
    r"^(?:KST\d+[A-Z_]*\d*\s*)?(?:\d\s+)?Vergaderjaar\s+\d{4}\s*[-–]\s*\d{4}\s*"
    r"(?:Eerste|Tweede)?\s*(?:Kamer der Staten-Generaal)?\s*\d*\s*",
    re.IGNORECASE)
_LOS_KSTNUMMER = re.compile(r"^KST\d+[A-Z_]*\d*\s*", re.MULTILINE)

# De vaste kop boven elk antwoord op Kamervragen: "Aanhangsel van de
# Handelingen Vragen gesteld door de leden der Kamer, met de daarop door de
# regering gegeven antwoorden". Gemeten 05-09-2026: staat als eerste regel in
# 43,0% van de kamervragen. Het is een archiefaanduiding, geen taal, en hij
# staat er bij elk document identiek, dus het model leert er hooguit een
# openingsformule van.
_AANHANGSEL_KOP = re.compile(
    r"^\s*Aanhangsel\s+van\s+de\s+Handelingen[^\n]{0,200}"
    r"(?:antwoorden|Antwoorden)\s*", re.IGNORECASE)


def strip_parlement(text: str) -> str:
    """Haalt presentielijsten en documentkoppen uit parlementaire stukken."""
    text = _PRESENTIELIJST.sub("", text)
    # Eerst de vergaderjaarkop en dan pas de Aanhangsel-kop. Andersom bleef de
    # tweede staan, want die is aan het begin verankerd en de ruwe tekst begint
    # met "2 Vergaderjaar 2006-2007 Aanhangsel van de Handelingen ...".
    text = _STUK_KOP.sub("", text)
    text = _AANHANGSEL_KOP.sub("", text)
    text = _KVR_REGEL.sub("", text)
    text = _LOS_KSTNUMMER.sub("", text)
    return _MULTI_NL.sub("\n\n", text).strip()


# Documenten die als geheel niets bijdragen, herkenbaar aan hun titel. Een
# uitstelbericht is een vraag zonder antwoord, en juist dat vraag-antwoordpaar
# was de reden om kamervragen op te halen. Een lijst van ingekomen stukken en
# een opgave van commissiesamenstellingen zijn opsommingen van namen en nummers.
#
# "Lijst van ingekomen stukken" staat er met een hoofdletter en zonder lidwoord
# als het de titel is, en met een kleine letter en mét lidwoord als een debat
# hem alleen noemt ("Op de tafel van de Griffier ligt een lijst van ingekomen
# stukken"). Die tweede is een echt debat en moet blijven, dus dat ene
# alternatief is hoofdlettergevoelig en kijkt achterom naar het lidwoord.
_TITEL_WEIGEREN = re.compile(
    r"(?:Uitstel\s+(?:van\s+)?beantwoording"
    r"|(?<!een )(?-i:Lijst van ingekomen stukken)"
    r"|Opgave\s+commissiesamenstellingen"
    r"|Noot\s+\d+\s+bij\s+pag"
    r"|Mededeling\s+dat\s+de\s+vragen\s+niet)", re.IGNORECASE)


def onbruikbaar_document(text: str, opening: int = 200) -> str | None:
    """De reden waarom dit document als geheel niet meedoet, of None.

    Er wordt in de eerste 200 tekens gezocht en niet alleen op de eerste regel.
    Bij Handelingen staat de titel namelijk op de tweede regel: eerst
    "6de vergadering", dan pas "1996-1997 6 Lijst van ingekomen stukken". Met
    een controle op alleen regel 1 glipte precies die soort er doorheen.
    """
    if _TITEL_WEIGEREN.search(text.lstrip()[:opening]):
        return "titel_zonder_inhoud"
    return None


# Markers van Nederlands van voor de spellingherziening van 1947. Elk van de
# drie komt in modern Nederlands vrijwel niet voor, dus samen zijn ze een
# bruikbare thermometer voor "hoe oud leest dit".
_AE = re.compile(r"\b\w*ae\w*\b")
_NAAMVAL = re.compile(r"\b(?:den|der|des|dien|welken)\b")
_GY = re.compile(r"\b(?:gy|gij|uwe|uwer|zyne|zyn|wyze|hy)\b")


def archaisme_score(text: str, sample_chars: int = 20000) -> float:
    """Hoeveel verouderde vormen per 1000 woorden. Hoger is ouder.

    IJkpunten, gemeten op 17-08-2026: moderne Wikipedia komt uit rond 1,5;
    DBNL-titels uit het publieke domein hebben een mediaan van 31,7. Alles boven
    ongeveer 10 verschuift de spelling die een moderne benchmark fout rekent.

    Gebruik dit voordat je een nieuwe historische bron een gewicht geeft in
    mix.py. Publiek domein betekent dat de auteur zeventig jaar dood is, dus
    élke gratis boekenbron heeft dit probleem in meer of mindere mate.
    """
    t = text[:sample_chars]
    woorden = max(len(t.split()), 1)
    treffers = len(_AE.findall(t)) + len(_NAAMVAL.findall(t)) + len(_GY.findall(t))
    return 1000 * treffers / woorden


# --------------------------------------------------------------------------
# 5c. Resten van opmaak die de bron zelf niet heeft opgeruimd
# --------------------------------------------------------------------------
#
# Gemeten 17-08-2026 op de eerste 200.000 wikipedia-documenten uit de HF-dump:
# 0,24% bevat `{|` (het begin van een wikitabel), 2,63% een losse `|}`, 0,15%
# een `[[...]]`-link en 0,02% een `! style=`-rij. Dat is weinig per document en
# veel in absolute aantallen, en het is precies het soort tekst waar geen
# Nederlands in zit. De dump is dus niet zo schoon als de naam belooft.

# [[Doel|zichtbaar]] en [[Doel]]. Het zichtbare deel is echte tekst en blijft
# staan; de rest is opmaak. [[Bestand:...|thumb|onderschrift]] gaat er in zijn
# geheel uit, want dat is een plaatje dat wij niet hebben.
#
# `[^\[\]]*` en niet `[^\]]*`: een onderschrift bevat vaak zelf een link, en
# dan stopt de ruimere versie bij de binnenste `]]` en knipt de verkeerde
# spanne weg. Wat er overbleef stond als losse regel in het artikel: "‚ 1939",
# "in Bletchley Park", "op een klimaatbetoging, 20 september 2019|links".
# Gemeten 19-08 op 3.000 artikelen uit onze eigen dump: 55,7% van de
# documenten had zo'n restregel. Met deze vorm slaat het patroon een geneste
# link over, en de lus in `strip_wikitext` haalt hem in de ronde erna alsnog
# weg, want dan is de link plat.
_WIKILINK_BESTAND = re.compile(
    r"\[\[(?:Bestand|Afbeelding|Image|File|Categorie|Category)\s*:[^\[\]]*\]\]",
    re.IGNORECASE)
_WIKILINK = re.compile(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]")
# Opsommingsopmaak aan het begin van een regel: `*`, `**`, `#`, `:` en `;`. De
# tekst erachter is inhoud, het teken is opmaak. Zonder dit staat er "* Zee-Alpen"
# en "# Oven aanzetten en vlees braden" in het corpus.
_LIJSTTEKEN = re.compile(r"^[*#:;]+[ \t]*", re.MULTILINE)
# Een niet-gesloten link ("[[Shenzhou (ruimtevaart)|Shenzhou 5 gelanceerd."):
# de dump kapt ze soms af. Alles tot en met de laatste pijp weg.
_WIKILINK_OPEN = re.compile(r"\[\[(?:[^\[\]\n]*\|)?")

# Wikitabelsyntaxis die als kale regel achterblijft: `{|`, `|}`, `|-`, `|` in
# een kolomregel, en `! style="..." colspan="2"| Kop`.
_TABELREGEL_WIKI = re.compile(r"^\s*(?:\{\||\|\}|\|-|\||!)")

# Magische woorden (`__NOTOC__`, `__NOEDITSECTION__`) en de horizontale streep
# (`----`). Allebei opmaakinstructies voor de wiki-software zonder enige
# inhoud. Gemeten 20-08-2026 over 3.000 documenten per bron: `__NOTOC__` staat
# in 12,8% van wikibooks en `----` in 6,2%; bij wikisource 0,9% en 4,1%.
_MAGISCH_WOORD = re.compile(r"__[A-Z]{3,}__")
_STREEPREGEL = re.compile(r"^\s*-{4,}\s*$", re.MULTILINE)

# Vet en cursief: `'''Onderwerp'''` en `''titel''`. Dit stond alleen in
# `fetch_wikidump._strip_sjablonen` en dus niet in de gedeelde schoonmaker.
# Gevolg: `wikiquote.jsonl.gz` van 18-08 staat vol met `*''Aan de vruchten kent
# men de boom.''` omdat dat bestand van vóór die fetcher-fix komt, en wie
# `strip_wikitext` los gebruikt kreeg de apostrofs sowieso mee. Opmaak hoort in
# de schoonmaker en niet in één fetcher.
_APOSTROF_OPMAAK = re.compile(r"'{2,}")

# Een commentaar dat niet gesloten wordt loopt tot het eind van het document:
# in de dump staat het dan altijd onderaan, na de laatste sectie.
_HTML_COMMENTAAR = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)
_EXTERNE_LINK = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:[ \t]+([^\]\n]*))?\]")

# De kop die EUR-Lex boven elk document zet: bestandsnaam, publicatiedatum,
# taalcode, de naam van het Publicatieblad en de vindplaats. Gemeten 14-09-2026
# op 400 willekeurige documenten: in alle 400 staan deze vijf regels bovenaan,
# en de eerste is een xml-bestandsnaam die in geen enkele zin thuishoort.
_PUBLICATIEBLAD_KOP = re.compile(
    r"\A\s*(?:[A-Z]_\d+[A-Z]{2}\.\d+\.xml\s*\n)?"
    r"\s*\d{1,2}\.\d{1,2}\.\d{4}\s*\n"
    r"\s*[A-Z]{2}\s*\n"
    r"\s*(?:Publicatieblad van de Europese (?:Unie|Gemeenschappen)|Official Journal of the European (?:Union|Communities))\s*\n"
    r"\s*[A-Z]\s*[\dIVX]+\s*/\s*\d+\s*\n")
_EURLEX_BESTANDSNAAM = re.compile(r"\A\s*[A-Z]_\d+[A-Z]{2}\.\d+\.xml\s*\n")


# Een gat waar een sjabloon met zichtbare tekst is weggehaald. In nlwikinews is
# een link een sjabloon ("De {{w|CDU}} heeft ... in {{w|Saarland}} gewonnen") en
# `fetch_wikidump._strip_sjablonen` haalt sjablonen in hun geheel weg, dus ook
# het woord. Wat overblijft: "De  heeft ... in  gewonnen, meldt de ." Het moet
# op de ruwe tekst geteld worden, want `normalize` trekt de dubbele spaties
# dicht en dan is het gat onzichtbaar maar de zin nog steeds kapot.
_SJABLOONGAT = re.compile(
    r"(?<=\w)  +(?=[\w(])|(?<=\w) +(?=[.,)])|\( +\)|\(\s*[a-z ]+ \)")


def sjabloongaten(ruw: str) -> float:
    """Aantal sjabloongaten per honderd woorden in de ruwe tekst.

    Gemeten 14-09-2026 met drempel 3: wikinews 30,5%, wikinews_en 2,8%,
    wikibooks 2,3%, wikipedia_en 0,6%, wikipedia 0,1% van de documenten.
    """
    return 100 * len(_SJABLOONGAT.findall(ruw)) / max(len(ruw.split()), 1)


def strip_publicatieblad(text: str) -> str:
    """Haalt de EUR-Lex-kop weg; de titel van de handeling blijft staan."""
    nieuw = _PUBLICATIEBLAD_KOP.sub("", text, count=1)
    if nieuw == text:
        nieuw = _EURLEX_BESTANDSNAAM.sub("", text, count=1)
    # Een opsommingsstreep op een eigen regel ("—" en dan een lege regel en dan
    # "gezien het Handvest van de Verenigde Naties,") hoort voor zijn item.
    nieuw = _LOSSE_STREEP.sub("— ", nieuw)
    return nieuw.lstrip()


_LOSSE_STREEP = re.compile(r"^[ \t]*[—–-][ \t]*\n\s*", re.MULTILINE)


# --------------------------------------------------------------------------
# Koppen en staarten per bron, gevonden in de steekproef van 14-09-2026
# --------------------------------------------------------------------------
#
# Per regel de meting die aangaf dat het de moeite is. Allemaal vorm die bij
# elk document van de bron identiek terugkomt, en dus een openings- of
# slotformule die het model zou leren zonder dat er taal in zit.

# Belgisch Staatsblad (JUSTEL): de hele webpagina staat erin, 2.000 van 2.000
# documenten. Bovenaan "Naar boven / Titel / nummer", daarna de metadata ("Bron:
# ... Publicatie: ... bladzijde: ..."), een inhoudstafel, en onderaan "Links /
# Link kopiëren / Beeld van de officiële publicatie / Externe link / Raad van
# State / Algemene informatie / Gebruiksvoorwaarden / Nuttige links / FOD
# Justitie / ...". De titel en de tekst na "Tekst" blijven over.
_JUSTEL_TITEL = re.compile(r"^\s*(\d{1,2}\s+[A-ZÉÛ]+\s+\d{4}\.\s*-\s*[^\n]+)$", re.MULTILINE)
_JUSTEL_TEKST = re.compile(r"^\s*Tekst\s*$", re.MULTILINE)
_JUSTEL_STAART = re.compile(
    r"^\s*(?:Links|Link kopiëren|Beeld van de officiële publicatie|Externe link|"
    r"Algemene informatie|JUSTEL - Geconsolideerde wetgeving)\s*$", re.MULTILINE)


def strip_justel(text: str) -> str:
    m_tekst = _JUSTEL_TEKST.search(text)
    if not m_tekst:
        return text
    titel = _JUSTEL_TITEL.search(text, 0, m_tekst.start())
    body = text[m_tekst.end():]
    staart = _JUSTEL_STAART.search(body)
    if staart:
        body = body[:staart.start()]
    body = body.strip()
    return f"{titel.group(1).strip()}\n\n{body}" if titel else body


# Staatsblad: "STB10431 Jaargang 2006 2006 397 Besluit van ..." in 45,8% van de
# documenten, plus de kop "Staatsblad / van het Koninkrijk der Nederlanden".
_STB_KOP = re.compile(
    r"^\s*Staatsblad\s*\n\s*van het Koninkrijk der Nederlanden\s*\n", re.IGNORECASE)
_STB_NUMMER = re.compile(r"^\S{4,12}\s+Jaargang\s+\d{4}\s+\d{4}\s+\d+\s+", re.MULTILINE)


def strip_staatsblad(text: str) -> str:
    return _STB_NUMMER.sub("", _STB_KOP.sub("", text, count=1))


# De KVR-regel boven kamervragen: "KVR27790 2006-2007 1237 2060709890 Vragen van
# het lid ...", in 33,8% van de documenten. Een archiefnummer, geen taal.
_KVR_REGEL = re.compile(r"^\s*KVR\d+\s+\d{4}\s*[-–]\s*\d{4}\s+\d+\s+\d+\s*", re.MULTILINE)

# Engelse wiki's: de sectiekoppen waarna alleen nog referenties volgen. Staat in
# 98,8% van wikipedia_en en 92,8% van wikinews_en, en na zo'n kop komt er
# "Club profile at ForaDeJogo" of "nl:Duitsland: moskeebelasting als middel".
_ENGELSE_STAART = re.compile(
    r"^(?:References|External links|Sources|See also|Further reading|Notes|"
    r"Bibliography|Footnotes|Citations)\s*$", re.MULTILINE)


def strip_engelse_staart(text: str) -> str:
    """Knipt bij de eerste referentiekop in de tweede helft van het document."""
    for m in _ENGELSE_STAART.finditer(text):
        if m.start() >= len(text) * 0.4:
            return text[:m.start()].rstrip()
    return text


# Project Gutenberg: de dankregel van de digitaliseerders bovenaan, in 81% van
# de boeken ("Produced by Luiz Antonio de Souza and PG Distributed
# Proofreaders"). Hoort bij de uitgave en niet bij het boek.
_GUTENBERG_KOP = re.compile(
    r"\A\s*(?:Produced by|E-text prepared by|This eBook was produced by|"
    r"Transcribed from)[^\n]*(?:\n[^\n]+)*\n\s*\n", re.IGNORECASE)


def strip_gutenberg(text: str) -> str:
    return _GUTENBERG_KOP.sub("", text, count=1)


# PubMed Central in markdown: citaties als "\[[@B1]-[@B8]\]" in 57,3% van de
# artikelen en tabel- en figuurblokken als "::: {#T3 .table-wrap}" in 92,7%.
_PUBMED_CITAAT = re.compile(r"\s?\\?\[\[@[^\]\n]*\](?:\s*[-,–]\s*\[@[^\]\n]*\])*\\?\]")
_PUBMED_BLOK = re.compile(r"^:{2,}.*$\n?", re.MULTILINE)
_MARKDOWN_KOP = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def strip_pubmed(text: str) -> str:
    text = _PUBMED_CITAAT.sub("", text)
    text = _PUBMED_BLOK.sub("", text)
    return _MARKDOWN_KOP.sub("", text)


def _zichtbaar(m: re.Match) -> str:
    """Het zichtbare label van een wikilink, zonder ankerteken.

    `[[#Boodschappen doen]]` verwijst naar een kop in hetzelfde artikel. Het
    label is dan "#Boodschappen doen", en die hekjes stonden als losse regels in
    het corpus.
    """
    return m.group(1).lstrip("#")


def strip_wikitext(text: str) -> str:
    """Haalt achtergebleven wikitabellen en linkopmaak uit dumptekst.

    Wat hier weggaat is opmaak en niet inhoud: bij een link blijft het zichtbare
    label staan, en bij een tabel gaat de hele tabel eruit. Dat laatste is een
    keus: een tabel zonder kolomkoppen is voor een taalmodel een rij losse
    waarden zonder zinsbouw, en het voorbeeld dat dit aan het licht bracht was
    een eindstand van een voetbalcompetitie die uit vijf lege pijpen bestond.
    """
    # Html-commentaar van redacteuren ("<!-- Before you add a new external link
    # here, please ... -->") en externe links ("[https://www.esa.int ESA
    # website]"). Allebei gevonden in de Engelse Wikipedia bij de keuring van
    # 14-09-2026. Van een externe link blijft het label staan, zonder label gaat
    # hij helemaal weg.
    if "<!--" in text:
        text = _HTML_COMMENTAAR.sub("", text)
    if "[http" in text or "[//" in text:
        text = _EXTERNE_LINK.sub(lambda m: m.group(1) or "", text)
    if "[[" in text:
        # In rondes, van buiten naar binnen. Een onderschrift met een link erin
        # ("[[Bestand:x.jpg|thumb|Speer met [[Adolf Hitler]] in 1939]]") is in
        # één keer niet weg te krijgen: het bestandspatroon slaat de geneste
        # vorm over, de linkregel maakt hem plat, en de ronde erna gaat hij
        # alsnog weg. Drie rondes is ruim; dieper genest komt niet voor.
        for _ in range(3):
            vorig = text
            text = _WIKILINK_BESTAND.sub("", text)
            text = _WIKILINK.sub(_zichtbaar, text)
            if text == vorig:
                break
        text = _WIKILINK_OPEN.sub("", text).replace("]]", "")
    text = _LIJSTTEKEN.sub("", text)
    text = _MAGISCH_WOORD.sub("", text)
    text = _STREEPREGEL.sub("", text)
    text = _APOSTROF_OPMAAK.sub("", text)
    if "{|" not in text and "|" not in text and "!" not in text:
        return _MULTI_NL.sub("\n\n", text).strip()

    uit, in_tabel = [], False
    for regel in text.split("\n"):
        s = regel.strip()
        if s.startswith("{|"):
            in_tabel = True
            continue
        if in_tabel:
            # Een tabel loopt tot `|}`. Komt die niet, dan stopt hij bij de
            # eerste regel die weer gewone tekst is; anders eet één ontbrekende
            # sluitregel de rest van het artikel op.
            if s.startswith("|}"):
                in_tabel = False
            elif not _TABELREGEL_WIKI.match(s) and len(s.split()) > 6:
                in_tabel = False
                uit.append(regel)
            continue
        if _TABELREGEL_WIKI.match(s):
            continue
        uit.append(regel)
    return _MULTI_NL.sub("\n\n", "\n".join(uit)).strip()


# Een regel die midden in een zin is afgebroken. In de Wikimedia-dump gebeurt
# dat waar een sjabloon of een `<ref>` uit de tekst is gehaald:
#
#   "... en de Etruskische\nen Latijnse letters die zich ..."
#
# In het echte artikel staat daar geen regelovergang. Voor een taalmodel is dat
# geen detail: het leert dat een zin midden in een opsomming mag afbreken, en
# dat produceert het dan ook. Gevonden in "P (letter)", 17-08-2026.
_ZINSEIND = (".", "!", "?", ":", ";", '"', "”", ")", "…")


def herstel_afbreking(text: str) -> str:
    """Plakt regels aan elkaar die samen één zin zijn.

    Alleen als het onmiskenbaar is: de regel eindigt niet op een leesteken, de
    volgende begint met een kleine letter, en geen van beide is een opsomming.
    Een kop gevolgd door een alinea die met een kleine letter begint bestaat
    niet in verzorgd Nederlands, dus dit raakt geen koppen.
    """
    regels = text.split("\n")
    uit: list[str] = []
    for regel in regels:
        s = regel.strip()
        vorige = uit[-1].strip() if uit else ""
        if (uit and vorige and s
                and not vorige.endswith(_ZINSEIND)
                and not _BULLET.match(regel) and not _BULLET.match(uit[-1])
                and s[0].islower()):
            uit[-1] = f"{uit[-1].rstrip()} {s}"
            continue
        uit.append(regel)
    return "\n".join(uit)


# --------------------------------------------------------------------------
# 5d. Resten van html-extractie
# --------------------------------------------------------------------------
#
# Elke fetcher die html naar platte tekst omzet vervangt een tag door een
# spatie. Bij een blok-tag klopt dat; bij een inline-tag (`<a>`, `<strong>`,
# `<em>`) niet, want dan komt er een spatie tussen het woord en het leesteken
# dat erachter hoort:
#
#   "Vraag zorgtoeslag aan bij Dienst Toeslagen ."
#   "Als u uit 1 van de volgende landen komt: Europese Unie (EU) ;"
#
# Gemeten 17-08-2026: 70,5% van de rijksoverheid-pagina's en 67,0% van de
# wikiwijs-arrangementen heeft dit. Het is geen inhoudelijk probleem maar het
# staat in élke zin, dus het model leert die spatie gewoon mee.
#
# Twee grenzen, allebei gevonden bij de keuring van 14-09-2026. Een punt of
# komma met direct een letter erachter is geen leesteken maar het begin van een
# woord: "a separate .py file" werd "a separate.py file". En een apostrof vóór
# een woord is een openend aanhalingsteken: "het rapport 'Rechtsbijstand'" werd
# "rapport'Rechtsbijstand'" en "the final 'Star Wars' film" werd
# "final'Star Wars'". Alleen de meervouds-'s ("auto 's") hoort tegen het woord.
_SPATIE_VOOR_LEESTEKEN = re.compile(r"[ \t]+([.,;:!?’](?!\w)|[%)\]}»”]|\.\.\.)")
_SPATIE_NA_OPENING = re.compile(r"([(\[{«„‘])[ \t]+")
_SPATIE_VOOR_APOSTROF = re.compile(r"[ \t]+(['’]s\b)")


def herstel_leestekens(text: str) -> str:
    """Haalt de spaties weg die het strippen van inline-html achterlaat."""
    text = _SPATIE_VOOR_LEESTEKEN.sub(r"\1", text)
    text = _SPATIE_NA_OPENING.sub(r"\1", text)
    return _SPATIE_VOOR_APOSTROF.sub(r"\1", text)


# Een opsomming waarvan elk item door een lege regel gescheiden is. Dat is een
# artefact van `</li>` -> "\n" bovenop `<li>` -> "\n- ": in de bron staan de
# items direct onder elkaar. Voor een taalmodel is het verschil tussen een
# alinea-einde en een regelovergang betekenisvol, dus dit hoort dicht.
_LIJSTITEM = re.compile(r"^\s*(?:[-*•‣●◦⁃–]|\d+[.)])\s")


# LibreTexts nummert zijn oefeningen met een wiki-sjabloon dat als losse LaTeX
# in de tekst achterblijft: "Exercise \(\PageIndex{2}\): Corresponding Parts".
# Gemeten 25-08-2026 staat dat in 22,2% van de documenten. De oefening eromheen
# is echte uitleg, dus het nummer eruit en de rest laten staan.
_PAGEINDEX = re.compile(r"\\\(\s*\\PageIndex\{[^}]*\}\s*\\\)")


# LibreTexts: de knoptekst "This action is not available." (2,1%) en de
# licentiestaart "Contributors and Attributions / CC licensed content, Original /
# - ... License: CC BY" (11,2%). Gemeten 14-09-2026.
_KNOPTEKST = re.compile(r"^\s*This action is not available\.\s*$\n?", re.MULTILINE)
_ATTRIBUTIE_STAART = re.compile(r"^\s*Contributors and Attributions\s*$", re.MULTILINE)


def strip_lesmateriaal(text: str) -> str:
    """Haalt de sjabloonresten van de Engelse lesmateriaalplatforms weg."""
    text = _KNOPTEKST.sub("", text)
    m = _ATTRIBUTIE_STAART.search(text)
    if m and m.start() >= len(text) * 0.5:
        text = text[:m.start()].rstrip()
    return _MULTI_SPACE.sub(" ", _PAGEINDEX.sub("", text))


def verdicht_opsomming(text: str) -> str:
    """Haalt de lege regels tussen opeenvolgende opsommingsitems weg."""
    regels = text.split("\n")
    uit: list[str] = []
    for i, regel in enumerate(regels):
        if not regel.strip() and uit and _LIJSTITEM.match(uit[-1] or ""):
            # Alleen dichtplakken als er echt weer een item volgt.
            volgende = next((r for r in regels[i + 1:] if r.strip()), "")
            if _LIJSTITEM.match(volgende):
                continue
        uit.append(regel)
    return "\n".join(uit)


# --------------------------------------------------------------------------
# 5e. Doorverwijspagina's
# --------------------------------------------------------------------------
#
# Een doorverwijspagina is een lijst van betekenissen van hetzelfde woord:
#
#   Torn
#   Torn (album van Evergrey), het zevende muziekalbum van ...
#   Torn (Creed), een single van de Amerikaanse rockband Creed
#
# Voor een lezer is dat een wegwijzer. Voor een model is het een reeks
# onvoltooide zinnen zonder werkwoord, allemaal beginnend met hetzelfde woord.
# `fetch_wikimedia._bruikbaar` ving alleen de pagina's mét "(doorverwijspagina)"
# in de titel en de pagina's met meer dan acht korte regels; een korte lijst van
# drie betekenissen kwam er dus doorheen. Gemeten 17-08-2026 op vier shards van
# het geschoonde corpus: 0,9% van de wikipedia-documenten is er nog zo een.

_DOORVERWIJS_ZIN = re.compile(
    r"kan verwijzen naar|kan betrekking hebben op|kan duiden op"
    r"|is de naam van (?:verschillende|meerdere)"
    r"|doorverwijspagina", re.IGNORECASE)


def is_doorverwijspagina(text: str, titel: str = "") -> bool:
    """True als dit een wegwijzer is en geen artikel.

    Eerst een vetorecht: staan er twee of meer echte alinea's in (vijfentwintig
    woorden of meer, netjes afgesloten), dan is het een artikel, wat de rest ook
    zegt. Zonder dat veto sneuvelden bij het proefdraaien "Ocimum" (een geslacht
    uit de lipbloemenfamilie, met een soortenlijst als staart) en "Webpagina".
    Een artikel met een lijst eronder is nog steeds een artikel.

    Blijft er twijfel, dan drie signalen waarvan er twee nodig zijn:

      1. de openingszin zegt het letterlijk ("X kan verwijzen naar:");
      2. de meeste regels beginnen met het lemma zelf;
      3. de meeste regels zijn kort en missen een werkwoordelijke zin.
    """
    regels = [r.strip() for r in text.split("\n") if r.strip()]
    if len(regels) < 3:
        return False
    titel = (titel or regels[0]).strip()
    kern = re.split(r"\s*\(", titel)[0].strip().lower()
    body = regels[1:]

    proza = sum(1 for r in body
                if len(r.split()) >= 25 and r.rstrip().endswith((".", "!", "?", '"', "”")))
    if proza >= 2:
        return False

    punten = 0
    if _DOORVERWIJS_ZIN.search(" ".join(regels[:2])):
        punten += 2
    if kern and len(kern) > 1:
        begint = sum(1 for r in body if r.lower().startswith(kern))
        if begint >= 2 and begint / len(body) > 0.5:
            punten += 1
    kort = sum(1 for r in body if len(r) < 160 and not r.rstrip().endswith("."))
    if kort / len(body) > 0.6:
        punten += 1
    return punten >= 2


def _staart_zonder_zinnen(text: str, max_regels: int = 40) -> str:
    """Knipt de categoriestaart eraf: korte regels zonder zin, aan het eind.

    Stopt bij de eerste regel die wél een zin is, en doet niets als daarmee het
    halve document zou verdwijnen (dan is het geen staart maar de vorm van het
    document, en dat oordeel is aan het kwaliteitsfilter).
    """
    regels = text.split("\n")
    i = len(regels)
    weg = 0
    while i > 0 and weg < max_regels:
        s = regels[i - 1].strip()
        if not s:
            i -= 1
            continue
        if len(s) > 90 or s.endswith((".", "!", "?", ":", '"', "”")) or len(s.split()) > 7:
            break
        i -= 1
        weg += 1
    if not weg or i < len(regels) * 0.5:
        return text
    return "\n".join(regels[:i]).rstrip()


def strip_encyclopedie(text: str) -> str:
    """Haalt kopregels, tabelresten en sleutel-waardeparen uit een artikel.

    Waarom koppen weg: ze zijn navigatie, geen taal. Een model dat ze meeleert
    gaat ze ook produceren, en dan krijg je "Levensloop" midden in een antwoord.
    De alinea eronder gaat inhoudelijk toch al over hetzelfde, dus er verdwijnt
    geen informatie, alleen een etiket.

    Waarom niet in alle bronnen: bij rechtspraak en Handelingen is een korte
    regel zonder punt meestal geen kop maar een sprekersnaam, een dictum of een
    kenmerk, en dat is juist inhoud. Deze functie draait daarom alleen op
    encyclopedische bronnen.

    Een regel wordt alleen als kop weggegooid als er een alinea op volgt: aan
    het eind van een document is zo'n regel eerder een afgekapte zin.

    Twee dingen die 17-08-2026 bleken te ontbreken, allebei gevonden door de
    steekproef en niet door de code:

      Er werd drie regels vooruit gekeken, en een kop wordt vaak gevolgd door
      een *tussenkop*. Bij "Astronomie" stond onder "Geschiedenis" eerst
      "Oudheid" en pas daarna de alinea, dus geen van beide werd herkend. Nu
      wordt er over de eerstvolgende zes niet-lege regels gekeken.

      Verder vooruitkijken maakt wél een onderscheid nodig dat er eerst niet
      toe deed: een kop tegenover een opsommingsitem. In de dump staat een kop
      links tegen de kantlijn met een lege regel ervoor; een opsommingsitem
      heeft een spatie ervóór en staat in een rij van soortgelijke regels
      (" Halvemaansbrug", " Blauwbrug", " Magere Brug"). Zonder die eis zou de
      laatste brug van zo'n rij als kop sneuvelen, en dat is inhoud.

      Er wordt bewust *niet* geëist dat er ook een lege regel ná de kop staat.
      Dat leek symmetrisch en halveerde de opbrengst: in deze dump staat een
      kop de ene keer met een lege regel eronder en de andere keer direct tegen
      zijn alinea aan.

    De eerste regel blijft altijd staan. Dat is bij Wikipedia de titel, en die
    is geen navigatie maar het onderwerp: hij vertelt het model waar de rest
    over gaat. Bij een artikel als "Slag bij Nieuwpoort" staat dat nergens
    anders zo bondig.

    De staart gaat er wél helemaal af. Onderaan een dumpartikel staat de
    categorielijst als losse korte regels ("Amerikaans filmregisseur",
    "Persoon in de 11e eeuw"), en die vallen buiten de kopregel hierboven omdat
    er geen alinea meer op volgt. Dat is precies waarom ze er nog stonden:
    gemeten 17-08-2026 had 69,5% van de geschoonde wikipedia-documenten nog
    zo'n regel, en vrijwel altijd was het deze staart.
    """
    text = _staart_zonder_zinnen(text)
    regels = text.split("\n")
    uit = []
    eerste_gezien = False
    for i, regel in enumerate(regels):
        s = regel.strip()
        if not s:
            uit.append("")
            continue
        if not eerste_gezien:
            eerste_gezien = True
            uit.append(regel)
            continue
        if _TABELREGEL.match(s) or _SLEUTELWAARDE.match(s):
            continue
        if (_KOP.match(s) and len(s.split()) <= 6
                and regel == s                     # tegen de kantlijn, geen item
                and not regels[i - 1].strip()):    # met een lege regel ervoor
            # Alleen een kop als er verderop nog echte tekst komt: aan het eind
            # van een document is zo'n regel eerder een afgekapte zin.
            rest = [r.strip() for r in regels[i + 1:] if r.strip()][:6]
            if rest and any(len(r.split()) > 8 for r in rest):
                continue
        uit.append(regel)
    return _MULTI_NL.sub("\n\n", "\n".join(uit)).strip()


if __name__ == "__main__":
    # Elke tekst is uniek proza, geen herhaling: anders keurt het
    # herhalingsfilter terecht alles af en meet je niets.
    demo = [
        ("nl proza (juridisch)",
         "De Hoge Raad heeft in deze zaak overwogen dat het hof op goede gronden "
         "tot zijn oordeel is gekomen. Van belang daarbij is dat partijen het "
         "erover eens waren dat de overeenkomst rechtsgeldig tot stand kwam. "
         "Nu vaststaat dat betaling binnen de gestelde termijn uitbleef, faalt "
         "het middel. Het beroep wordt verworpen en verzoeker draagt de kosten "
         "van het geding, begroot volgens het gebruikelijke liquidatietarief. "
         "Voor een andere verdeling ziet de raad geen aanleiding, omdat beide "
         "partijen ruimschoots gelegenheid hebben gehad hun standpunt toe te "
         "lichten tijdens de mondelinge behandeling van vorige maand."),
        ("nl proza (encyclopedisch)",
         "Het Rijksmuseum in Amsterdam beheert een omvangrijke verzameling "
         "schilderijen uit de Gouden Eeuw. Het gebouw werd ontworpen door Pierre "
         "Cuypers en opende zijn deuren in 1885. Na een langdurige verbouwing "
         "die tien jaar duurde ging het museum in 2013 opnieuw open voor "
         "publiek. Sindsdien trekt het jaarlijks meer dan twee miljoen bezoekers "
         "uit binnen- en buitenland, die vooral afkomen op de Nachtwacht van "
         "Rembrandt en het werk van Johannes Vermeer."),
        ("duits",
         "Der Bundesgerichtshof hat in dieser Sache entschieden, dass das "
         "Gericht auf guten Gründen zu dem Urteil gekommen ist. Die Forderung "
         "war nach Auffassung des Senats nicht hinreichend begründet worden. "
         "Deshalb wird die Revision zurückgewiesen und dem Kläger werden die "
         "Kosten des Verfahrens auferlegt. Eine abweichende Entscheidung kam "
         "nach ständiger Rechtsprechung nicht in Betracht, weil die Parteien "
         "sich über den Sachverhalt weitgehend einig waren."),
        ("engels",
         "The Supreme Court considered whether the lower court had correctly "
         "applied the statute in question. It concluded that the reasoning was "
         "sound and that no error of law had occurred during the proceedings. "
         "Accordingly the appeal was dismissed with costs awarded against the "
         "appellant, who had ample opportunity to present additional evidence "
         "at every stage of the litigation but declined to do so."),
        ("navigatiemenu",
         "\n".join(["Home | Nieuws | Contact", "Klik hier voor meer informatie",
                    "Lees meer over ons beleid", "Cookie instellingen aanpassen",
                    "Inloggen op uw account"] * 12)),
        ("spam-herhaling", "koop nu goedkoop online " * 90),
        ("cijfertabel",
         "\n".join(f"{i} 12,45 98,{i:02d} 2019 {i*37} 0,0{i%9}" for i in range(60))),
    ]
    f = QualityFilter()
    for label, txt in demo:
        clean = normalize(txt)
        print(f"  {label:26s} nl-score {dutch_score(clean):.3f}  -> "
              f"{f.check(clean) or 'BEHOUDEN'}")
    print()
    print(f.report())
