"""Controleert dat `normalize` geen tekst teruggeeft die niet te bewaren is.

De eigenschap waar het om gaat: alles wat hier uit komt moet naar utf-8 te
schrijven zijn. Dat lijkt vanzelfsprekend, maar een Python-str mag losse
helften van een UTF-16-paar bevatten en `str.encode("utf-8")` weigert die.
Ze komen op twee manieren binnen: rechtstreeks uit een bron, en uit numerieke
entiteiten (`&#55357;`), want die maakt de entiteitenlezer gewillig aan.

Zo'n eenling sloopt niets bij het ophalen; hij sloopt de eerste schrijver die
hem tegenkomt, en dat is uren later en ergens anders. De rechtspraak-fetcher
viel er twee keer op om (21-08 en 22-08), beide keren met de oogst van dat
moment nog in een buffer.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# De Windows-console staat op cp1252 en die kent geen emoji. Zonder dit valt
# dit script om op zijn eigen uitvoer, en dan lijkt het alsof de schoonmaak
# faalt terwijl het printen faalt.
sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")

from src.data.clean import is_navigatieregel, normalize  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


def schrijfbaar(t: str) -> bool:
    try:
        t.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


LOS = chr(0xD83D)          # eerste helft van een paar, zonder tweede
PAAR = "&#55357;&#56832;"  # de twee helften van U+1F600 als entiteiten

gevallen = {
    "los surrogaat in de tekst": f"Uitspraak {LOS} van de rechtbank.",
    "los surrogaat als entiteit": "Half &#55357; en verder niets.",
    "paar als entiteiten": f"Blij {PAAR} einde.",
    "echte emoji": "Klaar \U0001F600.",
    "twee eenlingen achter elkaar": f"{LOS}{LOS} rest",
    "alleen een eenling": LOS,
}
for naam, ruw in gevallen.items():
    uit = normalize(ruw, strip_html=False)
    check(f"schrijfbaar: {naam}", schrijfbaar(uit), ascii(uit))

# Een paar hoort samengevoegd te worden en niet weggegooid: de emoji is echte
# inhoud, de losse helft niet.
uit = normalize(f"Blij {PAAR} einde.", strip_html=False)
check("entiteitenpaar wordt de emoji zelf", "\U0001F600" in uit, repr(uit))

# En de gewone gevallen moeten hier niet onder lijden.
check("accenten blijven", normalize("een één", strip_html=False) == "een één")
check("entiteiten blijven werken",
      normalize("A &amp; B &#233;n C.", strip_html=False) == "A & B én C.")
check("echte emoji blijft staan",
      "\U0001F600" in normalize("Klaar \U0001F600.", strip_html=False))
check("lege invoer", normalize("") == "")

# --------------------------------------------------------------------------
# Navigatieregels: gelijk aan de oude regex, maar in lineaire tijd
# --------------------------------------------------------------------------
#
# De oude vorm stond in clean.py en is exponentieel; hij staat hier nog een
# keer, om tegen te ijken. Alleen op korte invoer, want op lange invoer is dat
# precies het probleem dat we hebben opgelost.
import itertools  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

OUD = re.compile(r"^\s*(?:[\w\s]{1,25}\s*[|>›]\s*){2,}[\w\s]{1,25}\s*$")

vast = [
    ("kruimelpad met pijpen", "Home | Nieuws | Sport", True),
    ("kruimelpad met groter-dan", "Start > Producten > Fiets", True),
    ("kruimelpad met chevron", "A › B › C", True),
    ("twee segmenten is geen menu", "Home | Nieuws", False),
    ("gewone zin met een pijp", "De waarde is 3 | 4 en dat klopt niet, want.", False),
    ("segment te lang", "Home | " + "w" * 26 + " | Nieuws", False),
    ("lege segmenten", "Home || Nieuws | Sport", False),
    ("leesteken in een segment", "Home | Nieuws. | Sport", False),
    ("spaties rond de scheiding", "  Home  |  Nieuws  |  Sport  ", True),
    ("lege regel", "", False),
]
for naam, regel, verwacht in vast:
    check(f"nav: {naam}", is_navigatieregel(regel) is verwacht, repr(regel))
    check(f"nav gelijk aan oud: {naam}",
          is_navigatieregel(regel) == bool(OUD.match(regel)), repr(regel))

# En dan willekeurig, want de vaste gevallen zijn de gevallen waar we al aan
# dachten. Korte regels, zodat de oude vorm ze nog aankan.
random.seed(7)
stukken = ["Home", "a", "ab cd", "w" * 26, "", " ", "Nieuws.", "3", "_x", "é"]
afwijkend = []
for n in (2, 3, 4):
    for combinatie in itertools.product(stukken, repeat=n):
        for scheiding in ("|", " > ", "›"):
            regel = scheiding.join(combinatie)
            if is_navigatieregel(regel) != bool(OUD.match(regel)):
                afwijkend.append(regel)
check("nav gelijk aan oud op alle korte combinaties",
      not afwijkend, f"{len(afwijkend)} afwijkingen: {afwijkend[:3]}")

# De meting die de terugval bewaakt. Dit is de vorm waar de run van 25-08 op
# vastliep: twaalf segmenten kostte de oude regex 11,3 seconden.
zwaar = "ab cd | " * 24 + "ef."
t0 = time.perf_counter()
is_navigatieregel(zwaar)
duur = time.perf_counter() - t0
check("nav: 24 segmenten onder 1 ms", duur < 1e-3, f"{duur*1e6:.0f} us")

# --------------------------------------------------------------------------
# Vondsten uit de keuring van 14-09-2026
# --------------------------------------------------------------------------
from src.data.clean import (herstel_leestekens, sjabloongaten,  # noqa: E402
                            strip_publicatieblad, strip_wikitext)
from src.data.werker_shard import herlabel  # noqa: E402

for ruw, verwacht in [
    ("het rapport 'Rechtsbijstand' van het WODC", "het rapport 'Rechtsbijstand' van het WODC"),
    ("the final 'Star Wars' film", "the final 'Star Wars' film"),
    ("a separate .py file", "a separate .py file"),
    ("in 't bos", "in 't bos"),
    ("twee auto 's", "twee auto's"),
    ("bij Dienst Toeslagen .", "bij Dienst Toeslagen."),
    ("Europese Unie (EU) ;", "Europese Unie (EU);"),
    ("wacht ...", "wacht..."),
]:
    uit = herstel_leestekens(ruw)
    check(f"leestekens: {ruw!r}", uit == verwacht, repr(uit))

wiki = ("Tekst.\n[https://www.esa.int/x ESA website]\n[https://example.org]\n"
        "<!--\nBefore you add a new external link here, please")
uit = strip_wikitext(wiki)
check("wikitext: externe link houdt label, commentaar weg",
      uit == "Tekst.\nESA website", repr(uit))

kapot = ("De christen-democratische  (de partij van ) heeft volgens exitpolls de "
         "deelstaatverkiezingen in  gewonnen, meldt de . De  verloor enigszins.")
check("sjabloongaten: kapot wikinews-bericht boven de drempel",
      sjabloongaten(kapot) >= 3, f"{sjabloongaten(kapot):.1f}")
check("sjabloongaten: gewone zin nul",
      sjabloongaten("De CDU heeft de verkiezingen in Saarland gewonnen.") == 0)

eur = ("L_2005146NL.01001101.xml\n\n 10.6.2005\n\n NL\n\n Publicatieblad van de "
       "Europese Unie\n\n L 146/11\n\n VERORDENING (EG) Nr. 877/2005 VAN DE COMMISSIE")
uit = strip_publicatieblad(eur)
check("eurlex: kop weg, titel blijft",
      uit.startswith("VERORDENING (EG) Nr. 877/2005"), repr(uit[:40]))

for docid, bron in [("gmb-2025-146251", "gemeenteblad"), ("kst-25066-11", "kamerstukken"),
                    ("BWBR0001840", "wetten"), ("ECLI:NL:TGZCTG:2020:213", "koop_overig")]:
    doc = herlabel({"source": "wetten", "id": docid, "license": "pd-art11-aw"})
    check(f"herlabel {docid}", doc["source"] == bron, doc["source"])

# Tweede ronde van 14-09-2026: koppen en staarten per bron
from src.data.clean import (strip_engelse_staart, strip_gutenberg,  # noqa: E402
                            strip_justel, strip_lesmateriaal, strip_parlement,
                            strip_pubmed, strip_staatsblad)

check("entiteiten: ndash en mdash",
      normalize("1868 &ndash; 1921 &mdash; klaar &foo;", strip_html=False)
      == "1868 – 1921 — klaar &foo;", repr(normalize("1868 &ndash; 1921 &mdash; klaar &foo;", strip_html=False)))

justel = ("Naar boven\n\n Titel\n\n 2010011144\n\n 26 MAART 2010. - Ministerieel besluit tot wijziging\n\n"
          " Bron: Economie\n Publicatie: 7 april 2010\n\n Inhoudstafel\n Art. 1-2\n\n Tekst\n"
          " Artikel 1. De tekst van het besluit.\n\n Links\n Link kopiëren\n\n Gebruiksvoorwaarden\n\n FOD Justitie")
uit = strip_justel(justel)
check("justel: titel en tekst blijven, navigatie weg",
      uit == "26 MAART 2010. - Ministerieel besluit tot wijziging\n\nArtikel 1. De tekst van het besluit.", repr(uit))

stb = "Staatsblad\n\nvan het Koninkrijk der Nederlanden\n\nSTB10431 Jaargang 2006 2006 397 Besluit van 29 augustus 2006"
uit = strip_staatsblad(stb).strip()
check("staatsblad: kop en nummerregel weg", uit == "Besluit van 29 augustus 2006", repr(uit))

kvr = ("2 Vergaderjaar 2006-2007 Aanhangsel van de Handelingen Vragen gesteld door de leden der Kamer, "
       "met de daarop door de regering gegeven antwoorden\n\nKVR27790 2006-2007 1237 2060709890 Vragen van het lid")
uit = strip_parlement(kvr)
check("kamervragen: vergaderjaar, aanhangsel en KVR-regel weg", uit == "Vragen van het lid", repr(uit))

wiki_en = "Titel\n\n" + "Tekst van het artikel. " * 20 + "\n\nReferences\n\nExternal links\n\nClub profile"
uit = strip_engelse_staart(wiki_en)
check("engelse staart: afgeknipt bij References", uit.endswith("artikel."), repr(uit[-30:]))

gb = "Produced by Luiz Antonio de Souza and PG Distributed\nProofreaders\n\nCHRISTIANITY\n\nAND ISLAM"
check("gutenberg: dankregel weg", strip_gutenberg(gb) == "CHRISTIANITY\n\nAND ISLAM", repr(strip_gutenberg(gb)))

pm = "varies from 10 to 20 months \\[[@B1]\\]. Several \\[[@B2]-[@B8]\\] studies.\n::: {#T3 .table-wrap}\nTabel"
uit = strip_pubmed(pm)
check("pubmed: citaties en blokregels weg", uit == "varies from 10 to 20 months. Several studies.\nTabel", repr(uit))

lt = ("9.6: Safety\nThis action is not available.\n" + "Echte uitleg. " * 30
      + "\nContributors and Attributions\nCC licensed content, Original")
uit = strip_lesmateriaal(lt)
check("lesmateriaal: knoptekst en attributiestaart weg",
      "not available" not in uit and "Contributors" not in uit, repr(uit[-40:]))

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
