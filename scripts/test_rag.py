"""Bewaakt de zoekkant van de RAG: knippen, opslaan, indexeren, vinden, en de
controle die verzonnen antwoorden tegenhoudt.

Het model zit hier bewust niet in. Dat kost een GPU en een checkpoint, en het
maakt van een test die in twee seconden draait een test die niemand nog draait.
Wat hier wel in zit is alles waar een stille fout in kan sluipen: een passage
die middenin een woord ophoudt, een blok dat het verkeerde record teruggeeft,
een hashbotsing die de postinglijst van een ander woord oplevert, en een
antwoord met een verzonnen getal dat er toch doorheen komt.
"""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.blokstore import BlokLezer, BlokSchrijver     # noqa: E402
from src.rag.bouw_index import SegmentSchrijver, term_hash  # noqa: E402
from src.rag.motor import getallen, verankering            # noqa: E402
from src.rag.tekst import passages, woorden, zonder_stopwoorden  # noqa: E402
from src.rag.zoek import Zoeker, context                   # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


# --------------------------------------------------------------------------
print("\n-- woorden en passages --")

check("koppelteken blijft heel",
      "niet-ontvankelijk" in woorden("Het beroep is niet-ontvankelijk."),
      str(woorden("Het beroep is niet-ontvankelijk.")))
check("accenten blijven staan", woorden("café") == ["café"], str(woorden("café")))
check("hoofdletters weg", woorden("De RECHTBANK") == ["de", "rechtbank"])
check("stopwoorden eruit",
      zonder_stopwoorden(woorden("wat is de hoofdstad van Peru")) == ["hoofdstad", "peru"],
      str(zonder_stopwoorden(woorden("wat is de hoofdstad van Peru"))))
check("alleen stopwoorden: dan toch alles",
      zonder_stopwoorden(["de", "het"]) == ["de", "het"])

alinea = "Dit is een zin over onderwerp {0}. Nog een zin over {0}. En een derde."
tekst = "\n\n".join(alinea.format(i) for i in range(40))
stukken = passages(tekst, doel=800, maximum=1200)
check("passages blijven onder het maximum",
      all(len(p) <= 1200 for p in stukken), str([len(p) for p in stukken]))
check("passages zijn er meer dan een", len(stukken) > 3, str(len(stukken)))
check("geen woord doormidden",
      all(not p.endswith(" ") and " " in p for p in stukken))
check("overlap: elke passage begint met het slot van de vorige",
      any(stukken[0].split(".")[-2].strip()[:20] in stukken[1] for _ in [0]),
      repr(stukken[1][:40]))
check("kort document blijft heel", passages("Een korte zin.") == ["Een korte zin."])
check("leeg document geeft niets", passages("   ") == [])

# --------------------------------------------------------------------------
print("\n-- blokstore --")

tmp = Path(tempfile.mkdtemp(prefix="boterham-rag-"))
try:
    with BlokSchrijver(tmp / "p", blokgrootte=7) as w:
        for i in range(50):
            w.schrijf({"i": i, "t": f"regel {i}\nmet een\nechte alinea"})
    lezer = BlokLezer(tmp / "p")
    check("aantal records klopt", len(lezer) == 50, str(len(lezer)))
    check("record 0", lezer.haal(0)["i"] == 0)
    check("record over een blokgrens", lezer.haal(29)["i"] == 29)
    check("regeleindes overleven", "\n" in lezer.haal(13)["t"])
    fout = False
    try:
        lezer.haal(50)
    except IndexError:
        fout = True
    check("buiten bereik geeft IndexError", fout)

    # ----------------------------------------------------------------------
    print("\n-- index en zoeken --")

    docs = [
        {"id": "d1", "source": "wikipedia", "license": "cc-by-sa-4.0",
         "url": "https://nl.wikipedia.org/wiki/Aardappel",
         "text": "Aardappel\n\nDe aardappel is een knolgewas dat oorspronkelijk "
                 "uit de Andes komt. De plant werd in de zestiende eeuw naar "
                 "Europa gebracht."},
        {"id": "d2", "source": "rechtspraak", "license": "pd-art11-aw",
         "url": "https://data.rechtspraak.nl/x", "date": "",
         "text": "Proceskosten\n\nDe rechtbank verklaart het beroep ongegrond "
                 "en veroordeelt eiser in de proceskosten van 1.050 euro."},
        {"id": "d3", "source": "handelingen", "license": "pd-art11-aw",
         "url": "https://repository.overheid.nl/y",
         "text": "Hamerstuk\n\nEen hamerstuk is een wetsvoorstel waarover de "
                 "Kamer niet meer debatteert omdat er geen bezwaren zijn."},
    ]
    seg = SegmentSchrijver(tmp / "idx" / "seg" / "proef-00")
    for d in docs:
        seg.voeg_toe(d)
    stand = seg.sluit()
    check("segment telt drie documenten", stand["documenten"] == 3, str(stand["documenten"]))
    check("segment heeft postings", stand["postings"] > 20, str(stand["postings"]))

    z = Zoeker(tmp / "idx")
    check("zoeker ziet alle passages", z.n == stand["passages"], f"{z.n}")

    t = z.zoek("Waar komt de aardappel vandaan?", k=3)
    check("aardappelvraag vindt het aardappeldocument",
          t and t[0].doc_id == "d1", t[0].doc_id if t else "niets")
    check("bron en licentie komen mee",
          t and t[0].bron == "wikipedia" and t[0].licentie == "cc-by-sa-4.0")

    t = z.zoek("hoeveel proceskosten", k=3)
    check("proceskostenvraag vindt de uitspraak",
          t and t[0].doc_id == "d2", t[0].doc_id if t else "niets")

    check("onbekend woord geeft niets", z.zoek("kwarkfluweel", k=3) == [])
    check("lege vraag geeft niets", z.zoek("   ", k=3) == [])

    t = z.zoek("hamerstuk", k=3, bronnen={"wikipedia"})
    check("bronfilter werkt", all(x.bron == "wikipedia" for x in t), str(len(t)))

    # Een botsing kan niet worden nagebootst zonder de hash te forceren, maar
    # de terugleescontrole moet wel echt gebeuren: een woord dat niet in het
    # segment staat mag nooit de rij van een ander woord teruggeven.
    s = z.segmenten[0]
    check("term_index vindt een bestaand woord", s.term_index("aardappel") is not None)
    check("term_index vindt een onbestaand woord niet",
          s.term_index("aardappelen-met-jus") is None)
    check("hash is stabiel", term_hash("aardappel") == term_hash("aardappel"))

    ctx, gebruikt = context(z.zoek("aardappel proceskosten hamerstuk", k=5), budget=200)
    check("context blijft binnen het budget", len(ctx) <= 400, str(len(ctx)))
    check("alleen gebruikte treffers komen terug", len(gebruikt) >= 1)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

# --------------------------------------------------------------------------
print("\n-- verankering: houdt verzonnen antwoorden tegen --")

CTX = ("De rechtbank verklaart het beroep ongegrond en veroordeelt eiser in de "
       "proceskosten van 1.050 euro.")

# Een idf zoals de index hem geeft: veelvoorkomende woorden wegen licht,
# zeldzame zwaar. De echte komt uit Zoeker.idf over het hele corpus.
GEWOON = {"bedragen", "euro", "rechtbank", "beroep", "heette", "woonde"}
IDF = (lambda w: 0.5 if w in GEWOON else 8.0)

f, _ = verankering("1.050 euro", CTX, IDF)
check("letterlijk antwoord is verankerd", f >= 0.8, f"{f:.2f}")

f, mist = verankering("De proceskosten bedragen 1.050 euro.", CTX, IDF)
check("herformulering met een gewoon werkwoord mag", f >= 0.8, f"{f:.2f} {mist}")

f, _ = verankering("De proceskosten bedragen 1.050 euro.", CTX)
check("zonder idf is diezelfde zin strenger beoordeeld", f < 0.8, f"{f:.2f}")

f, mist = verankering("2.500 euro", CTX, IDF)
check("verzonnen bedrag wordt afgekeurd", f == 0.0, str(mist))

f, mist = verankering("De advocaat heette Jansen en woonde in Zwolle.", CTX, IDF)
check("verzonnen namen worden afgekeurd", f < 0.8, f"{f:.2f} {mist}")

f, _ = verankering("1050 euro", CTX, IDF)
check("1050 en 1.050 zijn hetzelfde getal", f >= 0.8, f"{f:.2f}")

check("getallen worden genormaliseerd",
      getallen("1.050 en 12,5") == {"1050", "125"}, str(getallen("1.050 en 12,5")))

f, _ = verankering("Ja.", CTX, IDF)
check("een kaal ja wordt niet afgekeurd", f == 1.0, f"{f:.2f}")

f, mist = verankering("Ja, 2.500 euro.", CTX, IDF)
check("maar een ja met een verzonnen getal wel", f == 0.0, str(mist))

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
