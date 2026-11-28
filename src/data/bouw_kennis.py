"""Basiskennis en identiteit: de vragen die iedereen als eerste stelt.

Waarom dit bestaat
------------------
Alles wat we tot nu toe maken is afgeleid uit documenten. Dat werkt voor
leesbegrip, samenvatten en rekenen, maar er is een categorie vragen waar geen
document een antwoord op geeft:

    "Wie ben jij?"  "Wie heeft je gemaakt?"  "Waarom besta je?"
    "Wat is ToetsChecker?"  "Wat is een priemgetal?"  "Wat is de hoofdstad van
    Portugal?"  "Welke talen worden er in België gesproken?"

De eerste vier zijn feiten over dit project die nergens anders bestaan. De
laatste drie zijn algemene kennis die in het corpus wel érgens staat, maar
verspreid over een miljoen documenten en zelden als een kant-en-klaar antwoord.
Een model van 100M parameters dat 2 miljard tokens heeft gezien pikt dat niet
vanzelf op, en het eerste wat een gebruiker doet is precies dit vragen.

Overfitten, en waarom dat hier wél mag
--------------------------------------
Op deze set wordt bewust harder getraind dan op de rest (`--herhaal`). Bij
leesbegrip is memoriseren de vijand: het model moet de tekst lezen die erbij
staat. Bij "wie heeft je gemaakt" is memoriseren precies de bedoeling, want er
is één goed antwoord en dat staat nergens anders.

De prijs is dat het model deze antwoorden ook geeft als er niet naar gevraagd
is. Dat wordt tegengegaan door elk feit in tientallen vraagvormen aan te bieden
in plaats van één keer honderd keer: dan leert het model het antwoord op de
vraag en niet een zin die hij altijd moet opdreunen.

Zelf toevoegen
--------------
`data/kennis/*.jsonl`, één feit per regel:

    {"vraag": "Wat is de hoofdstad van Portugal?",
     "antwoord": "Lissabon.",
     "denken": "Portugal ligt in Zuid-Europa, de hoofdstad is Lissabon.",
     "aliassen": ["Hoofdstad Portugal?"],
     "onderwerp": "landen",
     "bron": "corpus"}

`vraag`, `antwoord` en `bron` zijn verplicht. `denken` is de redenering die
tussen de denktokens komt; laat je hem weg, dan maakt de generator er een uit
het antwoord. `aliassen` zijn extra manieren waarop iemand *dezelfde* vraag kan
stellen, en `onderwerp` is voor de rapportage.

Let op bij aliassen: een verwante vraag is geen alias. "Is Vlaams een taal?"
onder "Welke talen worden er in België gesproken?" traint het model op een
antwoord dat die vraag niet beantwoordt, en dat zie je in geen enkele score
terug.

Draaien:

    python -m src.data.bouw_kennis --herhaal 12
    python -m src.data.bouw_kennis --streng      # weigert bron="concept"
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.common import write_jsonl  # noqa: E402
from src.prompt import dialoog  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KENNIS_DIR = ROOT / "data" / "kennis"
UIT_DIR = ROOT / "data" / "instructie"


# --------------------------------------------------------------------------
# Vraagvormen
# --------------------------------------------------------------------------
#
# Zelfde redenering als bij de 978 vraagvormen van bouw_instructie: één vaste
# formulering leert het model die zin herkennen. Hier is dat extra riskant,
# want juist deze antwoorden worden hard ingeslepen.

# Aanhef en slot rond de vraag zelf. De vraag blijft staan zoals hij in het
# bestand staat; hier komt alleen de omlijsting bij die een mens er ook omheen
# zet.
_AANHEF = ["", "", "", "", "", "", "",
           "Hoi, ", "Hallo. ", "Even een vraag: ", "Ik ben benieuwd: ",
           "Kun je me iets vertellen: ", "Vraagje. ", "Zeg, ",
           "Ik vroeg me af: "]

_SLOT = ["", "", "", "", "", "",
         " Kort antwoord graag.", " Leg het kort uit.",
         " Antwoord in één zin.", " Kun je dat uitleggen?"]


def _varieer(vraag: str, rng: random.Random) -> str:
    """De vraag met een aanhef en eventueel een slotzin eromheen."""
    aanhef = rng.choice(_AANHEF)
    if aanhef and vraag[:1].isupper() and not vraag[:1].isdigit():
        # "Hoi, wat is een priemgetal?" leest beter dan "Hoi, Wat is ...".
        vraag = vraag[0].lower() + vraag[1:] if aanhef.endswith((", ", ": ")) else vraag
    return f"{aanhef}{vraag}{rng.choice(_SLOT)}"


# --------------------------------------------------------------------------
# Denkstappen
# --------------------------------------------------------------------------

_DENK_UIT_ANTWOORD = [
    "De vraag gaat over {onderwerp}. {antwoord}",
    "Dit weet ik: {antwoord}",
    "Even nagaan wat er gevraagd wordt. {antwoord}",
    "{antwoord} Dat is wat er gevraagd wordt.",
]


def _denken_voor(feit: dict, rng: random.Random) -> str:
    """De redenering tussen de denktokens.

    Staat er een `denken` in het bestand, dan die. Anders eentje die uit het
    antwoord is opgebouwd. Dat laatste is bewust mager: een verzonnen
    redenering die meer beweert dan het antwoord zou het model leren
    onderbouwingen te verzinnen, en dat is precies het tegenovergestelde van
    wat deze set moet doen.
    """
    if feit.get("denken"):
        return feit["denken"]
    onderwerp = feit.get("onderwerp") or "algemene kennis"
    return rng.choice(_DENK_UIT_ANTWOORD).format(
        onderwerp=onderwerp, antwoord=feit["antwoord"].rstrip())


# --------------------------------------------------------------------------
# Lezen en bouwen
# --------------------------------------------------------------------------

BRONNEN = {"corpus", "handmatig", "concept"}


def lees_feiten(map_pad: Path | None = None, streng: bool = False) -> list[dict]:
    """Alle feiten uit data/kennis/*.jsonl, met een controle per regel.

    Met `streng` gaan de feiten die nog op `bron: concept` staan er niet in.
    Dat is de stand die je wilt op het moment dat de dataset gepubliceerd
    wordt: dan is elke regel door een mens nagelopen of uit het corpus te
    bevestigen.
    """
    map_pad = map_pad or KENNIS_DIR
    bestanden = sorted(map_pad.glob("*.jsonl"))
    if not bestanden:
        raise SystemExit(f"Geen bestanden in {map_pad}.")

    feiten: list[dict] = []
    gezien: set[str] = set()
    for pad in bestanden:
        for nr, regel in enumerate(pad.read_text(encoding="utf-8").splitlines(), 1):
            regel = regel.strip()
            if not regel or regel.startswith("//"):
                continue
            try:
                feit = json.loads(regel)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{pad.name}:{nr} is geen geldige JSON: {e}")
            if not feit.get("vraag") or not feit.get("antwoord"):
                raise SystemExit(f"{pad.name}:{nr} mist 'vraag' of 'antwoord'")
            # Regels die nog op TODO staan gaan er niet in. Beter een feit
            # missen dan het model "TODO: schrijf hier..." laten antwoorden op
            # de vraag wie zijn maker is.
            if feit["vraag"].startswith("TODO-") or feit["antwoord"].startswith("TODO"):
                continue
            bron = feit.get("bron")
            if bron not in BRONNEN:
                raise SystemExit(
                    f"{pad.name}:{nr} heeft geen geldige 'bron' "
                    f"(gekozen uit {sorted(BRONNEN)}). Zonder herkomst hoort een "
                    f"feit niet in een dataset die op herkomst zijn claim baseert.")
            if streng and bron == "concept":
                continue
            # Een alias is een ándere manier om dezelfde vraag te stellen, en
            # niet een verwante vraag. Dat onderscheid is bij het schrijven
            # makkelijk kwijt te raken: onder "Welke talen worden er in België
            # gesproken?" stond eerst "Is Vlaams een taal?" als alias, en dan
            # traint het model op een antwoord dat die vraag niet beantwoordt.
            # Dat is de vorm van fout die je in een score nooit terugziet.
            for alias in feit.get("aliassen") or []:
                if re.sub(r"\W+", "", alias.lower()) == re.sub(r"\W+", "", feit["vraag"].lower()):
                    raise SystemExit(f"{pad.name}:{nr} heeft een alias die "
                                     f"gelijk is aan de vraag zelf")
            sleutel = re.sub(r"\W+", "", feit["vraag"].lower())
            if sleutel in gezien:
                # Twee keer dezelfde vraag met verschillende antwoorden is de
                # ene fout die deze set niet mag hebben: dan traint het model op
                # tegenstrijdigheden over zichzelf.
                raise SystemExit(f"{pad.name}:{nr} stelt een vraag die al bestaat: "
                                 f"{feit['vraag']!r}")
            gezien.add(sleutel)
            feit.setdefault("bestand", pad.stem)
            feiten.append(feit)
    return feiten


def bouw(herhaal: int = 12, seed: int = 20260817, uit_pad: Path | None = None,
         map_pad: Path | None = None, streng: bool = False) -> Path:
    rng = random.Random(seed)
    feiten = lees_feiten(map_pad, streng=streng)

    voorbeelden: list[dict] = []
    per_onderwerp: Counter[str] = Counter()
    per_bron: Counter[str] = Counter()
    for feit in feiten:
        per_bron[feit["bron"]] += 1
        vragen = [feit["vraag"]] + list(feit.get("aliassen") or [])
        onderwerp = feit.get("onderwerp") or feit["bestand"]
        for i in range(herhaal):
            # Rouleren over de aliassen in plaats van willekeurig trekken, zodat
            # een feit met drie formuleringen ze alle drie even vaak gebruikt.
            # Willekeurig trekken geeft bij twaalf herhalingen makkelijk een
            # scheve verdeling, en dan is één formulering weer dominant.
            vraag = _varieer(vragen[i % len(vragen)], rng)
            v = dialoog(vraag, feit["antwoord"], denken=_denken_voor(feit, rng))
            v["taak"] = "kennis"
            v["onderwerp"] = onderwerp
            # De herkomst gaat mee tot in het trainingsvoorbeeld, niet alleen
            # in het bronbestand. Zo is elke regel in de gepubliceerde dataset
            # zelf te filteren op herkomst, zonder terug te hoeven naar
            # data/kennis/.
            v["bron"] = f"handgeschreven:{feit['bron']}"
            # Twaalf formuleringen van hetzelfde feit horen niet aan
            # weerszijden van de val-split te belanden: dan meet de val-loss
            # of het model de vraag herkent en niet of het het feit kent.
            v["groep"] = f"kennis:{feit['bestand']}:{feit['vraag']}"
            voorbeelden.append(v)
        per_onderwerp[onderwerp] += herhaal

    rng.shuffle(voorbeelden)
    UIT_DIR.mkdir(parents=True, exist_ok=True)
    pad = Path(uit_pad) if uit_pad else UIT_DIR / "kennis.jsonl.gz"
    write_jsonl(pad, voorbeelden)

    print(f"{len(feiten):,} feiten x {herhaal} = {len(voorbeelden):,} voorbeelden "
          f"in {pad}")
    zonder_denken = sum(1 for f in feiten if not f.get("denken"))
    print(f"  {len(feiten) - zonder_denken:,} feiten met een eigen redenering, "
          f"{zonder_denken:,} met een afgeleide")

    print("\n  per herkomst:")
    for bron, n in per_bron.most_common():
        print(f"    {bron:<12}{n:>6,}")
    if per_bron.get("concept"):
        print(f"\n  LET OP: {per_bron['concept']:,} feiten staan nog op "
              f"bron='concept' en zijn dus niet door een mens nagelopen.\n"
              f"  Loop ze na en zet ze op 'dan' of 'corpus', of draai met "
              f"--streng om ze eruit te laten.")

    print("\n  per onderwerp:")
    for onderwerp, n in per_onderwerp.most_common():
        print(f"    {onderwerp:<24}{n:>7,}")

    print("\n  voorbeeld:")
    v = voorbeelden[0]
    toon = ("    " + (v["prompt"] + v["antwoord"]).replace("\n", "\n    "))
    # De Windowsconsole staat standaard op cp1252 en klapt op een × of een π,
    # en die staan in de wiskundefeiten. Het bestand is dan al geschreven, dus
    # het zou een crash zijn ná het werk: het vervelendste soort.
    print(toon.encode(sys.stdout.encoding or "utf-8", errors="replace")
              .decode(sys.stdout.encoding or "utf-8", errors="replace"))
    return pad


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Basiskennis en identiteit")
    p.add_argument("--herhaal", type=int, default=12,
                   help="hoe vaak elk feit terugkomt, in wisselende vraagvormen")
    p.add_argument("--uit", default=None)
    p.add_argument("--map", default=None, help="andere map met kennisbestanden")
    p.add_argument("--streng", action="store_true",
                   help="feiten die nog op bron='concept' staan overslaan")
    a = p.parse_args()
    bouw(herhaal=a.herhaal, uit_pad=a.uit, streng=a.streng,
         map_pad=Path(a.map) if a.map else None)
