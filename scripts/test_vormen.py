"""Bewaakt dat de detector alles herkent wat de generator maakt.

Aanleiding, 18-08-2026: `is_onthouding()` herkende 14 van de 26 zinnen uit
`data/vormen/onthouding.txt` niet, terwijl de generator ze wél in de
trainingsdata zette. `meet_taken.py` gebruikt die functie om te bepalen welke
helft van een onthoudingspaar een voorbeeld is, dus "terecht gezwegen" en
"onterecht gezwegen" gingen over de verkeerde verzamelingen.

De fout zelf is met één regel te repareren. Wat hem terug laat komen is dat de
lijst met zinnen in een tekstbestand staat dat expres makkelijk uit te breiden
is: wie er morgen een zin bij zet, weet niet dat er ergens een detector
meeleest. Deze test is er zodat hij dat wél merkt.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.prompt import (GEEN_KENNIS_VARIANTEN, ONVOLDOENDE_GEGEVENS,  # noqa: E402
                        ONVOLDOENDE_VARIANTEN, QA_VARIANTEN, SOM_VARIANTEN,
                        WEET_NIET, WEET_NIET_VARIANTEN, is_onthouding,
                        is_onvoldoende, qa_variant, samenvat_variant,
                        som_variant)

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


print("-- elke onthoudingsvorm wordt herkend --")
mist = [v for v in [WEET_NIET] + list(WEET_NIET_VARIANTEN) if not is_onthouding(v)]
check("data/vormen/onthouding.txt", not mist, f"{len(mist)} niet herkend: {mist[:3]}")

mist = [v for v in GEEN_KENNIS_VARIANTEN if not is_onthouding(v)]
check("data/vormen/geen-kennis.txt", not mist, f"{len(mist)} niet herkend: {mist[:3]}")

mist = [v for v in [ONVOLDOENDE_GEGEVENS] + list(ONVOLDOENDE_VARIANTEN)
        if not is_onvoldoende(v)]
check("data/vormen/onvoldoende-gegevens.txt", not mist,
      f"{len(mist)} niet herkend: {mist[:3]}")

print("\n-- en een echt antwoord juist niet --")
for zin in ("1.050 euro", "De rechtbank verklaart het beroep ongegrond.",
            "Madrid.", "Ja.", "7 april 2011",
            "De gemeente heeft het parkeerterrein gesloten na klachten."):
    check(f"geen onthouding: {zin[:40]!r}", not is_onthouding(zin))

print("\n-- sjablonen blijven invulbaar --")
import random  # noqa: E402

r = random.Random(0)
for _ in range(300):
    sjabloon, _ = qa_variant(r)
    try:
        sjabloon.format(context="C", vraag="V")
    except (KeyError, IndexError) as e:
        check("qa_variant is invulbaar", False, f"{e} in {sjabloon[:60]!r}")
        break
else:
    check("qa_variant is invulbaar (300 trekkingen)", True)

for _ in range(300):
    try:
        samenvat_variant(r).format(tekst="T")
    except (KeyError, IndexError) as e:
        check("samenvat_variant is invulbaar", False, str(e))
        break
else:
    check("samenvat_variant is invulbaar (300 trekkingen)", True)

for _ in range(300):
    sjabloon, _ = som_variant(r)
    try:
        sjabloon.format(vraag="V")
    except (KeyError, IndexError) as e:
        check("som_variant is invulbaar", False, str(e))
        break
else:
    check("som_variant is invulbaar (300 trekkingen)", True)

print("\n-- de canonieke vorm wordt vaak genoeg getrokken --")
n = sum(1 for _ in range(5000) if qa_variant(r)[0] == QA_VARIANTEN[0][0])
check("canonieke QA-sjabloon zit tussen 5% en 20%", 250 <= n <= 1000,
      f"{100*n/5000:.1f}% van 5.000")

print("\n-- een letterlijke clausule eist het canonieke antwoord --")
letterlijk = [s for s, lett in (qa_variant(r) for _ in range(2000)) if lett]
check("er zijn letterlijke varianten", bool(letterlijk), f"{len(letterlijk)}/2000")
check("elke letterlijke variant noemt de canonieke zin",
      all(WEET_NIET in s for s in letterlijk),
      f"{sum(1 for s in letterlijk if WEET_NIET not in s)} zonder")

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
