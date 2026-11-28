"""Controleert dat de PII-stap sprekers spaart en andere namen wist.

Dit is de test die het verschil bewaakt waar de hele AVG-afweging op rust:
een Kamerlid in functie mag blijven staan, een burger die toevallig in een
debat genoemd wordt niet. Gaat die scheiding stuk, dan valt hij stil terug op
een van twee verkeerde uitersten, en dat merk je pas in het corpus.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.pii import behoud_uit, scrubber_voor  # noqa: E402

ok = True


def check(naam: str, voorwaarde: bool, detail: str = "") -> None:
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


TEKST = (
    "De heer Ziengs (VVD):\n"
    "Voorzitter, ik verwijs naar de brief van mevrouw De Bruijn-Wezeman. "
    "De klokkenluider J.P.M. van Dijk heeft ons benaderd, en de advocaat "
    "mr. Jansen bevestigde dat. Ook de heer Van Aalst sprak hierover.\n"
)

# Wat de fetcher uit de VLOS-metadata haalt: alleen wie echt aan het woord was.
# Beide naamvormen gaan mee, want VLOS levert zowel "Van Aalst" (verslagnaam)
# als "Aalst van" (achternaam, een sorteervorm).
DOC = {"meta": {"sprekers": ["Ziengs", "Van Aalst", "Aalst van",
                             "De Bruijn-Wezeman"]}}

sc = scrubber_voor("kamerdebatten")
uit = sc.scrub(TEKST, behoud_uit(DOC))
print(uit)
print("-" * 70)

check("spreker Ziengs blijft staan", "Ziengs" in uit)
check("spreker Van Aalst blijft staan", "Van Aalst" in uit)
check("spreker De Bruijn-Wezeman blijft staan", "De Bruijn-Wezeman" in uit)
check("genoemde burger van Dijk verdwijnt", "van Dijk" not in uit)
check("genoemde advocaat Jansen verdwijnt", "Jansen" not in uit)
check("er is daadwerkelijk geredigeerd", "[NAAM]" in uit)

# Zonder lijst hoort alles te sneuvelen: dat bewijst dat de uitzondering het
# verschil maakt en niet dat de regexes toevallig niets pakken.
kaal = scrubber_voor("kamerdebatten").scrub(TEKST)
check("zonder lijst verdwijnt Ziengs wel", "Ziengs" not in kaal)

# En de bron die geen sprekers meelevert mag hierdoor niet veranderen.
rs = scrubber_voor("rechtspraak").scrub("De griffier J. de Vries tekende.")
check("rechtspraak ongewijzigd streng", "de Vries" not in rs, rs.strip())

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
