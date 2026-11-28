"""Controleert de omzetting van instructievoorbeelden en de licentiekeuze bij publicatie.

Wat hier fout kan gaan en niet opvalt: een voorbeeld dat onder de verkeerde
licentie naar buiten gaat, een gesprek waarvan een beurt wegvalt, of een
document met een niet-open licentie dat toch meegaat. Draait zonder corpus.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.common import licentiecode  # noqa: E402
from src.data.publiceer_hf import (berichten, licentie_van_document,  # noqa: E402
                                   licentie_van_voorbeeld, reden_om_over_te_slaan)
from src.prompt import dialoog  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


# Gesprekken
v = dialoog("Wat is 2 + 2?", "4", denken="Twee plus twee.")
m, d = berichten(v["prompt"], v["antwoord"])
check("een beurt", [x["role"] for x in m] == ["user", "assistant"], m)
check("vraag zonder tokens", m[0]["content"] == "Wat is 2 + 2?", repr(m[0]["content"]))
check("antwoord zonder denken en eindtoken", m[1]["content"] == "4", repr(m[1]["content"]))
check("denken apart", d == "Twee plus twee.", repr(d))

v = dialoog("En keer drie?", "12", eerder=[("Wat is 2 + 2?", "4"), ("Klopt dat?", "Ja.")])
m, d = berichten(v["prompt"], v["antwoord"])
check("drie beurten", [x["role"] for x in m] == ["user", "assistant"] * 3, [x["role"] for x in m])
check("eerdere antwoorden zonder eindtoken", m[1]["content"] == "4" and m[3]["content"] == "Ja.",
      [x["content"] for x in m])
check("geen denken", d == "")

meerregelig = dialoog("Regel een\n\nRegel twee", "Antwoord\nmet twee regels")
m, _ = berichten(meerregelig["prompt"], meerregelig["antwoord"])
check("witregels blijven", m[0]["content"] == "Regel een\n\nRegel twee", repr(m[0]["content"]))
check("regels in antwoord blijven", m[1]["content"] == "Antwoord\nmet twee regels")

# Licenties van voorbeelden
per_doc = {"doab_en:abc.1": "cc-by-4.0"}
gevallen = [
    ({"bron": "rechtspraak", "groep": "rechtspraak:ECLI:NL:X:1", "taak": "extractief"},
     ("pd-art11-aw", "ECLI:NL:X:1")),
    ({"bron": "doab_en", "groep": "doab_en:doab_en:abc.1", "taak": "extractief"},
     ("cc-by-4.0", "doab_en:abc.1")),
    ({"bron": "doab_en", "groep": "doab_en:doab_en:onbekend", "taak": "extractief"},
     ("", "doab_en:onbekend")),
    ({"bron": "gegenereerd", "taak": "meerkeuze"}, ("cc-by-sa-4.0", "")),
    ({"bron": "gegenereerd", "taak": "som"}, ("cc-by-4.0", "")),
    ({"bron": "gegenereerd", "taak": "iets nieuws"}, ("", "")),
    ({"bron": "eurlex", "groep": "eurlex:8368", "taak": "vertalen"}, ("eu-reuse", "")),
    ({"bron": "dolly", "groep": "dolly:12", "taak": "gesprek"}, ("cc-by-sa-3.0", "12")),
    ({"bron": "handgeschreven:handmatig", "groep": "kennis:x:y", "taak": "kennis"},
     ("cc-by-4.0", "")),
]
for voorbeeld, verwacht in gevallen:
    uit = licentie_van_voorbeeld(voorbeeld, per_doc)
    check(f"licentie {voorbeeld['bron']}/{voorbeeld['taak']}", uit == verwacht, uit)

# Documenten
check("centrale tabel gaat voor", licentie_van_document(
    {"license": "pd-art11-aw"}, "kamervragen") == "pd-art15b-aw")
check("wikiwijs per document", licentie_van_document(
    {"license": "cc-by-30"}, "wikiwijs") == "cc-by-3.0")
check("spelling", licentiecode("cc0") == "cc0-1.0")
check("examens niet open", reden_om_over_te_slaan({}, "cvte-bronvermelding-ongewijzigd"))
check("onbekend niet open", reden_om_over_te_slaan({}, ""))
check("conflict eruit", reden_om_over_te_slaan(
    {"meta": {"licentie_conflict": True}}, "cc-by-sa-4.0"))
check("gewoon document mee", reden_om_over_te_slaan({"meta": {}}, "cc-by-sa-4.0") is None)

print("\nalles goed" if ok else "\nER GING IETS MIS")
sys.exit(0 if ok else 1)
