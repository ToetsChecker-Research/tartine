"""Controleert dat de datasheet over het hele corpus gaat, niet over een ronde.

De eigenschap waar het om gaat: een aanvulbouw laat de bestaande shards staan
en rapporteert alleen over het nieuwe deel. Wordt de datasheet uit dat ene
rapport geschreven, dan beschrijft hij een kwart van de dataset en klopt het
bewijsstuk niet meer met het bewezene. Dat is op 15-09-2026 gebeurd en het viel
pas een dag later op, want niets in de keten merkt het.

Getest op losse rapporten in een tijdelijke map, dus dit draait in een seconde
en heeft geen corpus nodig.
"""
import json
import sys
import pathlib
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.build_corpus import voeg_rapporten_samen  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


VOL = {
    "documenten": 10, "tekens": 100, "shards": 2, "duur_seconden": 5.0,
    "bronnen": {"x": {"ingelezen": 20, "definitief": 10, "tekens": 100}},
    "licenties": {"x": "cc-by-4.0"},
    "kwaliteit": {"x": {"te_kort": 5}},
    "decontaminatie": {"actief": True, "gecontroleerd": 20, "verwijderd": 1,
                       "index_ngrammen": 7, "benchmarks": ["a"]},
    "pii": {"x": {"email": 3}},
}
AANVULLING = {
    "documenten": 10, "tekens": 75, "shards": 3, "duur_seconden": 2.0,
    "bronnen": {"x": {"ingelezen": 8, "definitief": 5, "tekens": 50},
                "y": {"ingelezen": 5, "definitief": 5, "tekens": 25}},
    "licenties": {"y": "cc0-1.0"},
    "kwaliteit": {"x": {"te_kort": 2}},
    "decontaminatie": {"actief": True, "gecontroleerd": 13, "verwijderd": 2,
                       "index_ngrammen": 9, "benchmarks": ["a", "b"],
                       "tweede_ronde": {"reden": "test", "verwijderd": 1,
                                        "gecontroleerd": 5}},
    "pii": {"x": {"email": 1}, "y": {"bsn": 2}},
}


def schrijf(map_, naam, inhoud):
    pad = map_ / naam
    pad.write_text(json.dumps(inhoud), encoding="utf-8")
    return pad


tmp = pathlib.Path(tempfile.mkdtemp())
vol = schrijf(tmp, "corpus_rapport.json", VOL)
aan = schrijf(tmp, "corpus_rapport_aanvulling-20260916-1000.json", AANVULLING)

s = voeg_rapporten_samen([vol, aan])
check("documenten opgeteld", s["documenten"] == 20, f"{s['documenten']}")
check("tekens opgeteld", s["tekens"] == 175, f"{s['tekens']}")
# Niet optellen: een aanvulbouw nummert door na de bestaande shards, dus zijn
# eigen getal is al het totaal. 2 + 3 zou 5 geven en dat bestaat niet.
check("shards is het hoogste getal", s["shards"] == 3, f"{s['shards']}")
check("duur opgeteld", s["duur_seconden"] == 7.0)
check("bron in beide rondes opgeteld",
      s["bronnen"]["x"] == {"ingelezen": 28, "definitief": 15, "tekens": 150},
      str(s["bronnen"]["x"]))
check("bron die alleen in de aanvulling zit", s["bronnen"]["y"]["definitief"] == 5)
check("elke bron houdt zijn licentie",
      s["licenties"] == {"x": "cc-by-4.0", "y": "cc0-1.0"})
check("afkeurredenen opgeteld", s["kwaliteit"]["x"] == {"te_kort": 7})
check("pii opgeteld", s["pii"]["x"] == {"email": 4} and s["pii"]["y"] == {"bsn": 2})

d = s["decontaminatie"]
check("decontaminatie opgeteld",
      d["gecontroleerd"] == 33 and d["verwijderd"] == 3,
      f"{d['gecontroleerd']} gecontroleerd, {d['verwijderd']} verwijderd")
check("index is de grootste van de rondes", d["index_ngrammen"] == 9)
check("benchmarks samengevoegd zonder dubbele", d["benchmarks"] == ["a", "b"])
# `hercontroleer.py` schrijft dit achteraf bij een rapport. Het hangt aan het
# corpus en niet aan een ronde, dus het mag bij het optellen niet wegvallen.
check("tweede ronde blijft staan", d.get("tweede_ronde", {}).get("verwijderd") == 1)

check("de som per bron is het totaal",
      sum(c["definitief"] for c in s["bronnen"].values()) == s["documenten"])

een = voeg_rapporten_samen([vol])
check("een enkel rapport werkt ook", een["documenten"] == 10 and len(een["runs"]) == 1)

zonder = dict(AANVULLING,
              decontaminatie=dict(AANVULLING["decontaminatie"], actief=False))
aan2 = schrijf(tmp, "corpus_rapport_aanvulling-20260916-1100.json", zonder)
gemengd = voeg_rapporten_samen([vol, aan2])
check("een ronde zonder decontaminatie besmet het geheel",
      gemengd["decontaminatie"]["actief"] is False)

try:
    voeg_rapporten_samen([])
    check("zonder rapport stopt het", False)
except SystemExit:
    check("zonder rapport stopt het", True, "met een uitleg in plaats van een KeyError")

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
