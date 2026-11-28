"""Controleert dat het gevonden tempo een herstart overleeft.

De aanleiding: een fetcher die halverwege wordt afgebroken verloor alles wat de
AIMD had uitgezocht, en begon de volgende keer weer op de startwaarde. Bij een
bron van 341.368 documenten kost dat honderden verzoeken opnieuw uitzoeken.
"""
import json
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.data.common import STATE_DIR, Throttle, tempo_bewaren, tempo_laden  # noqa: E402

ok = True
BRON = "_test_bron"


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


# 1. Schrijven en teruglezen.
tempo_bewaren(BRON, 12.5, 1000, 3)
check("tempo teruggelezen", tempo_laden(BRON) == 12.5, str(tempo_laden(BRON)))

# 2. Een verse Throttle pakt het op in plaats van de startwaarde.
t = Throttle(start_rps=3.0, bron=BRON)
check("throttle begint op het onthouden tempo", t.rps == 12.5, f"{t.rps}")

# 3. Zonder bron verandert er niets aan het oude gedrag.
t2 = Throttle(start_rps=3.0)
check("zonder bron gewoon de startwaarde", t2.rps == 3.0, f"{t2.rps}")

# 4. Een weigering wordt meteen vastgelegd, niet pas over 200 verzoeken.
t.geweigerd()
check("429 halveert en wordt bewaard", abs(tempo_laden(BRON) - 6.25) < 0.01,
      f"{tempo_laden(BRON)}")

# 5. Het onthouden tempo blijft binnen de grenzen.
tempo_bewaren(BRON, 999.0, 1, 0)
check("boven max_rps wordt afgekapt", Throttle(start_rps=3.0, max_rps=25.0,
                                               bron=BRON).rps == 25.0)
tempo_bewaren(BRON, 0.001, 1, 0)
check("onder min_rps wordt opgetrokken", Throttle(start_rps=3.0, min_rps=0.5,
                                                  bron=BRON).rps == 0.5)

# 6. Een kapot bestand mag niets slopen.
pad = STATE_DIR / "tempo.json"
bewaard = pad.read_text(encoding="utf-8")
pad.write_text("{niet eens json", encoding="utf-8")
check("kapot bestand geeft None", tempo_laden(BRON) is None)
check("kapot bestand breekt Throttle niet", Throttle(start_rps=3.0, bron=BRON).rps == 3.0)
pad.write_text(bewaard, encoding="utf-8")

# Opruimen: de testbron hoort niet in de echte tabel te blijven staan.
d = json.loads(pad.read_text(encoding="utf-8"))
d.pop(BRON, None)
pad.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
check("testbron opgeruimd", BRON not in json.loads(pad.read_text(encoding="utf-8")))

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
