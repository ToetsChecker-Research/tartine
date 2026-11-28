"""Bewijst dat de dataloader een herstart overleeft zonder vensters te herhalen.

Aanleiding: `BinData` zette zijn generator op een vaste seed en die stand ging
niet mee in het checkpoint. Elke hervatting begon de trainingsdata dus weer
vooraan. Zichtbaar op 17-08-2026: na een herstart zakte de trainingsloss van
2,73 naar 2,49 en kroop hij pas terug toen de herhaalde voorraad op was, precies
op de stap die te voorspellen viel.

Dit draait op zelfgemaakte binbestanden, dus het heeft het echte corpus niet
nodig en het kan naast een lopende training.
"""
import pathlib
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import train as T  # noqa: E402

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


werkmap = pathlib.Path(tempfile.mkdtemp(prefix="boterham-hervat-"))
try:
    rng = np.random.default_rng(0)

    def maak_bin(naam, n=200_000):
        pad = werkmap / naam
        rng.integers(0, 32000, size=n, dtype=np.uint16).tofile(pad)
        return pad

    paden = {b: maak_bin(f"{b}.bin") for b in ("alfa", "beta", "gamma")}

    # 1. BinData: de stand terugzetten geeft exact dezelfde vensters.
    d = T.BinData(paden["alfa"], seq_len=128, device="cpu", seed=7)
    d.vensters(16)                       # wat voorgeschiedenis opbouwen
    d.vensters(16)
    bewaard = d.staat()
    verwacht = [d.vensters(8)[0] for _ in range(3)]

    d.vensters(8)                        # verder doorlopen
    d.zet_staat(bewaard)
    gekregen = [d.vensters(8)[0] for _ in range(3)]
    check("BinData hervat exact dezelfde reeks",
          all(np.array_equal(a, b) for a, b in zip(verwacht, gekregen)))

    # 2. En zonder terugzetten juist niet, anders test ik niets.
    vers = T.BinData(paden["alfa"], seq_len=128, device="cpu", seed=7)
    check("een verse BinData begint wél vooraan",
          not np.array_equal(vers.vensters(8)[0], verwacht[0]),
          "(zo zag het eruit vóór de fix)")

    # 3. GemengdeData: eigen generator plus die van elke bron.
    def maak_mix(bronnen):
        g = T.GemengdeData.__new__(T.GemengdeData)
        g.device = "cpu"
        g.rng = np.random.default_rng(999)
        g.bronnen = list(bronnen)
        g.sets = {b: T.BinData(paden[b], 128, "cpu", seed=i)
                  for i, b in enumerate(bronnen)}
        g.kansen = np.full(len(bronnen), 1.0 / len(bronnen))
        g.gezien = {b: 0 for b in bronnen}
        return g

    m = maak_mix(("alfa", "beta", "gamma"))
    for _ in range(4):
        m.batch(8)
    bewaard = m.staat()
    verwacht = [m.batch(8)[0].numpy() for _ in range(3)]

    m2 = maak_mix(("alfa", "beta", "gamma"))
    m2.zet_staat(bewaard)
    gekregen = [m2.batch(8)[0].numpy() for _ in range(3)]
    check("GemengdeData hervat exact dezelfde reeks",
          all(np.array_equal(a, b) for a, b in zip(verwacht, gekregen)))
    check("de telling per bron gaat mee", m2.gezien == m.gezien,
          f"{m2.gezien}")

    # 4. Verlengen herweegt de mix en kan de bronnenlijst verschuiven. Dat mag
    #    het hervatten niet slopen: bekende bronnen gaan door, nieuwe beginnen
    #    vooraan, verdwenen bronnen worden genegeerd.
    los = T.BinData(paden["alfa"], 128, "cpu", seed=0)
    los.zet_staat(bewaard["sets"]["alfa"])
    verwacht_alfa = los.vensters(4)[0]

    m3 = maak_mix(("alfa", "gamma"))            # 'beta' is uit de mix gevallen
    m3.zet_staat(bewaard)                       # maar zit nog wel in de staat
    check("een verdwenen bron breekt het hervatten niet",
          np.array_equal(m3.sets["alfa"].vensters(4)[0], verwacht_alfa))

    ontbreekt = dict(bewaard)
    ontbreekt["sets"] = {"alfa": bewaard["sets"]["alfa"]}
    m4 = maak_mix(("alfa", "beta"))
    m4.zet_staat(ontbreekt)                     # 'beta' zit er niet in
    check("een nieuwe bron begint gewoon vooraan", m4.gezien["beta"] == 0)

    # 5. Een checkpoint van vóór deze wijziging heeft geen "data"-sleutel. Dat
    #    mag geen uitzondering geven, alleen een melding.
    m5 = maak_mix(("alfa",))
    m5.zet_staat({"rng": m5.rng.bit_generator.state})
    check("staat zonder 'sets' en 'gezien' werkt", True)

finally:
    shutil.rmtree(werkmap, ignore_errors=True)

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
