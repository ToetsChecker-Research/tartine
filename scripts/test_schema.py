"""Controleert het learning-rate-schema, in het bijzonder wsd.

De eigenschap waar het om gaat: zolang je in het vlakke stuk zit, verandert de
geschiedenis niet als je max_steps verhoogt. Dat is precies wat een run
verlengbaar maakt, en het is ook precies wat je stil kwijtraakt als iemand hier
iets aan sleutelt.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dataclasses import asdict  # noqa: E402

from train import (TrainConfig, afbouw_start, leerpercentage,  # noqa: E402
                   lr_bij_hervatten)

ok = True


def check(naam, voorwaarde, detail=""):
    global ok
    ok &= bool(voorwaarde)
    print(f"[{'OK ' if voorwaarde else 'FOUT'}] {naam} {detail}")


cfg = TrainConfig(max_steps=4000, warmup_steps=500, lr=6e-4,
                  min_lr_frac=0.1, schema="wsd", decay_frac=0.15)
start = afbouw_start(cfg)
print(f"wsd: warmup 500, vlak tot {start}, afbouw tot 4000\n")

check("warmup begint bijna op nul", leerpercentage(0, cfg) < 0.01 * cfg.lr,
      f"{leerpercentage(0, cfg):.2e}")
check("warmup eindigt op de piek", abs(leerpercentage(499, cfg) - cfg.lr) < 1e-9)
check("vlak stuk staat op de piek", leerpercentage(2000, cfg) == cfg.lr)
check("afbouw begint op de piek", abs(leerpercentage(start, cfg) - cfg.lr) < 1e-9)
check("afbouw is monotoon dalend",
      all(leerpercentage(s, cfg) >= leerpercentage(s + 1, cfg) - 1e-12
          for s in range(start, cfg.max_steps)))
check("eindigt op min_lr_frac",
      abs(leerpercentage(cfg.max_steps - 1, cfg) - cfg.min_lr_frac * cfg.lr)
      < 0.02 * cfg.lr, f"{leerpercentage(cfg.max_steps - 1, cfg):.2e}")

# De kerneigenschap: verlengen mag de geschiedenis niet veranderen.
langer = TrainConfig(max_steps=8000, warmup_steps=500, lr=6e-4,
                     min_lr_frac=0.1, schema="wsd", decay_frac=0.15)
gelijk = all(leerpercentage(s, cfg) == leerpercentage(s, langer)
             for s in range(0, start, 17))
check("verlengen verandert het vlakke stuk niet", gelijk,
      "4000 -> 8000 stappen")

# En bij cosine mag dat juist niet kloppen, anders test ik niets.
c1 = TrainConfig(max_steps=4000, warmup_steps=500, schema="cosine")
c2 = TrainConfig(max_steps=8000, warmup_steps=500, schema="cosine")
check("bij cosine verandert de geschiedenis wel",
      leerpercentage(2000, c1) != leerpercentage(2000, c2),
      f"{leerpercentage(2000, c1):.2e} vs {leerpercentage(2000, c2):.2e}")

# Verlengen bij een herstart: de vraag is niet of de nieuwe afbouw al loopt,
# maar of de lr omhoog springt. Die twee lopen uiteen, en daar zat een gat in.
uit_12k = asdict(TrainConfig(max_steps=12000, warmup_steps=500, lr=6e-4,
                             min_lr_frac=0.1, schema="wsd", decay_frac=0.15))
naar_16k = TrainConfig(max_steps=16000, warmup_steps=500, lr=6e-4,
                       min_lr_frac=0.1, schema="wsd", decay_frac=0.15)

was, wordt = lr_bij_hervatten(uit_12k, naar_16k, 9000)
check("verlengen in het vlakke stuk laat de lr met rust", was == wordt,
      f"stap 9.000: {was:.3e} -> {wordt:.3e}")

was, wordt = lr_bij_hervatten(uit_12k, naar_16k, 11000)
check("verlengen ná de oude afbouw tilt de lr omhoog", wordt > was * 1.001,
      f"stap 11.000: {was:.3e} -> {wordt:.3e}")

# En dit is precies wat de oude check miste: de nieuwe afbouw begint pas op
# 13.600, dus `stap >= afbouw_start(nieuw)` is op stap 11.000 nog onwaar.
check("de oude check zou dit gemist hebben",
      11000 < afbouw_start(naar_16k) and wordt > was,
      f"nieuwe afbouw start pas op {afbouw_start(naar_16k):,}")

print("\nverloop (stap: lr):")
for s in (0, 250, 499, 1000, 2000, 3399, 3400, 3500, 3700, 3999):
    merk = "  <- afbouw start" if s == start else ""
    print(f"  {s:>5}: {leerpercentage(s, cfg):.3e}{merk}")

print("\n" + ("ALLES GOED" if ok else "ER ZIJN FOUTEN"))
sys.exit(0 if ok else 1)
