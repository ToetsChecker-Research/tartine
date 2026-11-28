"""Rekent uit hoe groot een model mag zijn bij de data die we hebben, en wanneer.

Waarom dit een script is en geen tabel in een document
-----------------------------------------------------
Het antwoord verandert elke dag, want er lopen downloads. Een getal dat je één
keer opschrijft is de dag erna fout, en een verouderde stand is erger dan geen
stand. Dit leest de bestanden op schijf en rekent het opnieuw uit.

Wat het rekent
--------------
Chinchilla (Hoffmann e.a., 2022) zegt: voor een vast rekenbudget haal je de
laagste loss bij ongeveer **20 tokens per parameter**. Dat is een uitspraak over
compute-optimaal trainen, niet over het beste model bij een gegeven omvang.

Dat verschil telt hier, want ons doel is niet compute-optimaal: het is een klein
model dat op een laptop draait. Voor dat doel train je
bewust vóórbij Chinchilla. Llama 3 8B zat rond de 2.000 tokens per parameter,
honderd keer de Chinchilla-verhouding, omdat de kosten van inferentie zwaarder
wegen dan die van training.

Daarom staan er twee kolommen: wat Chinchilla optimaal noemt, en hoeveel data
0,5B parameters nodig heeft bij verschillende verhoudingen.

De aannames staan er expliciet bij, want ze zijn schattingen en geen metingen.
"""

from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Gemeten, niet aangenomen:
#   tokenizer:  4,766 tekens per token op het hele corpus
#   schoonmaak: data/schoon hield 7,41B tekens over; het ruwe corpus was toen
#               ongeveer 10,34B, dus 71,7% van de tekens blijft staan
#   tokenstroom: 7,41B schone tekens gaven 1,685B tokens, dus 4,40 tekens
#               per token na het schoonmaken
TEKENS_PER_TOKEN_SCHOON = 4.40
SCHOONMAAK_BEHOUD = 0.717
CHINCHILLA = 20            # tokens per parameter

# Wat er nog ligt, met de bron van elk getal erbij. De mediane documentlengtes
# zijn gemeten op 17-08-2026; de aantallen uit `fetch_koop.py --tel` en uit de
# zoek-API van Rechtspraak (952.167 uitspraken met tekst, gemeten 17-08).
TE_HALEN = [
    # (naam, documenten nog te halen, gemiddelde tekens, hoe zeker)
    ("rechtspraak", 520_003, 16_123, "gemeten: 952.167 met tekst, 432.164 binnen"),
    ("kamerstukken", 314_373, 2_551, "gemeten aantal, mediane lengte"),
    ("handelingen", 52_596, 16_373, "gemeten aantal, mediane lengte"),
    ("kamervragen", 73_377, 5_077, "gemeten aantal, mediane lengte"),
    ("staatsblad", 49_623, 8_000, "aantal gemeten, lengte geschat"),
    ("tractatenblad", 15_984, 8_000, "aantal gemeten, lengte geschat"),
]

# Apart, want je wil wetten in gewone taal en niet het Basiswettenbestand. Het
# staat er wel bij, want het is het grootste losse blok dat we kunnen pakken.
OPTIONEEL = [
    ("wetten (BWB)", 7_269_147, 1_500, "aantal gemeten, lengte geschat op artikelniveau"),
    ("staatscourant", 851_614, 3_000, "afgewezen op 17-08"),
]

# Gemeten snelheden uit data/state/tempo.json. KOOP knijpt hard af.
SNELHEDEN = {"koop": 0.57, "rechtspraak": 4.0}


def tel_corpus() -> tuple[int, int]:
    docs = tekens = 0
    for pad in sorted(glob.glob(str(ROOT / "data" / "corpus" / "*.jsonl.gz"))):
        try:
            with gzip.open(pad, "rt", encoding="utf-8") as fh:
                for regel in fh:
                    try:
                        d = json.loads(regel)
                    except Exception:
                        break
                    docs += 1
                    tekens += len(d.get("text", ""))
        except Exception:
            continue
    return docs, tekens


def tokens_van(ruwe_tekens: float) -> float:
    return ruwe_tekens * SCHOONMAAK_BEHOUD / TEKENS_PER_TOKEN_SCHOON


def duur(documenten: int, rps: float) -> str:
    uren = documenten / rps / 3600
    if uren < 48:
        return f"{uren:.0f} uur"
    return f"{uren / 24:.1f} dagen"


def hoofd() -> None:
    print("Wat er nu op schijf staat")
    print("-" * 74)
    docs, tekens = tel_corpus()
    nu = tokens_van(tekens)
    print(f"  ruw corpus            {docs:>12,} documenten   {tekens:>16,} tekens")
    print(f"  na schoonmaak (71,7%) {'':>12}             {tekens * SCHOONMAAK_BEHOUD:>16,.0f} tekens")
    print(f"  tokens                {'':>12}             {nu / 1e9:>15.2f}B")
    print(f"  Chinchilla-optimaal   {'':>12}             {nu / CHINCHILLA / 1e6:>15.0f}M parameters")

    print("\nWat er nog ligt en al geidentificeerd is")
    print("-" * 74)
    print(f"  {'bron':<16}{'documenten':>12}{'tekens':>16}{'tokens':>10}   zekerheid")
    extra = 0.0
    koop_docs = 0
    for naam, aantal, lengte, hoezeker in TE_HALEN:
        t = aantal * lengte
        extra += tokens_van(t)
        if naam != "rechtspraak":
            koop_docs += aantal
        print(f"  {naam:<16}{aantal:>12,}{t:>16,}{tokens_van(t) / 1e6:>9.0f}M   {hoezeker}")
    print(f"  {'samen':<16}{'':>12}{'':>16}{extra / 1e9:>9.2f}B")

    totaal = nu + extra
    print(f"\n  corpus daarna         {totaal / 1e9:.2f}B tokens"
          f"  ->  Chinchilla-optimaal {totaal / CHINCHILLA / 1e6:.0f}M parameters")

    print("\nEn als het Basiswettenbestand er toch bij zou gaan")
    print("-" * 74)
    optie = 0.0
    for naam, aantal, lengte, hoezeker in OPTIONEEL:
        t = tokens_van(aantal * lengte)
        optie += t
        print(f"  {naam:<16}{aantal:>12,}{aantal * lengte:>16,}{t / 1e9:>9.2f}B   {hoezeker}")
    alles = totaal + optie
    print(f"  {'alles samen':<16}{'':>12}{'':>16}{alles / 1e9:>9.2f}B"
          f"  ->  Chinchilla-optimaal {alles / CHINCHILLA / 1e6:.0f}M parameters")

    print("\nWat 0,5B parameters nodig heeft")
    print("-" * 74)
    for verhouding, label in ((20, "Chinchilla, compute-optimaal"),
                              (40, "twee keer Chinchilla"),
                              (100, "flink overtraind, gebruikelijk voor kleine modellen"),
                              (2000, "zoals Llama 3 8B")):
        nodig = 0.5e9 * verhouding
        tekort = nodig - totaal
        stand = "gehaald" if tekort <= 0 else f"tekort {tekort / 1e9:.1f}B"
        print(f"  {verhouding:>5} tokens/param  {nodig / 1e9:>7.1f}B nodig   {stand:<18} {label}")

    print("\nHoe lang het ophalen duurt, bij de snelheden die we gemeten hebben")
    print("-" * 74)
    print(f"  KOOP knijpt af op {SNELHEDEN['koop']} verzoeken/seconde "
          f"(428 weigeringen op 6.400 gelukte)")
    print(f"    {koop_docs:,} documenten           {duur(koop_docs, SNELHEDEN['koop'])}")
    print(f"  Rechtspraak op {SNELHEDEN['rechtspraak']} verzoeken/seconde")
    print(f"    {TE_HALEN[0][1]:,} uitspraken           {duur(TE_HALEN[0][1], SNELHEDEN['rechtspraak'])}")
    print(f"  Naast elkaar, dus de langste telt: "
          f"{max(duur(koop_docs, SNELHEDEN['koop']), duur(TE_HALEN[0][1], SNELHEDEN['rechtspraak']), key=len)}")
    print("\n  Dat is downloadtijd. Schoonmaken, ontdubbelen, decontamineren en"
          "\n  tokeniseren kwam op 17-08 op ongeveer een uur per miljard tekens.")


if __name__ == "__main__":
    sys.exit(hoofd())
