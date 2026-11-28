"""Haalt alle bronnen op. Bedoeld om een nacht te laten draaien.

Alles is hervatbaar: afgebroken runs pakken de draad op via de ledgers in
data/state/. Opnieuw starten kost dus niets behalve de tijd die al gemaakt is.

Volgorde is op wat er nog ontbreekt, niet op wat er al staat. Bovenaan de
bronnen die nog op nul stonden of halverwege zijn afgebroken; onderaan de
bronnen die klaar zijn en waar een nieuwe run alleen de aanwas ophaalt.
"""
import sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import (fetch_europarl, fetch_koop, fetch_onderzoek,
                      fetch_wikidump)
from src.data.common import start_waakhond

TAKEN = [
    # De volgorde is het gewicht in `mix.GEWICHTEN` maal wat er nog mist, en
    # niet het aantal documenten. Dat ging op 19-08-2026 mis: staatscourant en
    # tractatenblad stonden vóór handelingen, samen goed voor 26 uur op een
    # verbinding die één document per seconde geeft, terwijl die twee in
    # `mix.UITGESLOTEN` staan en dus geen enkel token de training in gaan. Ze
    # horen er wel te zijn voor de gepubliceerde dataset, alleen niet eerst.
    #
    # gewicht 0,12; afgebroken op 87.475 van de 91.301 die er zijn
    ("kamervragen",   lambda: fetch_koop.haal_op("kamervragen", doel=95_000, workers=14)),
    # gewicht 0,15. De sprekerfix-herfetch is op 20-08 gedraaid: de oude oogst
    # staat in data/raw/handelingen-voor-sprekerfix-20-08.jsonl.gz en wat er nu
    # in data/corpus/ ligt heeft de sprekerslabels al. Daarom een gewone,
    # hervatbare aanroep en niet meer `herfetch()`: die zet de uitvoer en de
    # ledger opzij voordat hij begint, en zou dus elke herstart van dit script
    # laten beginnen bij nul. Dat is een keer bijna gebeurd na een run die op
    # 28.969 van de 40.000 stond.
    ("handelingen",   lambda: fetch_koop.haal_op("handelingen", doel=40_000, workers=14)),
    # gewicht 0,04 en 0,03; allebei nog op nul
    ("wetten",        lambda: fetch_koop.haal_op("wetten",     doel=60_000, workers=14)),
    ("staatsblad",    lambda: fetch_koop.haal_op("staatsblad", doel=60_000, workers=14)),
    # Geen gewicht in de training, wel in de dataset. Achteraan, zodat een run
    # die halverwege stopt de trainingsbronnen al binnen heeft.
    ("staatscourant", lambda: fetch_koop.haal_op("staatscourant", doel=80_000, workers=14)),
    ("tractatenblad", lambda: fetch_koop.haal_op("tractatenblad", doel=20_000, workers=14)),
    ("onderzoek",     lambda: fetch_onderzoek.haal_op(doel=60_000)),
    ("species",       lambda: fetch_wikidump.haal_op("species")),
    # Klaar; hervatten kost niets en haalt alleen de aanwas op.
    ("kamerstukken",  lambda: fetch_koop.haal_op("kamerstukken", doel=80_000, workers=14)),
    # Rechtspraak staat hier bewust NIET meer in. Het is met afstand de grootste
    # nog te oogsten bron (432k van ~2,5M ECLI's, goed voor +10 a 15G tekens) en
    # achteraan een rij van negen taken aansluiten kost dagen voordat hij ook
    # maar begint. Hij draait nu als een eigen proces naast deze lijst. Zet hem
    # hier niet terug zonder dat andere proces te stoppen: allebei schrijven ze
    # aan data/corpus/rechtspraak.jsonl.gz en dat verdraagt maar een schrijver.
    ("wikipedia",     lambda: fetch_wikidump.haal_op("wikipedia")),
    ("wikinews",      lambda: fetch_wikidump.haal_op("wikinews")),
    ("wikibooks",     lambda: fetch_wikidump.haal_op("wikibooks")),
    ("wikisource",    lambda: fetch_wikidump.haal_op("wikisource")),
    ("europarl",      lambda: fetch_europarl.haal_op()),
]


if __name__ == "__main__":
    alleen = set(sys.argv[1:])
    t0 = time.time()
    # Zonder deze regel kan een nacht 39 uur lang niets opleveren zonder dat er
    # iets van te zien is; zie start_waakhond in src/data/common.py. Staat hier
    # en niet in de fetchers zelf, want dit script is wat 's nachts draait.
    start_waakhond(minuten=25)
    for naam, taak in TAKEN:
        if alleen and naam not in alleen:
            continue
        print(f"\n{'='*70}\n{naam}  (verstreken: {(time.time()-t0)/60:.0f} min)\n{'='*70}",
              flush=True)
        try:
            taak()
        except KeyboardInterrupt:
            print("\nAfgebroken door gebruiker."); break
        except Exception:
            # Een bron die klapt mag de rest van de nacht niet verpesten.
            print(f"\n!! {naam} mislukt:"); traceback.print_exc()
    print(f"\nKlaar in {(time.time()-t0)/60:.0f} minuten.")
