"""Controleert de hartslag die `publiceer_hf.push` om de upload heen zet.

Waarom dit er is: de hartslag moet precies één onderscheid maken, namelijk
tussen een upload die traag is en een upload die dood is. Dat onderscheid is op
19-09-2026 twee uur lang verkeerd gemaakt, met het oog en met een teller. Een
test die hem in een paar seconden namaakt is het enige dat voorkomt dat het
stilletjes terugkomt zodra er iets aan de code verandert.

De upload zelf komt er niet aan te pas. `push` krijgt een nepproces mee dat
ofwel meteen klaar is, ofwel blijft hangen zonder ook maar één verbinding te
openen. Dat laatste is exact wat er die avond gebeurde.

    python scripts/test_upload_hartslag.py
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import huggingface_hub  # noqa: E402

from src.data import publiceer_hf  # noqa: E402

GOED = 0
FOUT = 0


def melden(naam: str, goed: bool, uitleg: str = "") -> None:
    global GOED, FOUT
    if goed:
        GOED += 1
        print(f"[OK ] {naam}")
    else:
        FOUT += 1
        print(f"[FOUT] {naam}  {uitleg}")


# De twee nepuploads. Ze staan op modulehoogte omdat een kindproces op Windows
# met spawn begint: dat importeert deze module opnieuw en zoekt de functie op
# naam, en een functie binnenin een test bestaat daar niet.
def nep_klaar(uit, repo, prive, token, werkers) -> None:
    time.sleep(1)


def nep_hangt(uit, repo, prive, token, werkers) -> None:
    """Leeft, gebruikt rekentijd, en opent nooit een verbinding."""
    einde = time.time() + 300
    while time.time() < einde:
        sum(range(10_000))


class NepApi:
    """Vangt `create_repo` af, zodat de test de Hub niet nodig heeft."""

    aangemaakt: list[tuple] = []

    def __init__(self, token=None):
        self.token = token

    def create_repo(self, repo, repo_type=None, private=None, exist_ok=False):
        NepApi.aangemaakt.append((repo, repo_type, private))


def test_klaar_is_klaar() -> None:
    publiceer_hf.push(ROOT, "test/leeg", True, werkers=2, stilte=600,
                      pogingen=2, doel=nep_klaar, interval=1)
    melden("een upload die klaar is, is klaar", True)


def test_hangende_upload_wordt_afgebroken() -> None:
    t0 = time.time()
    try:
        publiceer_hf.push(ROOT, "test/leeg", True, werkers=2, stilte=1,
                          pogingen=2, doel=nep_hangt, interval=1)
    except SystemExit:
        pass                      # na twee pogingen opgeven is de bedoeling
    duur = time.time() - t0
    # Met een controle per seconde en een stiltegrens van een seconde moet
    # hij er binnen een halve minuut uit liggen, tegen de vijf minuten die het
    # nepproces zou blijven draaien.
    melden("een hangende upload wordt afgebroken", duur < 60,
           f"duurde {duur:.0f}s")


def test_verbindingen_telt_het_eigen_proces() -> None:
    import os
    n = publiceer_hf._verbindingen(os.getpid())
    melden("verbindingen tellen geeft een getal", isinstance(n, int), str(n))
    onbekend = publiceer_hf._verbindingen(999_999)
    melden("een onbekend proces geeft geen vals alarm", onbekend == 1,
           str(onbekend))


def main() -> None:
    huggingface_hub.HfApi = NepApi
    publiceer_hf.HfApi = NepApi
    import os
    os.environ["HF_TOKEN"] = "nep"

    test_verbindingen_telt_het_eigen_proces()
    test_klaar_is_klaar()
    melden("de repo is aangemaakt voordat er geupload wordt",
           NepApi.aangemaakt and NepApi.aangemaakt[0][1] == "dataset",
           str(NepApi.aangemaakt))
    test_hangende_upload_wordt_afgebroken()

    print()
    print("alles goed" if not FOUT else f"{FOUT} van de {GOED + FOUT} mislukt")
    sys.exit(1 if FOUT else 0)


if __name__ == "__main__":
    mp.freeze_support()
    main()
