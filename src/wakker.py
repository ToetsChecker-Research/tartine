"""Houdt Windows wakker zolang er werk loopt.

Een download van tien uur of een training van een nacht is weg zodra de laptop
in slaap valt. De voor de hand liggende oplossing, slaapstand helemaal
uitzetten in het configuratiescherm, is te grof: dan blijft je laptop ook
wakker als er niets draait.

Windows heeft hier een API voor. SetThreadExecutionState vertelt de
energiebeheerder "dit proces heeft het systeem nodig", precies zoals een
mediaspeler doet tijdens het afspelen. Zodra het proces stopt vervalt de
melding vanzelf en mag de machine weer slapen. Niets om achteraf terug te
zetten, en niets dat blijft hangen als je run crasht.

Het scherm laten we wel uitgaan (ES_DISPLAY_REQUIRED zetten we niet): dat
scheelt stroom en warmte en heeft geen invloed op de berekening.
"""

from __future__ import annotations

import sys

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040


def blijf_wakker(reden: str = "training") -> bool:
    """Voorkomt slaapstand tot dit proces eindigt. True als het gelukt is."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes
        vlaggen = ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
        ok = ctypes.windll.kernel32.SetThreadExecutionState(vlaggen)
        if not ok:
            # Away-mode wordt niet overal ondersteund; zonder die vlag lukt het
            # vrijwel altijd wel.
            ok = ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return bool(ok)
    except Exception:
        return False


def laat_slapen() -> None:
    """Heft de melding op. Gebeurt ook vanzelf als het proces eindigt."""
    if not sys.platform.startswith("win"):
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass


if __name__ == "__main__":
    print("wakker houden:", "gelukt" if blijf_wakker() else "niet gelukt")
