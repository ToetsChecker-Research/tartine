"""Start langlopend werk echt losgekoppeld, zodat niets het meeneemt.

Een download van tien uur moet een afgesloten terminal, een uitgelogde sessie
en een gesloten editor overleven. Een gewoon subprocess is een kind van de
shell die het startte en gaat mee als die verdwijnt.

Op Windows lost DETACHED_PROCESS dat op: het proces krijgt geen console en geen
procesgroep van de ouder, dus een Ctrl+C of een afgebroken sessie raakt het
niet. De uitvoer gaat naar een logbestand in data/state/.

    python achtergrond.py start rechtspraak
    python achtergrond.py start alles
    python achtergrond.py lijst
    python achtergrond.py stop rechtspraak

De slaapstand wordt door de taken zelf geblokkeerd (zie src/wakker.py), dus je
laptop blijft wakker zolang er werk is en mag daarna gewoon gaan slapen.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "data" / "state"
PIDS = STATE / "achtergrond.json"

# De taken die het waard zijn om een nacht te laten lopen, met hun commando.
TAKEN: dict[str, list[str]] = {
    "rechtspraak": ["-m", "src.data.fetch_rechtspraak", "--doel", "400000",
                    "--workers", "12", "--rps", "12",
                    "--vanaf", "1995-01-01", "--venster", "4"],
    # De doelen staan op wat `fetch_koop.py --tel` op 17-08-2026 daadwerkelijk
    # meldde, met wat lucht erboven. Ze stonden lager, en een doel dat onder de
    # beschikbaarheid ligt stopt de download stilzwijgend halverwege: bij
    # kamerstukken zou dat 241.368 van de 341.368 documenten hebben gescheeld
    # zonder dat er iets misgaat waar je het aan ziet.
    "kamervragen": ["-m", "src.data.fetch_koop", "kamervragen",
                    "--doel", "95000", "--workers", "6", "--rps", "3"],
    "handelingen": ["-m", "src.data.fetch_koop", "handelingen",
                    "--doel", "65000", "--workers", "6", "--rps", "3"],
    "kamerstukken": ["-m", "src.data.fetch_koop", "kamerstukken",
                     "--doel", "350000", "--workers", "6", "--rps", "3"],
    "staatsblad": ["-m", "src.data.fetch_koop", "staatsblad",
                   "--doel", "52000", "--workers", "6", "--rps", "3"],
    "tractatenblad": ["-m", "src.data.fetch_koop", "tractatenblad",
                      "--doel", "17000", "--workers", "6", "--rps", "3"],
    "wikisource": ["-m", "src.data.fetch_wikimedia", "wikisource"],
}

# Volgorde bij 'alles': opbrengst per uur. Rechtspraak wordt niet gethrottled en
# levert honderden documenten per seconde; de KOOP-bronnen zitten op een paar
# per seconde en mogen daarom parallel, want ze wachten toch vooral.
ALLES = ["rechtspraak", "kamervragen", "handelingen", "kamerstukken"]


def _pids() -> dict:
    if PIDS.exists():
        try:
            return json.loads(PIDS.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {}


def _schrijf(d: dict) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    PIDS.write_text(json.dumps(d, indent=2), encoding="utf-8")


def _leeft(pid: int) -> bool:
    if sys.platform.startswith("win"):
        uit = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"],
                             capture_output=True, text=True).stdout
        return str(pid) in uit
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start(naam: str) -> int | None:
    if naam not in TAKEN:
        print(f"Onbekende taak '{naam}'. Keuze: {', '.join(TAKEN)}, alles")
        return None

    lopend = _pids()
    if naam in lopend and _leeft(lopend[naam]["pid"]):
        print(f"  {naam}: draait al (pid {lopend[naam]['pid']})")
        return lopend[naam]["pid"]

    STATE.mkdir(parents=True, exist_ok=True)
    log = STATE / f"{naam}.log"
    fh = open(log, "ab")

    vlaggen = 0
    if sys.platform.startswith("win"):
        # DETACHED_PROCESS: geen console, geen binding aan deze shell.
        # CREATE_NEW_PROCESS_GROUP: een Ctrl+C hier gaat er niet heen.
        vlaggen = 0x00000008 | 0x00000200

    p = subprocess.Popen([sys.executable, *TAKEN[naam]], cwd=str(ROOT),
                         stdout=fh, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, creationflags=vlaggen,
                         close_fds=True)
    lopend[naam] = {"pid": p.pid, "gestart": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "log": str(log.relative_to(ROOT))}
    _schrijf(lopend)
    print(f"  {naam}: gestart als pid {p.pid}, log in {log.relative_to(ROOT)}")
    return p.pid


def stop(naam: str) -> None:
    lopend = _pids()
    if naam not in lopend:
        print(f"  {naam}: niet gestart via dit script")
        return
    pid = lopend[naam]["pid"]
    if not _leeft(pid):
        print(f"  {naam}: draaide al niet meer")
    elif sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True)
        print(f"  {naam}: gestopt (pid {pid})")
    else:
        os.kill(pid, 15)
        print(f"  {naam}: gestopt (pid {pid})")
    del lopend[naam]
    _schrijf(lopend)


# Hoe lang een lopende taak niets mag schrijven voordat hij dood heet. De
# KOOP-fetchers loggen elke paar seconden een voortgangsregel, dus een kwartier
# stilte is geen trage server maar een taak die vastzit.
STIL_NA = 15 * 60


def _stil_sinds(info: dict) -> float | None:
    """Seconden sinds het logbestand van deze taak voor het laatst groeide."""
    log = ROOT / info.get("log", "")
    if not log.exists():
        return None
    return time.time() - log.stat().st_mtime


def lijst() -> None:
    """Toont wat er draait, en vooral wat er dóét alsof het draait.

    Het proces zien leven is niet genoeg gebleken. Kamerstukken schreef sinds
    18-08 21:10 geen regel meer terwijl het proces gewoon bestond, en dit
    overzicht zei twee dagen lang "draait". Een taak die leeft maar niets
    schrijft is voor ons hetzelfde als een taak die weg is, en hij hoort hier
    dus anders te heten dan een taak die vordert.
    """
    lopend = _pids()
    if not lopend:
        print("  niets gestart via dit script")
        return
    print(f"  {'taak':<16}{'pid':>8}  {'status':<14}{'gestart sinds':<22}log")
    dood = []
    for naam, info in lopend.items():
        stil = _stil_sinds(info)
        if not _leeft(info["pid"]):
            status = "gestopt"
        elif stil is not None and stil > STIL_NA:
            status = f"STIL {stil/60:.0f}m"
            dood.append((naam, stil))
        else:
            status = "draait"
        print(f"  {naam:<16}{info['pid']:>8}  {status:<14}{info['gestart']:<22}"
              f"{info['log']}")
    if dood:
        print("\n  !! Deze taken leven wel maar schrijven niets meer:")
        for naam, stil in dood:
            print(f"     {naam}: al {stil/60:.0f} minuten stil. Kijk in de log "
                  f"en stop hem desnoods met "
                  f"'python achtergrond.py stop {naam}'.")
    print("\n  Voortgang zien:  python status.py --volg")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        print(f"\nTaken: {', '.join(TAKEN)}, alles")
        sys.exit(0)

    actie = sys.argv[1]
    doel = sys.argv[2] if len(sys.argv) > 2 else None

    if actie == "lijst":
        lijst()
    elif actie == "start":
        namen = ALLES if doel in (None, "alles") else [doel]
        for n in namen:
            start(n)
        print()
        lijst()
    elif actie == "stop":
        namen = list(_pids()) if doel in (None, "alles") else [doel]
        for n in namen:
            stop(n)
    else:
        print(f"Onbekende actie '{actie}'. Kies: start, stop, lijst")
