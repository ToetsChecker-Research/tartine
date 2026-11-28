"""Wacht tot er een L4 vrijkomt bij Scaleway, huurt hem en start de finale.

L4's zijn vaak uitverkocht, en een vrije kaart staat soms maar een paar
minuten in de lijst (scripts/cloud/README.md). Met de hand kijken mist hem dus.
Dit script:

1. zet per zone een gearchiveerde server klaar (GPU-image, 125 GB block, eigen
   IPv4), die alleen schijf en IP kost;
2. probeert die elke `--elke` seconden te starten, tot het in een zone lukt,
   en ruimt dan de klaargezette server in de andere zones op;
3. koppelt het de node en zet het de finetune op (`scaleway.sh opzetten-finetune`);
4. start het op de node de meetomgeving, de training en de meting op
   `beste.pt` direct erachter, alle drie in tmux.

Huren kost geld en is het enige dat dit script zonder bevestiging doet. Het
verwijdert nooit een server die wel draait: dat blijft met de hand, na
`scaleway.sh losmaken`.

    py -X utf8 scripts/cloud/wacht_op_kaart.py
    py -X utf8 scripts/cloud/wacht_op_kaart.py --zones fr-par-1 --droog

De voortgang staat in `logs/wacht_op_kaart.log` en de stand in
`data/state/wacht_op_kaart.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.wakker import blijf_wakker  # noqa: E402

LOG = ROOT / "logs" / "wacht_op_kaart.log"
STAND = ROOT / "data" / "state" / "wacht_op_kaart.json"
BASH = r"C:\Program Files\Git\bin\bash.exe"
# Losgekoppeld gestart (Start-Process) erft dit proces het PATH van Git Bash
# niet, en daar staat scw in.
SCW = shutil.which("scw") or str(Path.home() / "bin" / "scw.exe")


def log(tekst: str) -> None:
    regel = f"{datetime.now():%d-%m %H:%M:%S} {tekst}"
    print(regel, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(regel + "\n")


def stand(**velden) -> None:
    STAND.parent.mkdir(parents=True, exist_ok=True)
    oud = json.loads(STAND.read_text(encoding="utf-8")) if STAND.exists() else {}
    oud.update(velden, bijgewerkt=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
    STAND.write_text(json.dumps(oud, indent=2, ensure_ascii=False), encoding="utf-8")


def scw(*args: str, json_uit: bool = False, timeout: int = 120):
    cmd = [SCW, *args] + (["-o", "json"] if json_uit else [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=timeout)
    if json_uit:
        # Op Windows zet de CLI een waarschuwing over de rechten van
        # config.yaml vóór de JSON op stdout; de JSON begint bij de eerste
        # regel die met [ of { begint.
        regels = r.stdout.splitlines()
        begin = next((i for i, x in enumerate(regels) if x[:1] in "[{"), None)
        try:
            data = json.loads("\n".join(regels[begin:])) if begin is not None else None
        except json.JSONDecodeError:
            data = None
        return r.returncode, data, r.stderr + r.stdout[:300]
    return r.returncode, r.stdout, r.stderr


def beschikbaar(zone: str, soort: str) -> str | None:
    """De beschikbaarheid volgens de API, of None als die niet te lezen is."""
    code, uit, fout = scw("instance", "server-type", "list", f"zone={zone}", json_uit=True)
    if code != 0 or not uit:
        log(f"  {zone}: lijst niet te lezen ({fout.strip()[:120]})")
        return None
    for t in uit:
        if t.get("name") == soort:
            return t.get("availability")
    return "onbekend"


def ruim_op(zone: str, server_id: str) -> None:
    log(f"  opruimen {server_id} in {zone}, met schijf en IP")
    scw("instance", "server", "stop", server_id, f"zone={zone}", "--wait", timeout=600)
    code, _, fout = scw("instance", "server", "delete", server_id, f"zone={zone}",
                        "with-volumes=all", "with-ip=true", "force-shutdown=true", timeout=600)
    if code != 0:
        log(f"  OPRUIMEN MISLUKT, kijk in de console: {fout.strip()[:300]}")


def server_in(zone: str, naam: str) -> dict | None:
    _, lijst, _ = scw("instance", "server", "list", f"zone={zone}", f"name={naam}", json_uit=True)
    return next((x for x in lijst or [] if x.get("name") == naam), None)


def klaarzetten(zone: str, soort: str, naam: str, schijf: int) -> str | None:
    """Een gearchiveerde server in deze zone, aangemaakt maar niet gestart.

    Gemeten 09-11-2026: de lijst zegt `shortage` terwijl een start toch
    `Resource out of stock` geeft, dus de lijst is geen betrouwbaar signaal.
    Een gearchiveerde server kost alleen schijf en IP (centen per uur), en
    `server start` is dan de enige stap die op een vrije kaart wacht. Dat is
    ook de snelste: geen aanmaken meer op het moment dat er een vrijkomt.
    """
    s = server_in(zone, naam)
    if s:
        return s["id"]
    code, uit, fout = scw("instance", "server", "create", f"type={soort}", f"zone={zone}",
                          "image=ubuntu_noble_gpu_os_12", f"root-volume=sbs:{schijf}GB",
                          "ip=ipv4", f"name={naam}", "stopped=true", json_uit=True, timeout=600)
    if code != 0 or not uit:
        log(f"  klaarzetten in {zone} mislukt: {fout.strip()[:300]}")
        s = server_in(zone, naam)
        return s["id"] if s else None
    log(f"  klaargezet in {zone}: {uit['id']} (gearchiveerd)")
    return uit["id"]


def probeer_start(zone: str, sid: str) -> str | None:
    """Start de server. Het IPv4-adres als hij draait, anders None."""
    code, _, fout = scw("instance", "server", "start", sid, f"zone={zone}", "--wait", timeout=1200)
    _, s, _ = scw("instance", "server", "get", sid, f"zone={zone}", json_uit=True)
    if code != 0 or not s or s.get("state") != "running":
        if "out of stock" not in fout.lower():
            log(f"  start in {zone} mislukt: {fout.strip()[:200]} (staat {s and s.get('state')})")
        return None
    return (s.get("public_ip") or {}).get("address")         or next((x.get("address") for x in s.get("public_ips") or []
                 if ":" not in (x.get("address") or "")), "")


def bash(*args: str, timeout: int | None = None) -> int:
    """scaleway.sh met de uitvoer in het logbestand."""
    cmd = [BASH, "scripts/cloud/scaleway.sh", *args]
    log("  $ " + " ".join(a if len(a) < 120 else a[:117] + "..." for a in args))
    with LOG.open("a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return r.returncode


def wacht_op_ssh(ip: str, minuten: int = 10) -> bool:
    eind = time.time() + minuten * 60
    while time.time() < eind:
        # Via Git Bash, net als scaleway.sh: dezelfde ssh en dezelfde known_hosts.
        r = subprocess.run([BASH, "-c", f"ssh -i ~/.ssh/scaleway -o StrictHostKeyChecking=accept-new "
                            f"-o ConnectTimeout=10 -o BatchMode=yes root@{ip} true"],
                           capture_output=True)
        if r.returncode == 0:
            return True
        time.sleep(15)
    return False


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--soort", default="L4-1-24G")
    # PAR 1 eerst om de uitstoot (9,34 gCO2e/uur op 08-11-2026, PAR 2 10,08).
    # Warschau niet: daar is het vier keer zoveel (33,58 op 20-09-2026).
    p.add_argument("--zones", nargs="+", default=["fr-par-1", "fr-par-2"])
    p.add_argument("--elke", type=int, default=30, help="seconden tussen twee rondes")
    p.add_argument("--naam", default="boterham-0.5B-r4")
    p.add_argument("--schijf", type=int, default=125)
    p.add_argument("--checkpoint", default="runs/boterham-0.5B-r3/eind.pt")
    p.add_argument("--data", default="data/instructie/ronde4-finale-schoon.jsonl.gz")
    p.add_argument("--meetnaam", default="r4")
    p.add_argument("--droog", action="store_true", help="alleen kijken, niets huren")
    p.add_argument("--wacht-op", default=None,
                   help="log van een lopende databouw; pas uploaden als daar 'EXIT 0' in staat")
    a = p.parse_args()

    for f in (a.checkpoint, a.data):
        if not (ROOT / f).is_file():
            raise SystemExit(f"Ontbreekt: {f}")
    if a.droog:
        for zone in a.zones:
            log(f"{a.soort} in {zone}: {beschikbaar(zone, a.soort)}")
        return
    blijf_wakker("wachten op een L4")
    log(f"wachten op {a.soort} in {', '.join(a.zones)}, elke {a.elke} s")
    stand(fase="wachten", soort=a.soort, zones=a.zones, gestart=f"{datetime.now():%Y-%m-%d %H:%M:%S}")

    klaar: dict[str, str] = {}
    for zone in a.zones:
        sid = klaarzetten(zone, a.soort, a.naam, a.schijf)
        if sid:
            klaar[zone] = sid
    if not klaar:
        raise SystemExit("Geen enkele server klaargezet; zie het log.")
    stand(fase="wachten", servers=klaar)

    rondes = 0
    gehuurd = None
    while gehuurd is None:
        for zone, sid in klaar.items():
            ip = probeer_start(zone, sid)
            if ip is not None:
                gehuurd = (zone, sid, ip)
                break
        if gehuurd is None:
            rondes += 1
            if rondes % 60 == 0:
                log(f"nog steeds uitverkocht na {rondes} rondes")
                stand(fase="wachten", rondes=rondes)
            time.sleep(a.elke)
    # De klaargezette servers in de andere zones kosten schijf en IP voor niets.
    for zone, sid in klaar.items():
        if zone != gehuurd[0]:
            ruim_op(zone, sid)

    zone, sid, ip = gehuurd
    log(f"GEHUURD: {sid} in {zone}, IP {ip}")
    # Scaleway geeft IP's opnieuw uit (09-11-2026 kwam het IP van de proefnode
    # terug), en met een oude hostsleutel weigert ssh.
    subprocess.run([BASH, "-c", f"ssh-keygen -R {ip}"], capture_output=True)
    stand(fase="gehuurd", zone=zone, server_id=sid, ip=ip)
    if not ip or not wacht_op_ssh(ip):
        log("geen ssh binnen tien minuten; de server draait en kost geld, kijk in de console")
        stand(fase="fout: geen ssh")
        raise SystemExit(1)

    soort = {"L4-1-24G": "l4", "L40S-1-48G": "l40s", "H100-1-80G": "h100"}[a.soort]
    if bash("koppel", ip, soort) != 0:
        stand(fase="fout: koppelen")
        raise SystemExit(1)
    if a.wacht_op:
        # De server mag al gehuurd zijn terwijl de data nog gebouwd wordt: een
        # vrije L4 is na een paar minuten weer weg, de bouw niet.
        log(f"wachten tot {a.wacht_op} klaar is")
        stand(fase="wachten op data")
        while True:
            pad = ROOT / a.wacht_op
            tekst = pad.read_text(encoding="utf-8", errors="replace") if pad.exists() else ""
            if "EXIT 0" in tekst:
                break
            if "EXIT " in tekst:
                log("databouw mislukt; de server draait en kost geld")
                stand(fase="fout: databouw")
                raise SystemExit(1)
            time.sleep(20)
    stand(fase="opzetten")
    if bash("opzetten-finetune", a.checkpoint, a.data) != 0:
        log("opzetten mislukt; de server draait nog, kijk in het log")
        stand(fase="fout: opzetten")
        raise SystemExit(1)

    naam = f"boterham-0.5B-{a.meetnaam}"
    start = (
        "cd ~/boterham && "
        "tmux new-session -d -s meetomgeving 'bash scripts/cloud/node.sh meetomgeving 2>&1 | tee -a logs/meetomgeving.log' && "
        f"FT_CHECKPOINT={a.checkpoint} FT_NAAM={naam} FT_DATA={a.data} "
        "FT_EPOCHS=1 FT_LR=2e-5 FT_GEDULD=0 bash scripts/cloud/node.sh finetunen && "
        "sleep 5 && "
        f"tmux new-session -d -s meten 'bash scripts/cloud/node.sh meten-na {a.meetnaam} "
        f"runs/{naam}/beste.pt 2>&1 | tee -a logs/meten-na.log'"
    )
    if bash("ssh", start) != 0:
        stand(fase="fout: starten")
        raise SystemExit(1)
    stand(fase="training gestart", naam=naam)
    log(f"training {naam} gestart op {ip}; meting op beste.pt staat erachter")


if __name__ == "__main__":
    main()
