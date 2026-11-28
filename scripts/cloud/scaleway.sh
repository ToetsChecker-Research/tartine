#!/usr/bin/env bash
# De laptopkant van een gehuurde kaart: repo erheen, run erop, werk eraf.
#
# Wat hier met opzet *niet* in zit: de instance huren en hem weer verwijderen.
# Dat zijn de twee handelingen die geld kosten en die niet terug te draaien
# zijn, en die horen in de console thuis waar je ziet wat je aanzet. Dit script
# begint dus bij een machine die al draait en waarvan je het IP kent.
#
#     bash scripts/cloud/scaleway.sh koppel 51.x.x.x h100
#     bash scripts/cloud/scaleway.sh opzetten      # repo, torch, tokenstromen
#     bash scripts/cloud/scaleway.sh opzetten-finetune <checkpoint> <data>  # zonder tokenstromen
#     bash scripts/cloud/scaleway.sh proef         # doorvoer meten
#     bash scripts/cloud/scaleway.sh trainen 37    # pretrainen, uren als budget
#     bash scripts/cloud/scaleway.sh volgen        # verlies, doorvoer, kosten
#     bash scripts/cloud/scaleway.sh uitleveren    # alles naar de Hub
#     bash scripts/cloud/scaleway.sh losmaken      # pas verwijderen als dit slaagt
#
# De repo gaat er met `git archive` heen en niet met `git clone`: hij is
# besloten, en een deploy-token op een machine die per uur van iemand anders is
# geweest is een sleutel die je niet terugkrijgt.
set -euo pipefail
cd "$(dirname "$0")/../.."

SSH_SLEUTEL="${SSH_SLEUTEL:-$HOME/.ssh/scaleway}"
STAAT="data/state/scaleway.env"

# Prijs per uur, exclusief btw, afgelezen van de Scaleway-API op 20-09-2026.
# Ze staan hier zodat `volgen` kan zeggen wat de run tot nu toe gekost heeft;
# een getal dat pas op de factuur verschijnt stuurt niets aan.
kaart() {
  case "$1" in
    l4)   echo "L4-1-24G 0.7875" ;;
    l40s) echo "L40S-1-48G 1.4699" ;;
    h100) echo "H100-1-80G 2.8665" ;;
    *)    echo "onbekende kaart: $1 (kies l4, l40s of h100)" >&2; exit 1 ;;
  esac
}

laad_staat() {
  [ -f "$STAAT" ] || { echo "Geen node bekend. Eerst 'koppel <ip> <kaart>'." >&2; exit 1; }
  # shellcheck disable=SC1090
  source "$STAAT"
}

op_node() { ssh -i "$SSH_SLEUTEL" -o StrictHostKeyChecking=accept-new "root@$IP" "$@"; }

uren() { python -c "print(f'{($(date +%s) - $GESTART) / 3600:.1f}')"; }
euro() { python -c "print(f'{$1 * $PRIJS:.2f}')"; }

stap="${1:-help}"
shift || true

case "$stap" in

koppel)
  IP="${1:?geef het IP van de draaiende instance}"
  soort="${2:?geef de kaart: l4, l40s of h100}"
  read -r TYPE PRIJS <<<"$(kaart "$soort")"
  mkdir -p "$(dirname "$STAAT")"
  # De starttijd is die van het koppelen en niet die van het aanmaken, dus het
  # bedrag hieronder is een ondergrens. Bedoeld om te zien of een run uit de
  # hand loopt, niet om de factuur na te rekenen.
  printf 'IP=%s\nTYPE=%s\nPRIJS=%s\nGESTART=%s\n' \
    "$IP" "$TYPE" "$PRIJS" "$(date +%s)" > "$STAAT"
  op_node "hostname; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"
  echo "gekoppeld: $TYPE op $IP, EUR $PRIJS per uur"
  ;;

opzetten)
  laad_staat
  echo "== repo erheen (git archive van HEAD, geen token op de node) =="
  op_node "mkdir -p ~/boterham"
  git archive --format=tar HEAD | op_node "tar -x -C ~/boterham"
  # De HF-token moet mee: de dataset met de tokenstromen is besloten en het
  # checkpoint gaat er straks naartoe terug. Alleen deze regel, niet de hele
  # .env, en met rechten waar alleen root bij kan. Gebruik hier bij voorkeur
  # een fijnmazige token die alleen bij `beleg-tokens` en `boterham-0.5B` mag:
  # de machine is per uur van iemand anders geweest en wordt het weer.
  grep -m1 '^HF_TOKEN=' .env | op_node "cat > ~/boterham/.env && chmod 600 ~/boterham/.env"
  echo "== python, torch, compile-controle =="
  op_node "cd ~/boterham && bash scripts/cloud/node.sh opzetten"
  echo "== tokenstromen van de Hub =="
  op_node "cd ~/boterham && bash scripts/cloud/node.sh data"
  ;;

opzetten-finetune)
  # Zoals `opzetten`, maar zonder de 20 GB tokenstromen: finetunen heeft
  # alleen de tokenizer, een checkpoint en de instructiedata nodig, en die
  # staan op de laptop. Uploaden gaat met een paar MB per seconde, dus het
  # checkpoint van 2 GB is het langste stuk (ongeveer 13 minuten).
  CKPT="${1:?geef het checkpoint waarop verder getraind wordt}"
  DATA="${2:?geef de instructiedata}"
  laad_staat
  echo "== repo erheen (git archive van HEAD, geen token op de node) =="
  op_node "mkdir -p ~/boterham"
  git archive --format=tar HEAD | op_node "tar -x -C ~/boterham"
  grep -m1 '^HF_TOKEN=' .env | op_node "cat > ~/boterham/.env && chmod 600 ~/boterham/.env"
  op_node "cd ~/boterham && mkdir -p tokenizer logs $(dirname "$CKPT") $(dirname "$DATA")"
  echo "== tokenizer, checkpoint en data =="
  for f in tokenizer/boterham.json "$CKPT" "$DATA"; do
    scp -i "$SSH_SLEUTEL" "$f" "root@$IP:boterham/$f"
  done
  # Dezelfde bytes als op de laptop, anders traint de node op iets anders dan
  # in de config komt te staan.
  for f in "$CKPT" "$DATA"; do
    hier=$(sha256sum "$f" | cut -c1-64)
    daar=$(op_node "sha256sum ~/boterham/$f" | cut -c1-64)
    [ "$hier" = "$daar" ] || { echo "hash verschilt: $f" >&2; exit 1; }
    echo "  gelijk: $f"
  done
  echo "== python, torch, compile-controle =="
  op_node "cd ~/boterham && bash scripts/cloud/node.sh opzetten"
  ;;

proef)
  laad_staat
  op_node "cd ~/boterham && bash scripts/cloud/node.sh proef"
  ;;

trainen)
  UREN="${1:?geef het aantal uren dat de pretraining mag duren}"
  laad_staat
  echo "== $UREN uur op $TYPE is ongeveer EUR $(euro "$UREN") exclusief btw =="
  op_node "cd ~/boterham && bash scripts/cloud/node.sh pretrainen $UREN"
  ;;

finetunen)
  laad_staat
  op_node "cd ~/boterham && bash scripts/cloud/node.sh finetunen"
  ;;

uitleveren)
  laad_staat
  op_node "cd ~/boterham && bash scripts/cloud/node.sh uitleveren"
  ;;

volgen)
  laad_staat
  U=$(uren)
  echo "== $TYPE, $U uur sinds koppelen, minstens EUR $(euro "$U") =="
  op_node "cd ~/boterham && tail -n 15 runs/boterham-0.5B/log.csv 2>/dev/null; \
           tail -n 5 logs/bewaker.log 2>/dev/null" || true
  ;;

ssh)
  laad_staat
  if [ "$#" -eq 0 ]; then ssh -i "$SSH_SLEUTEL" -o StrictHostKeyChecking=accept-new "root@$IP"
  else op_node "$@"; fi
  ;;

losmaken)
  # De controle vóór het verwijderen, want verwijderen is onomkeerbaar en de
  # schijf van de node is de enige plek waar het checkpoint staat zolang dit
  # niet is nagekeken. Slaagt dit, dan mag de machine in de console weg.
  laad_staat
  ONTBREEKT=0
  for f in runs/boterham-0.5B/beste.pt runs/boterham-0.5B/log.csv; do
    if op_node "test -s ~/boterham/$f" 2>/dev/null; then
      echo "  op de node: $f"
    else
      echo "  niet op de node: $f"
    fi
  done
  python - <<'PY' || ONTBREEKT=1
import os, sys
from huggingface_hub import HfApi
repo = os.environ.get("MODEL_REPO", "ToetsChecker-Research/boterham-0.5B")
token = next((r.split("=", 1)[1].strip() for r in open(".env", encoding="utf-8")
              if r.startswith("HF_TOKEN=")), None)
try:
    files = [s.rfilename for s in HfApi(token=token).repo_info(repo, repo_type="model").siblings]
except Exception as e:
    print(f"  {repo} niet leesbaar: {type(e).__name__}"); sys.exit(1)
zwaar = [f for f in files if f.endswith(".pt")]
print(f"  op de Hub: {len(files)} bestanden, waarvan {len(zwaar)} checkpoints")
for f in zwaar:
    print(f"    {f}")
sys.exit(0 if zwaar else 1)
PY
  if [ "$ONTBREEKT" = "1" ]; then
    echo
    echo "Er staat geen checkpoint op de Hub. Draai eerst 'uitleveren'; de"
    echo "machine verwijderen kost je nu de hele run." >&2
    exit 1
  fi
  rm -f "$STAAT"
  echo
  echo "Het werk staat op de Hub. De instance mag in de console weg, en"
  echo "verwijderen is het enige dat de klok stilzet: stoppen loopt door."
  ;;

*)
  sed -n '2,17p' "$0"
  exit 1
  ;;
esac
