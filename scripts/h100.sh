#!/usr/bin/env bash
# De 0,5B-run op een gehuurde H100-node, van kale machine tot checkpoint.
#
# Waarom dit een script is en geen paragraaf in de README: de volgorde is niet
# vrij en twee van de stappen zijn pas een uur later fout gebleken als je ze
# overslaat. Draai hem regel voor regel of in zijn geheel; elke stap is
# hervatbaar.
#
#     bash scripts/h100.sh voorbereiden     # eenmalig, na het opzetten van de node
#     bash scripts/h100.sh proefdraai       # doorvoer meten, budget bepalen
#     bash scripts/h100.sh pretrainen
#     bash scripts/h100.sh finetunen
#     bash scripts/h100.sh meten
set -euo pipefail
cd "$(dirname "$0")/.."

# Hoeveel kaarten deze node heeft. Op één H100 is dit gewoon 1 en werkt alles
# precies hetzelfde, alleen langzamer.
GPUS="${GPUS:-$(python -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 1)}"

# Het tokenbudget van de pretraining. 10 miljard is 20 tokens per parameter bij
# 490M, precies de Chinchilla-verhouding, en op een H100 PCIe is dat ongeveer
# 35 uur. Meer is voor een klein model normaal gesproken beter, maar niet op
# dit corpus: `mix.haalbaar_budget` staat op 5,0B, en boven de 10B bestaat de
# aanwas vooral uit vijfde en zesde epochs van dezelfde Wikipedia. Meer budget
# loont pas nadat er meer Nederlands is opgehaald.
#
# Zie `bash scripts/h100.sh proefdraai`: die meet de doorvoer op de gehuurde
# kaart en rekent het budget om naar de uren die je te besteden hebt, want de
# 35 uur hierboven is een schatting.
BUDGET_TOKENS="${BUDGET_TOKENS:-10000000000}"
SEQ_LEN=2048

# Op 80 GB is de batch van de laptop (8) zonde van de kaart: hoe groter de
# micro-batch, hoe minder de kaart op kernelstarts en op het laden van de
# gewichten wacht. 16 past met ruimte over; 24 past meestal ook en is een paar
# procent sneller. De proefdraai meet het, in plaats van het te geloven.
MICRO_BATCH="${MICRO_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"

stap="${1:-help}"

case "$stap" in

voorbereiden)
  echo "== 1. PyTorch met CUDA 12 =="
  # Een cu118-build draait op een H100 maar mist de Hopper-paden in cuBLAS en
  # cuDNN. Dit is de stap die je niet moet overslaan; zie requirements.txt.
  python - <<'PY'
import torch, sys
cuda = torch.version.cuda or "geen"
print(f"  torch {torch.__version__}, CUDA {cuda}")
if not cuda.startswith("12"):
    print("  !! Dit is geen cu12x-build. Installeer:")
    print("     pip install torch --index-url https://download.pytorch.org/whl/cu124")
    sys.exit(1)
if torch.cuda.is_available():
    print(f"  {torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}")
PY

  echo "== 2. De dataset ophalen =="
  echo "   De tokenstromen (data/bin/) en de instructiedata komen van"
  echo "   HuggingFace; zie het commando in de README onder 'dataset'."
  test -f data/bin/meta.json || {
    echo "   !! data/bin/meta.json ontbreekt. Zonder de tokenstromen valt er"
    echo "      niets te trainen. Haal de dataset op of draai de corpusbouw."
    exit 1
  }

  echo "== 3. Wat de mix bij dit budget doet =="
  python - "$BUDGET_TOKENS" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, ".")
from src.data import mix
meta = json.loads(Path("data/bin/meta.json").read_text(encoding="utf-8"))
per_bron = meta.get("tokens_per_bron") or {}
budget = int(sys.argv[1])
g = mix.begrensd(per_bron, budget)
en = sum(w for b, w in g.items() if b in mix.ENGELSE_VERDELING)
print(f"  Nederlands {100*(1-en):.1f}%   Engels {100*en:.1f}%")
print(f"  haalbaar budget binnen de epoch-grenzen: "
      f"{mix.haalbaar_budget(per_bron)/1e9:.1f}B tokens")
for b, w in sorted(g.items(), key=lambda x: -x[1])[:10]:
    ep = w * budget / max(per_bron.get(b, 1), 1)
    print(f"    {b:<20}{100*w:5.1f}%   {ep:5.1f} epochs")
PY
  ;;

proefdraai)
  # Met compile aan, want zonder compile meet je een ander programma dan het
  # programma dat straks 30 uur draait. Kost een minuut of tien en bespaart
  # daar makkelijk een uur van terug.
  #
  # Veertig stappen en niet twaalf. Bij twaalf stappen met log_every 10 komt er
  # precies een venster uit, en dat venster bevat de opstart: de allocator die
  # zijn eerste blokken pakt, de eerste page faults op de memmaps, en tot
  # 20-09 ook een hercompilatie. Gemeten op de H100 was dat 7,2 seconden vast,
  # waardoor de proefdraai 36.504 tok/s meldde terwijl de marginale doorvoer
  # 80.292 was. Een meting die maar een punt oplevert kan zichzelf niet
  # controleren; met vier vensters leest `tail -1` er een die warm is.
  UREN="${UREN:-26}"
  echo "== proefdraai: doorvoer meten op deze kaart =="
  for MB in 8 16 24 32; do
    rm -rf "runs/proef-$MB"
    if python -u train.py --preset base --naam "proef-$MB"         --seq-len "$SEQ_LEN" --micro-batch "$MB" --grad-accum 4         --steps 40 --eval-every 999 --save-every 999 --opnieuw >"logs/proef-$MB.log" 2>&1
    then
      TPS=$(tail -n +2 "runs/proef-$MB/log.csv" | tail -1 | cut -d, -f6)
      echo "  micro-batch $MB: ${TPS:-?} tokens/s"
    else
      echo "  micro-batch $MB: past niet (zie logs/proef-$MB.log)"
    fi
  done
  echo
  echo "  Neem de hoogste doorvoer T en reken: BUDGET_TOKENS = T * 3600 * $UREN"
  echo "  Zet dan MICRO_BATCH en BUDGET_TOKENS in de omgeving en start"
  echo "  'pretrainen'. Het schema is wsd, dus het budget vastzetten voordat"
  echo "  je begint is geen keuze voor altijd: verlengen mag zolang je in het"
  echo "  vlakke stuk zit."
  ;;

pretrainen)
  STAPPEN=$(python -c "print(int($BUDGET_TOKENS / ($MICRO_BATCH * $GRAD_ACCUM * $SEQ_LEN * $GPUS)))")
  echo "== pretrainen: $GPUS GPU('s), $STAPPEN stappen, $((BUDGET_TOKENS/1000000000))B tokens =="
  torchrun --standalone --nproc_per_node="$GPUS" train.py \
    --preset base --naam boterham-0.5B \
    --seq-len "$SEQ_LEN" --micro-batch "$MICRO_BATCH" --grad-accum "$GRAD_ACCUM" \
    --steps "$STAPPEN" --lr 3e-4 --schema wsd
  ;;

finetunen)
  echo "== finetunen op de instructiedata =="
  python -u finetune.py \
    --checkpoint runs/boterham-0.5B/beste.pt \
    --naam sft-0.5B \
    --data data/instructie/alles.jsonl.gz \
    --epochs 2
  ;;

meten)
  echo "== EuroEval =="
  echo "   Start de server en draai euroeval ertegen; zie"
  echo "   src/evaluation/serveer.py voor het waarom van die omweg."
  python -m src.evaluation.meet_taken runs/sft-0.5B/beste.pt
  ;;

*)
  sed -n '2,12p' "$0"
  exit 1
  ;;
esac
