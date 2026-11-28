#!/usr/bin/env bash
# Zet een verse GPU-instance klaar voor Boterham.
#
# Draait op een Scaleway GPU OS image (Ubuntu met NVIDIA-drivers). Kies zo'n
# image: op een kale Ubuntu ben je een uur kwijt aan CUDA installeren terwijl de
# klok loopt, en dat uur kost meer dan de rest van je rooktest.
set -euo pipefail

echo "== controle vooraf =="
if ! command -v nvidia-smi >/dev/null; then
  echo "Geen nvidia-smi gevonden. Deze image heeft geen GPU-drivers."
  echo "Kies bij het aanmaken een 'GPU OS' image in plaats van kale Ubuntu."
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo
echo "== python en afhankelijkheden =="
apt-get update -qq
apt-get install -y -qq python3-pip python3-venv tmux rsync >/dev/null

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q --upgrade pip

# Laat pip zelf de CUDA-build kiezen die bij de driver hoort. Een torch die niet
# bij je driver past geeft geen nette foutmelding maar valt terug op CPU, en dan
# betaal je GPU-tarief voor CPU-snelheid.
pip install -q torch --index-url https://download.pytorch.org/whl/cu124
pip install -q numpy tokenizers requests datasets huggingface_hub

echo
echo "== controle achteraf =="
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda beschikbaar:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name} | {p.total_memory/1e9:.0f} GB | sm_{p.major}{p.minor} "
          f"| bf16: {torch.cuda.is_bf16_supported()}")
else:
    raise SystemExit("CUDA niet beschikbaar; torch draait op CPU. Stop de "
                     "instance voordat je verder betaalt.")
PY

echo
echo "== architectuurtest =="
python scripts/test_model.py

cat <<'EOF'

Klaar. Volgende stappen:

  1. Bins uploaden vanaf je laptop:
       scp -r data/bin tokenizer root@<ip>:$(pwd)/data/

  2. Rooktest van honderd stappen:
       source .venv/bin/activate
       python train.py --preset lite --naam rooktest --steps 100 \
           --micro-batch 16 --grad-accum 8 --eval-every 50

     Kijk naar de kolom tok/s en naar VRAM. Zit je boven 92% van het geheugen,
     verlaag micro_batch en verhoog grad_accum met dezelfde factor.

  3. De echte run in tmux, zodat ssh afsluiten hem niet meeneemt:
       tmux new -s boterham
       python train.py --preset lite --steps 16000 --micro-batch 16 --grad-accum 8

  4. Checkpoint ophalen en de instance verwijderen. Een vergeten instance
     kost gewoon door.
EOF
