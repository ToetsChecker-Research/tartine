#!/usr/bin/env bash
# De 0,5B-run op een gehuurde node, van lege machine tot checkpoint op de Hub.
#
# Verschil met scripts/h100.sh: die gaat ervan uit dat de repo en de data er al
# staan. Dit script haalt ze op, en het bewaakt de run. Dat tweede is hier geen
# luxe: een run die 's nachts omvalt kost op een gehuurde kaart geld per uur dat
# niemand het merkt, en een gestopte GPU-instance blijft bij Scaleway gewoon
# doorlopen. Vandaar dat de bewaker het checkpoint naar de Hub duwt zodra hij
# ingrijpt: daarna mag de machine weg zonder dat er iets verloren gaat.
#
#     bash node.sh opzetten            # python, torch, repo
#     bash node.sh data                # tokenstromen van de Hub
#     bash node.sh proef               # doorvoer meten, micro-batch kiezen
#     bash node.sh pretrainen 37       # in tmux, met bewaker, 37 uur budget
#     bash node.sh finetunen
#     bash node.sh uitleveren
set -euo pipefail

REPO_GIT="${REPO_GIT:-https://github.com/ToetsChecker-Research/boterham.git}"
TOKEN_REPO="${TOKEN_REPO:-ToetsChecker-Research/beleg-tokens}"
MODEL_REPO="${MODEL_REPO:-ToetsChecker-Research/boterham}"
WERK="${WERK:-$HOME/boterham}"
MICRO_BATCH="${MICRO_BATCH:-16}"
SEQ_LEN=2048
GPUS="${GPUS:-$(python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null || echo 1)}"
# Tokens per optimizerstap, over alle rangen samen. Dit is de knop die het
# leergedrag bepaalt; micro-batch en grad-accum verdelen hem alleen over de
# kaart. 524.288 is 16 x 16 x 2048, waar de eerdere vaste instelling op uitkwam.
DOEL_TOKENS_PER_STAP="${DOEL_TOKENS_PER_STAP:-524288}"

# huggingface_hub pakt HF_TOKEN vanzelf op, dus dit is alles wat er nodig is om
# bij de besloten tokenrepo en de modelrepo te kunnen. Uit .env en niet uit de
# repo-modules: `publiceer_hf` trekt pyarrow binnen, en dat is een installatie
# van een halve minuut om een regel tekst te lezen.
if [ -z "${HF_TOKEN:-}" ] && [ -f "$WERK/.env" ]; then
  HF_TOKEN=$(grep -m1 '^HF_TOKEN=' "$WERK/.env" | cut -d= -f2-)
  export HF_TOKEN
fi

stap="${1:-help}"
shift || true

case "$stap" in

opzetten)
  command -v nvidia-smi >/dev/null || {
    echo "Geen nvidia-smi. Dit is geen GPU OS image; op kale Ubuntu ben je een"
    echo "uur aan CUDA kwijt terwijl de klok loopt. Kies een andere image."
    exit 1; }
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  apt-get update -qq && apt-get install -y -qq python3-pip python3-venv tmux git >/dev/null
  [ -d "$WERK" ] || git clone -q "$REPO_GIT" "$WERK"
  cd "$WERK"
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install -q --upgrade pip
  pip install -q torch --index-url https://download.pytorch.org/whl/cu124
  pip install -q numpy tokenizers huggingface_hub transformers
  python - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} | {p.name} | {p.total_memory/1e9:.0f} GB "
      f"| bf16 {torch.cuda.is_bf16_supported()}")
assert (torch.version.cuda or "").startswith("12"), "geen cu12x-build"
PY
  # torch.compile valt stil terug op eager als triton niet bij torch past, en
  # dat kost de helft van de doorvoer zonder dat er iets stuk lijkt. Nu meten,
  # niet over dertig uur.
  python - <<'PY'
import sys, torch
sys.path.insert(0, ".")
from src.model import build_model
m = torch.compile(build_model("tiny").cuda())
x = torch.zeros((1, 64), dtype=torch.long, device="cuda")
m(x, labels=x)["loss"].backward()
print("compile werkt")
PY
  ;;

finetune-data)
  cd "$WERK"
  source .venv/bin/activate
  python - "$TOKEN_REPO" "$MODEL_REPO" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

# Voor SFT zijn de twintig GB aan pretraining-tokenstromen niet nodig. Alleen
# deze drie bestanden ophalen scheelt op een betaalde node ruim tien minuten
# downloaden en uitpakken.
pad = Path(snapshot_download(sys.argv[1], repo_type="dataset", max_workers=8,
                             allow_patterns=["boterham.json", "alles.jsonl.gz"]))
Path("tokenizer").mkdir(exist_ok=True)
Path("data/instructie").mkdir(parents=True, exist_ok=True)
shutil.copy2(pad / "boterham.json", "tokenizer/boterham.json")
shutil.copy2(pad / "alles.jsonl.gz", "data/instructie/alles.jsonl.gz")

checkpoint = Path(hf_hub_download(sys.argv[2], "boterham-0.5B/beste.pt"))
doel = Path("runs/boterham-0.5B/beste.pt")
doel.parent.mkdir(parents=True, exist_ok=True)
if not doel.exists() or doel.stat().st_size != checkpoint.stat().st_size:
    shutil.copy2(checkpoint, doel)
print(f"SFT-data klaar; checkpoint {doel.stat().st_size/1e9:.2f} GB")
PY
  ;;

data)
  cd "$WERK"
  source .venv/bin/activate
  python - "$TOKEN_REPO" <<'PY'
import gzip, shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download

# De tokenrepo is besloten. Zonder token is het antwoord een 404 die eruitziet
# als "die dataset bestaat niet"; HF_TOKEN staat hierboven in de omgeving.
pad = Path(snapshot_download(sys.argv[1], repo_type="dataset", max_workers=16))
bin_dir = Path("data/bin")
bin_dir.mkdir(parents=True, exist_ok=True)
for f in sorted(pad.glob("*.bin.gz")):
    doel = bin_dir / f.name[:-3]
    if doel.exists() and doel.stat().st_size:
        continue
    with gzip.open(f, "rb") as i, doel.open("wb") as o:
        shutil.copyfileobj(i, o, length=32 << 20)
    print(f"  uitgepakt {doel.name} ({doel.stat().st_size/1e9:.2f} GB)", flush=True)
shutil.copy2(pad / "meta.json", bin_dir / "meta.json")
Path("tokenizer").mkdir(exist_ok=True)
shutil.copy2(pad / "boterham.json", "tokenizer/boterham.json")
Path("data/instructie").mkdir(parents=True, exist_ok=True)
shutil.copy2(pad / "alles.jsonl.gz", "data/instructie/alles.jsonl.gz")
n = sum(p.stat().st_size for p in bin_dir.glob("*.bin"))
print(f"klaar: {n/1e9:.1f} GB aan tokenstromen")
PY
  ;;

proef)
  cd "$WERK"
  source .venv/bin/activate
  mkdir -p logs
  bash scripts/h100.sh proefdraai
  ;;

pretrainen)
  UREN="${1:?geef het aantal uren dat de pretraining mag duren}"
  cd "$WERK"
  source .venv/bin/activate
  mkdir -p logs
  # De micro-batch komt uit de proefdraai en staat niet vast. Die sweept 8 tot
  # 32, en de snelste wint; hem hier op 16 vastzetten zou het budget rekenen uit
  # de doorvoer van een andere instelling dan er draait.
  if [ "${TPS:-0}" = "0" ]; then
    read -r TPS MICRO_BATCH <<<"$(
      for f in runs/proef-*/log.csv; do
        mb=$(basename "$(dirname "$f")" | sed 's/proef-//')
        echo "$(tail -n +2 "$f" | tail -1 | cut -d, -f6) $mb"
      done | sort -n | tail -1)"
    [ -n "${TPS:-}" ] || {
      echo "Geen proefdraai gevonden. Draai eerst 'proef', of geef"
      echo "TPS=<tokens per seconde> en MICRO_BATCH=<n> mee."; exit 1; }
  fi
  # De effectieve batch blijft gelijk ongeacht welke micro-batch het snelst
  # bleek: die bepaalt het leergedrag, de micro-batch alleen hoe het over de
  # kaart verdeeld wordt. Met meer dan een rang telt elke rang mee.
  GRAD_ACCUM=$(python3 -c "print(max(1, round($DOEL_TOKENS_PER_STAP / ($MICRO_BATCH * $SEQ_LEN * $GPUS))))")
  # Het budget volgt uit de gemeten doorvoer en niet uit een tabel. Tien procent
  # marge voor de evaluatie om de 250 stappen en het wegschrijven van de
  # checkpoints. Het schema is wsd, dus het budget nu vastzetten sluit verlengen
  # later niet uit.
  BUDGET=$(python3 -c "print(int($TPS * 3600 * $UREN * 0.90))")
  STAPPEN=$(python3 -c "print(int($BUDGET / ($MICRO_BATCH * $GRAD_ACCUM * $SEQ_LEN * $GPUS)))")
  echo "$TPS tokens/s bij micro-batch $MICRO_BATCH op $GPUS kaart(en)"
  echo "$UREN uur -> $BUDGET tokens, $STAPPEN stappen van $((MICRO_BATCH * GRAD_ACCUM * SEQ_LEN * GPUS)) tokens"
  tmux new-session -d -s boterham \
    "source .venv/bin/activate; torchrun --standalone --nproc_per_node=$GPUS \
       train.py --preset base --naam boterham-0.5B \
       --seq-len $SEQ_LEN --micro-batch $MICRO_BATCH --grad-accum $GRAD_ACCUM \
       --steps $STAPPEN --lr 3e-4 --schema wsd 2>&1 | tee -a logs/pretrain.log"
  tmux new-session -d -s bewaker \
    "bash scripts/cloud/node.sh bewaker $UREN $STAPPEN 2>&1 | tee -a logs/bewaker.log"
  echo "draait in tmux. 'tmux attach -t boterham' om mee te kijken."
  ;;

bewaker)
  # Drie dingen bewaken, want ze zien er in een log hetzelfde uit: een run die
  # stilstaat, een run die klaar is, en een run die zijn tijd op heeft. De maat
  # is of log.csv nog groeit, en niet of het proces leeft; een proces dat leeft
  # en niets doet is precies het ziektebeeld dat dit project al twee keer een
  # nacht heeft gekost.
  #
  # Bij een run die zijn stappen afmaakt gaat de bewaker door naar finetunen en
  # uitleveren. Zonder dat staat de kaart na het pretrainen stil te draaien op
  # bijna drie euro per uur tot iemand wakker wordt, en dat is een nacht
  # waarvoor je betaalt zonder dat er iets gebeurt.
  UREN="${1:-48}"
  STAPPEN_DOEL="${2:-0}"
  cd "$WERK"
  EINDE=$(( $(date +%s) + $(python3 -c "print(int($UREN*3600))") + 1800 ))
  STIL=1800
  LOG=runs/boterham-0.5B/log.csv

  # Waar of de run zijn laatste stap gehaald heeft. Zonder doel (of zonder log)
  # luidt het antwoord nee, want dan is doorgaan naar finetunen een gok.
  af() {
    [ "$STAPPEN_DOEL" -gt 0 ] || return 1
    [ -f "$LOG" ] || return 1
    local laatste
    laatste=$(tail -n +2 "$LOG" | tail -1 | cut -d, -f1)
    [ -n "$laatste" ] && [ "$laatste" -ge "$STAPPEN_DOEL" ]
  }

  while true; do
    sleep 120
    # pgrep, niet een enkele PID: onder torchrun is het er een per rang, en
    # dan faalt `kill -INT "$PID"` op een variabele met regeleindes erin.
    if ! pgrep -f "train.py --preset base" >/dev/null; then
      echo "$(date -Is) trainproces weg; checkpoint veiligstellen"
      bash scripts/cloud/node.sh wegschrijven || true
      if af; then
        echo "$(date -Is) stap $STAPPEN_DOEL gehaald; door naar finetunen"
        bash scripts/cloud/node.sh finetunen || {
          echo "$(date -Is) finetunen mislukt; pretraincheckpoint staat op de Hub"; exit 3; }
        bash scripts/cloud/node.sh uitleveren || {
          echo "$(date -Is) uitleveren mislukt; checkpoints staan wel op de Hub"; exit 4; }
        echo "$(date -Is) alles staat op de Hub. De instance mag weg."
      else
        echo "$(date -Is) run is voortijdig gestopt; niet finetunen op een halve checkpoint"
      fi
      exit 0
    fi
    if [ -f "$LOG" ] && [ $(( $(date +%s) - $(stat -c %Y "$LOG") )) -gt "$STIL" ]; then
      echo "$(date -Is) $STIL s geen regel geschreven; netjes stoppen"
      pkill -INT -f "train.py --preset base" || true
      sleep 600
      bash scripts/cloud/node.sh wegschrijven || true
      exit 1
    fi
    if [ "$(date +%s)" -gt "$EINDE" ]; then
      echo "$(date -Is) tijdsbudget op; netjes stoppen"
      pkill -INT -f "train.py --preset base" || true
      sleep 600
      bash scripts/cloud/node.sh wegschrijven || true
      exit 2
    fi
  done
  ;;

wegschrijven)
  # Alles wat waarde heeft naar de Hub, zodat de machine weg kan. Een gestopte
  # GPU-instance kost bij Scaleway door; verwijderen is het enige dat helpt, en
  # dat durf je pas als het checkpoint ergens anders staat.
  cd "$WERK"
  source .venv/bin/activate
  python - "$MODEL_REPO" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi()
repo = sys.argv[1]
api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
for map_ in ("runs/boterham-0.5B", "runs/sft-0.5B"):
    p = Path(map_)
    if not p.exists():
        continue
    for f in sorted(p.iterdir()):
        if f.suffix in (".pt", ".csv", ".json"):
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{p.name}/{f.name}",
                            repo_id=repo, repo_type="model")
            print("omhoog:", p.name, f.name, flush=True)
PY
  ;;

finetunen)
  cd "$WERK"
  source .venv/bin/activate
  mkdir -p logs
  # Houd de globale batch rond de eerder gemeten 68k tokens. Elke L4 heeft
  # maar 24 GB: geheugen wordt niet tussen kaarten gepoold, dus het lokale
  # tokenbudget blijft bewust conservatief. Korte voorbeelden mogen wel met
  # meer dan 32 tegelijk, anders staat de kaart op kernelstarts te wachten.
  MICRO_TOKENS="${MICRO_TOKENS:-6144}"
  MAX_MICRO_BATCH="${MAX_MICRO_BATCH:-128}"
  GRAD_ACCUM=$(python3 -c "print(max(1, round(67584 / ($MICRO_TOKENS * $GPUS))))")
  # De standaard is ronde 1, zodat die run te herhalen blijft. Ronde 2:
  #   FT_CHECKPOINT=runs/boterham-0.5B-sft/beste.pt FT_NAAM=boterham-0.5B-r2 \
  #   FT_DATA=data/instructie/ronde2-schoon.jsonl.gz FT_EPOCHS=1 FT_LR=2e-5 \
  #   FT_GEDULD=4 bash scripts/cloud/node.sh finetunen
  FT_CHECKPOINT="${FT_CHECKPOINT:-runs/boterham-0.5B/beste.pt}"
  FT_NAAM="${FT_NAAM:-sft-0.5B}"
  FT_DATA="${FT_DATA:-data/instructie/alles.jsonl.gz}"
  FT_EPOCHS="${FT_EPOCHS:-2}"
  FT_LR="${FT_LR:-5e-5}"
  FT_GEDULD="${FT_GEDULD:-0}"
  tmux new-session -d -s finetune \
    "set -o pipefail; source .venv/bin/activate; \
     torchrun --standalone --nproc_per_node=$GPUS finetune.py \
       --checkpoint $FT_CHECKPOINT --naam $FT_NAAM \
       --data $FT_DATA --epochs $FT_EPOCHS --lr $FT_LR --geduld $FT_GEDULD \
       --micro-tokens $MICRO_TOKENS --max-micro-batch $MAX_MICRO_BATCH \
       --grad-accum $GRAD_ACCUM 2>&1 | tee -a logs/finetune.log"
  echo "finetuning draait in tmux op $GPUS GPU's; grad_accum=$GRAD_ACCUM"
  ;;

meetomgeving)
  # EuroEval 18 en 15.16 elk in een eigen omgeving, zoals op de proefnode van
  # 08-11-2026. 15.16 heeft geen bovengrenzen op zijn afhankelijkheden, dus de
  # rest moet uit dezelfde tijd komen (docs/techniek.md). Kan naast een
  # training draaien: het is alleen pip.
  cd "$WERK"
  [ -x .venv-ee18/bin/euroeval ] || {
    python3 -m venv .venv-ee18
    .venv-ee18/bin/pip install -q --upgrade pip
    .venv-ee18/bin/pip install -q "euroeval==18.0.0"; }
  [ -x .venv-ee15/bin/euroeval ] || {
    python3 -m venv .venv-ee15
    .venv-ee15/bin/pip install -q --upgrade pip
    .venv-ee15/bin/pip install -q "euroeval==15.16.0"
    .venv-ee15/bin/pip install -q "transformers>=4.51,<4.56" "datasets>=3,<4" "huggingface_hub<1.0" "pyarrow<18"; }
  .venv-ee18/bin/euroeval --help > /dev/null && .venv-ee15/bin/euroeval --help > /dev/null
  echo "meetomgeving klaar: EuroEval 18 en 15.16"
  ;;

meten-na)
  # Wacht tot de tmux-sessie `finetune` weg is en meet dan `beste.pt`.
  # Op `beste.pt` en niet op `eind.pt`, want finetune.py schrijft alleen
  # `beste.pt` en `laatste.pt`; de wachter van 08-11-2026 keek naar `eind.pt`
  # en deed daardoor niets.
  NAAM="${1:?geef de meetnaam, bijvoorbeeld r4}"
  CKPT="${2:?geef het checkpoint, bijvoorbeeld runs/boterham-0.5B-r4/beste.pt}"
  cd "$WERK"
  while tmux has-session -t finetune 2>/dev/null; do sleep 60; done
  [ -s "$CKPT" ] || { echo "geen $CKPT na de training, niets gemeten" >&2; exit 1; }
  # Klaar met pip voordat er gemeten wordt; die stap loopt naast de training.
  while tmux has-session -t meetomgeving 2>/dev/null; do sleep 30; done
  mkdir -p logs/meten
  bash scripts/cloud/meten.sh "$NAAM" "$CKPT" 2>&1 | tee "logs/meten/$NAAM-alles.log"
  ;;

uitleveren)
  cd "$WERK"
  source .venv/bin/activate
  python -m src.evaluation.export_hf runs/sft-0.5B/beste.pt \
    --uit export/boterham-0.5B --controleer
  # De modelkaart uit de cijfers van de run zelf, met de dataset in de
  # YAML-kop. Dat veld is wat het model en het corpus op de Hub aan elkaar
  # knoopt; zonder dat staat er nergens dat ze bij elkaar horen.
  python -m src.evaluation.modelkaart --uit export/boterham-0.5B
  bash scripts/cloud/node.sh wegschrijven
  python - "$MODEL_REPO" <<'PY'
import sys
from huggingface_hub import HfApi

api = HfApi()
repo = sys.argv[1]
# Naar de wortel van de repo en niet naar een submap: transformers zoekt
# config.json daar, en de Hub herkent het pas als model als het er staat. De
# ruwe checkpoints blijven in hun eigen map; die zijn niet om te laden.
api.upload_folder(folder_path="export/boterham-0.5B", path_in_repo=".",
                  repo_id=repo, repo_type="model")
# Openbaar, want dat is het punt van dit project, en de kruisverwijzing naar
# de dataset werkt alleen tussen twee openbare repo's. Pas hier en niet bij
# `wegschrijven`: die draait ook als de bewaker ingrijpt, en een half model
# dat per ongeluk openbaar staat krijg je niet meer ongezien.
api.update_repo_settings(repo_id=repo, repo_type="model", private=False)
print(f"export staat op https://huggingface.co/{repo} en is openbaar")
PY
  echo
  echo "Klaar. Verwijder de instance in de console; stoppen is niet genoeg."
  ;;

*)
  sed -n '2,17p' "$0"
  exit 1
  ;;
esac
