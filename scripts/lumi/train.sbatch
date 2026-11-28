#!/bin/bash
# Voortrainen op LUMI-G: een rang per GCD, acht per node.
#
#   sbatch --nodes=4 --time=12:00:00 scripts/lumi/train.sbatch \
#       --preset 1.5B --verdeling fsdp --vocab-veelvoud 128 --naam boterham-1.5B ...
#
# Alles na de scriptnaam gaat ongewijzigd naar train.py.
#
# NOG NIET OP LUMI GEDRAAID. Getest is alleen de verdeling zelf (FSDP2 en DDP
# met twee rangen op een CPU, hervatten, het checkpoint in een gewoon model).
# De eerste Playground-dag gaat naar de punten met VERIFIEER hieronder.
#
#SBATCH --job-name=tartine
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Vijf minuten voor de tijdslimiet een SIGTERM naar train.py. Die schrijft dan
# laatste.pt, en de volgende job met dezelfde --naam hervat daar.
#SBATCH --signal=TERM@300
# VERIFIEER: het projectnummer staat in de toekenning.
#SBATCH --account=project_XXXXXXXXX

set -euo pipefail
mkdir -p logs

# VERIFIEER: de PyTorch-container uit de LUMI AI Factory-softwareomgeving. Het
# pad staat in de documentatie die bij de toekenning hoort; zet het hier of
# exporteer CONTAINER voor sbatch.
CONTAINER="${CONTAINER:?zet CONTAINER op de .sif van de LUMI PyTorch-omgeving}"

# Rendezvous: de eerste node van de job is het adres voor iedereen.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500

# Het snelle netwerk (Slingshot) heet op LUMI hsn0 tot hsn3. Zonder deze regel
# kan RCCL over het beheernetwerk gaan, en dat is een veelvoud trager.
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=PHB

# Caches per job op lokale schijf: MIOpen en Triton schrijven er veel kleine
# bestanden in, en op Lustre met honderden rangen tegelijk loopt dat vast.
export MIOPEN_USER_DB_PATH="/tmp/${USER}-miopen-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
export TRITON_CACHE_DIR="/tmp/${USER}-triton-${SLURM_JOB_ID}"

# VERIFIEER: elke GCD hoort bij een eigen groep van zeven CPU-kernen. Dit is
# het masker uit de LUMI-documentatie voor acht rangen per node; een verkeerde
# binding kost doorvoer zonder foutmelding.
CPU_BIND="mask_cpu:fe000000000000,fe00000000000000,fe0000,fe000000,fe,fe00,fe00000000,fe0000000000"

srun --cpu-bind="$CPU_BIND" singularity exec \
    --bind /scratch,/project,/flash \
    "$CONTAINER" \
    bash -c '
        export RANK=$SLURM_PROCID
        export LOCAL_RANK=$SLURM_LOCALID
        export WORLD_SIZE=$SLURM_NTASKS
        mkdir -p "$MIOPEN_USER_DB_PATH" "$TRITON_CACHE_DIR"
        exec python train.py "$@"
    ' _ "$@"
