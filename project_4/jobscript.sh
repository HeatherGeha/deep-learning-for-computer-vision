#!/bin/sh
### ------------- specify queue name ----------------
#BSUB -q c02516
### ------------- specify gpu request----------------
#BSUB -gpu "num=1:mode=exclusive_process"
### ------------- specify job name ----------------
#BSUB -J proj4_classifier
### ------------- specify number of cores ----------------
#BSUB -n 4
#BSUB -R "span[hosts=1]"
### ------------- specify CPU memory requirements ----------------
#BSUB -R "rusage[mem=10GB]"
### ------------- specify wall-clock time ----------------
#BSUB -W 02:00
### ------------- log files ----------------
#BSUB -o run_%J.out
#BSUB -e run_%J.err

# Usage (from project_4):  bsub < jobscript.sh
#   other model:           MODEL=cnn bsub -env "all" < jobscript.sh

module load python3/3.11.9
source ~/venv_02516/bin/activate

cd ~/deep-learning-for-computer-vision/project_4

MODEL=${MODEL:-resnet18}
EPOCHS=${EPOCHS:-20}
SEED=${SEED:-42}

echo "Running Model: ${MODEL} | Epochs: ${EPOCHS} | Seed: ${SEED}"
python main.py --model ${MODEL} --epochs ${EPOCHS} --seed ${SEED} --num_workers 4
