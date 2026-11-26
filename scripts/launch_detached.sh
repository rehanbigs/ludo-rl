#!/bin/bash
# Run long trainings detached from any SSH session (started by Windows Task Scheduler).
# Usage: scripts/launch_detached.sh   (edit the runs below)
source ~/venvs/ludo/bin/activate
export PYTHONNOUSERSITE=1
cd ~/ludo-rl
mkdir -p logs
python -m ludo_rl.train_gpu --config configs/ppo_gpu.yaml --set name=long_h256 gpu_mem_fraction=0.45 > logs/long_h256.log 2>&1 &
python -m ludo_rl.train_gpu --config configs/ppo_gpu.yaml --set name=long_h512x3 hidden=512 layers=3 lr=5.0e-4 gpu_mem_fraction=0.45 > logs/long_h512x3.log 2>&1 &
wait
