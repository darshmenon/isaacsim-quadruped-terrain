#!/bin/bash
# Waits for the UR10 Isaac Sim training job (pid passed as $1) to exit,
# then starts quadruped-terrain training so the two GPU-heavy Isaac Sim
# jobs never run concurrently on this machine's 15GB RAM / 12GB VRAM.
UR_PID="$1"
cd /home/asimov/isaacsim-quadruped-terrain
while kill -0 "$UR_PID" 2>/dev/null; do
    sleep 20
done
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python train.py --headless --timesteps 1000000 \
    --resume models/anymal_terrain_150000_steps.zip \
    > "logs/train_$(date +%s).log" 2>&1
