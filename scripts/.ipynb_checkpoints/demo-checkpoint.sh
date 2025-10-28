#!/bin/bash
python agamotto/eval/run_agamotto.py \
    --model-path checkpoints/agamotto\
    --image-file image.jpg \
    --query "Describe this image" \
    --temperature 0. \
    --conv-mode phi3_instruct