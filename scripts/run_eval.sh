#!/bin/bash

TASK_NAME="test_pvqa"
CHECKPOINTS="checkpoints/agamotto"
python agamotto/eval/model_vqa.py \
    --model-path $CHECKPOINTS\
    --question-file dataset/SLAKE_RAD_PATH/3vqa/$TASK_NAME.jsonl \
    --image-folder dataset/SLAKE_RAD_PATH/3vqa/images \
    --answers-file eval_dir/$CHECKPOINTS/$TASK_NAME.jsonl \
    --temperature 0. \
    --conv-mode phi3_instruct

python agamotto/eval/eval_slake_rad_vqa.py \
    --gt dataset/SLAKE_RAD_PATH/3vqa/$TASK_NAME.json \
    --pred eval_dir/$CHECKPOINTS/$TASK_NAME.jsonl \