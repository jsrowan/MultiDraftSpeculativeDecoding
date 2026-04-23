#!/bin/bash
mkdir -p outputs

python3 test_divergence.py --test_script "qwen2_divergence.json" --seed 2155929800
python3 test_divergence.py --test_script "qwen2_divergence.json" --seed 3210566581
python3 test_divergence.py --test_script "qwen2_divergence.json" --seed 3132753383
python3 test_divergence.py --test_script "qwen2_divergence.json" --seed 517798609
python3 test_divergence.py --test_script "qwen2_divergence.json" --seed 929093658
