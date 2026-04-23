#!/bin/bash
mkdir -p outputs

python3 test.py --test_script qwen2_std.json --seed 2155929800
python3 test.py --test_script qwen2_std_strong.json --seed 2155929800
python3 test.py --test_script qwen2_tmp2.json --seed 2155929800
python3 test.py --test_script qwen2_tmp2_strong.json --seed 2155929800
python3 test.py --test_script llama2_std.json --seed 2155929800
python3 test.py --test_script llama3_tmp2.json --seed 2155929800

python3 test.py --test_script qwen2_std.json --seed 3210566581
python3 test.py --test_script qwen2_std_strong.json --seed 3210566581
python3 test.py --test_script qwen2_tmp2.json --seed 3210566581
python3 test.py --test_script qwen2_tmp2_strong.json --seed 3210566581
python3 test.py --test_script llama2_std.json --seed 3210566581
python3 test.py --test_script llama3_tmp2.json --seed 3210566581

python3 test.py --test_script qwen2_std.json --seed 3132753383
python3 test.py --test_script qwen2_std_strong.json --seed 3132753383
python3 test.py --test_script qwen2_tmp2.json --seed 3132753383
python3 test.py --test_script qwen2_tmp2_strong.json --seed 3132753383
python3 test.py --test_script llama2_std.json --seed 3132753383
python3 test.py --test_script llama3_tmp2.json --seed 3132753383

python3 test.py --test_script qwen2_std.json --seed 517798609
python3 test.py --test_script qwen2_std_strong.json --seed 517798609
python3 test.py --test_script qwen2_tmp2.json --seed 517798609
python3 test.py --test_script qwen2_tmp2_strong.json --seed 517798609
python3 test.py --test_script llama2_std.json --seed 517798609
python3 test.py --test_script llama3_tmp2.json --seed 517798609

python3 test.py --test_script qwen2_std.json --seed 929093658
python3 test.py --test_script qwen2_std_strong.json --seed 929093658
python3 test.py --test_script qwen2_tmp2.json --seed 929093658
python3 test.py --test_script qwen2_tmp2_strong.json --seed 929093658
python3 test.py --test_script llama2_std.json --seed 929093658
python3 test.py --test_script llama3_tmp2.json --seed 929093658
