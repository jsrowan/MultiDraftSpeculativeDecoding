## Python Environment Setup

To replicate the Python environment used for the experiments, first install the appropriate version of PyTorch for your system from https://pytorch.org/get-started/locally/.
Then, go to the `code` folder and run
```
pip install -r requirements.txt
```

## Speculative Decoding Experiments Script

Executing `run_all.sh` in the `code/SpeculativeDecoding` directory will run all the tests used in the paper.
To run the script, you will need to do `chmod +x run_all.sh` to make it executable.
Before doing so, please download the model weights and associated files for Qwen2.5-0.5B and Qwen2.5-7B.
This can be done by executing the following commands in the `code/SpeculativeDecoding/model-weights` directory:
    - `git clone https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct`
    - `git clone https://huggingface.co/Qwen/Qwen2.5-7B-Instruct`
