## Code

To replicate the Python environment used for the experiments, first install the appropriate version of PyTorch for your system from https://pytorch.org/get-started/locally/.
Then, run
```
pip install requirements.txt
```
We provide code for the three experiments used in the paper:
1. **Multi-draft speculative decoding.** 
  Executing `run_all_eval.sh` in the `SpeculativeDecoding` directory will run the speculative decoding benchmarks.
  `run_all_divergence.sh` will run the ROUGE score tests on decoding consistency.
  The models used will download automatically from Huggingface to your `HF_HOME` directory.
2. **Compression experiments on a synthetic Gaussian source.** 
  Run `test_gaussian.py` in the `code/GaussianSource` directory.
  We run this script 10 times to obtain our results.
  The results are not deterministic and may differ slightly from those shown in the paper.
3. **Distributed image compression on MNIST and CIFAR-10.** 
  To train the models, run `vae_training.py` in the `code/ImageCompression` directory, using the `--dataset {mnist,cifar}` flag to switch between datasets.
  This will populate the `model` folder with trained models.
  Then, run `vae_testing.py` to use the models to perform the compression experiments. 
  The `--dataset {mnist,cifar}` and `--scheme {baseline,gls}` flags allow you to test on MNIST or CIFAR-10 using the baseline or GLS schemes.
  We run this script 5 times to get our results.
  The results are not deterministic and may differ slightly from those shown in the paper.
