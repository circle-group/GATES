# GATES

Official implementation of *Generalization at the Edge of Stability* (NeurIPS 2026).

[Paper](https://openreview.net/forum?id=9UYTAT1rtr) · [arXiv](https://arxiv.org/abs/2604.19740) · [Project page](https://circle-group.github.io/research/GATES/)

## Repository structure

- [`src/gates/`](src/gates/) contains training and analysis modules for MNIST, modular-addition grokking, and GPT-2 on WikiText-2.
- [`src/ifs_svd/`](src/ifs_svd/) contains the matrix-free spectral methods used to estimate sharpness dimension, including Hessian-vector products, Lanczos iteration, and stochastic Lanczos quadrature.
- [`src/gates/scripts/`](src/gates/scripts/) contains Slurm batch files and workers for the GPT-2 sweeps.

## Installation

Use Python 3.11 or newer. From the repository root, install the experiment dependencies in your Python environment using the following command.

```bash
python -m pip install -e '.[experiments]'
```

For the numerical library alone, use `python -m pip install .`. Existing imports such as `from ifs_svd import MVPOperator` still work. The original experiments used PyTorch 2.6.0 with CUDA 12.6 for the MLP and grokking runs, and PyTorch 2.11.0 with CUDA 12.8 for GPT-2.

## Running experiments

Each entry below runs as `python -m gates.<module>`. Use `--help` to inspect its arguments.

| Experiment | Training module | Analysis modules |
| --- | --- | --- |
| MNIST MLP | `mnist_train` | `mnist_analyze_phdim` for topology, `mnist_analyze_e_ln` for sharpness dimension, and the `mnist_analyze_e_ln_density` and `mnist_analyze_e_ln_density_2` variants |
| Grokking | `grokking_train`, `grokking_train_ph` | `grokking_analyze` |
| GPT-2 | `run_clm` | `analyze_clm` for sharpness dimension and RDS sharpness, `analyze_clm_topo` for topology, and `analyze_sigmoid01_clm` for sigmoid 0–1 loss |

### MNIST batch-size sweep

The following trains a three-layer model at learning rate 0.01 and saves a checkpoint every 25 epochs. The same sweep was used with learning rates 0.005, 0.025, 0.05, and 0.1. Use the same output folder template when analyzing the checkpoints.

```bash
python -u -m gates.mnist_train \
  --param_to_vary batch_size --param_values 25 50 100 250 500 \
  --learning_rate 0.01 --hidden_units 16 --depth 3 --data_proportion 1 \
  --save_folder 'results/mnist_3/lr0.01_b{batch_size}_h16_l5_d1' \
  --save_every_n 25 --epochs 250 --hess_batch_size 100

python -u -m gates.mnist_analyze_e_ln \
  --param_to_vary batch_size --param_values 25 50 100 250 500 \
  --learning_rate 0.01 --hidden_units 16 --depth 3 --data_proportion 1 \
  --save_folder 'results/mnist_3/lr0.01_b{batch_size}_h16_l5_d1' \
  --save_every_n 25 --epochs 250 --path_len_batch_size_mult 2
```

### GPT-2 on Slurm

The [batch and worker scripts](src/gates/scripts/) cover SGD, SGD with momentum, and AdamW. The batch files activate a Conda environment named `gates` and launch workers from the submission directory. Install the experiment dependencies in that environment, adapt the Conda path and GPU allocation to your cluster, and submit from the scripts directory. The current SGD training worker maps five learning rates and five gradient-accumulation settings to 25 tasks, one per GPU. You can adapt the worker’s parameter grid and task mapping for a different allocation.

```bash
cd src/gates/scripts
mkdir -p logs
sbatch --gpus=25 gpt2_lr_bs.batch
```

Training writes checkpoints under `runs/` in the submission directory. For analysis, pass the completed training job’s directory as `BASE_DIR`. For example, if training ran as job 12345, the current SGD sharpness analysis groups its work across 15 tasks:

```bash
BASE_DIR=./runs/gpt2small_lr_bs/job12345 sbatch --gpus=15 gpt2_analyze_lr_bs.batch
```

## Tests

Install the test dependencies with `python -m pip install -e '.[dev]'`. From the repository root, run `python -m pytest tests` on a CUDA machine or `python -m pytest tests -k cpu` for the CPU cases.

## Citing

If you use GATES in your research, please cite:

```bibtex
@inproceedings{tuci2026generalization,
  title     = {Generalization at the Edge of Stability},
  author    = {Tuci, Mario and Korkmaz, Caner and Şimşekli, Umut and Birdal, Tolga},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=9UYTAT1rtr}
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

The training and sharpness analysis modules (`run_clm.py` and `analyze_clm.py`) include code adapted from Hugging Face Transformers under the [Apache License 2.0](LICENSE-Apache-2.0).
