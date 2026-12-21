# Domain Generalization in Computational Pathology: MoA

> Modified version of MoA (Mixture-of-Adapters) used to evaluate domain generalization methods in histopathology.
> Built on the [original MoA repository](https://github.com/KU-CVLAB/MoA) and part of the [DomainBed](https://github.com/BIGS-Investigacion/DomainBed) pathology benchmark.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19471815.svg)](https://doi.org/10.5281/zenodo.19471815)

## Overview

This repository provides:

- **MoA (Mixture-of-Adapters)**, modified for our experiments on histopathology.
- Support for the **unified multi-domain histopathology benchmark**: 16 organ-specific domains from 15 public datasets ([Histo-DG-Benchmark](https://doi.org/10.5281/zenodo.19471815)).
- An **efficient LODO validation protocol** adapted to MoA: [`domainbed/scripts/lodoval`](domainbed/scripts/lodoval/readme.md).

## Methods compared

| Method | Where to find it |
|--------|------------------|
| ERM (full fine-tuning) | [BIGS-Investigacion/DomainBed](https://github.com/BIGS-Investigacion/DomainBed) (`ERM`) |
| ERM<sub>LP</sub> (linear probing) | [BIGS-Investigacion/DomainBed](https://github.com/BIGS-Investigacion/DomainBed) (`ERM` with `"linear_probe": true`) |
| ERM<sub>LoRA</sub> | [BIGS-Investigacion/DomainBed](https://github.com/BIGS-Investigacion/DomainBed) (`ERM_LoRA`) |
| MoA (Mixture-of-Adapters) | This repository |
| SIMPLE | [BIGS-Investigacion/SIMPLE](https://github.com/BIGS-Investigacion/SIMPLE), modified version with a reduced model pool |

The domain-shift analyses ([`dshift_analysis`](https://github.com/BIGS-Investigacion/DomainBed)) are in the DomainBed repository.

## Installation

```bash
git clone https://github.com/BIGS-Investigacion/MoA.git
cd MoA

conda create -n MoA python=3.11.11
conda activate MoA

pip install torch==2.7.0 torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu126

pip install git+https://github.com/mahmoodlab/CONCH.git@141cc09c7d4ff33d8eda562bd75169b457f71a62

pip install -r requirements.txt
```

**Tested with:** Python 3.11.11, PyTorch 2.7.0, CUDA 12.6, NVIDIA A40 GPU, Rocky Linux 8.8 (x86_64).

### CONCH weights

All experiments use the [CONCH](https://github.com/mahmoodlab/CONCH) backbone. **We do not provide the CONCH weights.** Request and download them from the official repository, and follow their license terms. Then specify the path to the weights using the --checkpoint_path parameter in the relevant scripts.

## Data

The benchmark has **4 organs** (breast, colon, lung, prostate) with **4 domains each**. Each domain comes from a different public dataset. LC25000 is used for both colon and lung, which gives 16 domains from 15 datasets.

| Organ | Domains (original datasets) | Classes |
|-------|-----------------------------|---------|
| Breast | BACH, BRACS, BreakHis, Burnasyan | Normal/Benign, Malignant |
| Colon | Chaoyang, EBHI-Seg, Kather2016, LC25000 | Normal/Benign, Malignant |
| Lung | LC25000, LubLung, LungHist700, UNN-LC | Normal/Benign, Malignant |
| Prostate | Gleason2019, GleasonCNN, CrowdGleason, SICAPv2 | Normal, Gleason 3, Gleason 4, Gleason 5 |

**We do not redistribute the original data.** The [Zenodo record](https://doi.org/10.5281/zenodo.19471815) (CC BY 4.0) contains the code and instructions to rebuild the processed benchmarks from the original sources. Please cite the original dataset papers (their DOIs are listed in the Zenodo record).

1. Download `Histo-DG-Benchmark.rar` from Zenodo.
2. Follow the instructions in each organ folder to download and process the original datasets.
3. Place the result in your data directory, following the DomainBed structure `dataset/domain/class/image.xyz`.

For example, with the data stored in `/home/datasets/BreastHist/BACH/...`, use `--data_dir "/home/datasets/" --dataset "BreastHist"`.

## Quick start

A quick test to check the installation:

```bash
python train_all.py "$Name" --data_dir /home/datasets/ --algorithm ERM --dataset BreastHist --model conch_moek_every_qkv --l_aux --seed 1 --es_val=-1 --lodoval --holdout_fraction 0.0
```

## Reproducing the experiments

The full pipeline has five steps. Details and all options are in [`domainbed/scripts/lodoval/readme.md`](domainbed/scripts/lodoval/readme.md).

| Step | Script | Result |
|------|--------|--------|
| 0 | `scripts/sweep.sh` | Sweep logs (`results.jsonl`) |
| 1 | `domainbed.scripts.lodoval.1-get_best_lodoval` | `best.csv` with the best `hparams_seed` per (dataset, algorithm, model, trial_seed, test_env) |
| 2 | `domainbed.scripts.lodoval.2-run_best_hparams` | Final runs with the best hparams (local or Slurm) |
| 3 | `domainbed.scripts.lodoval.3-get_final_results.py` | One row per run, at a fixed step |
| 4 | `domainbed.scripts.lodoval.4-get_table.py` | LaTeX table |

Instead of training every combination of 1 and 2 held-out domains, the sweep only trains the combinations of **2** held-out domains (`--lodoval`). Each run provides validation and test results for both choices of test domain. Every `trial_seed` is treated as an independent experiment.

Example of launching a sweep:

```bash
bash scripts/sweep.sh "$Name" "$DATA_DIR" "$Dataset" "$Model" \
    "$N_hparams_from" "$N_hparams" "$Seed" "$N_Trials" 0 "$Checkpoint_path"
```

## Citation

If you use this code, please cite our paper:

```bibtex
@article{fernandez2026domainshift,
  author    = {Fern{\'a}ndez-Romero, Jes{\'u}s and
               Pach{\'o}n-Alvarez, Rafael and
               Bhushan, Megha and
               Dom{\'\i}nguez-Mayo, Francisco J. and
               Garc{\'\i}a-Guti{\'e}rrez, Jorge and
               Mac{\'\i}as-Garc{\'\i}a, Laura},
  title     = {Domain Generalization in Computational Pathology: Analyzing Shifts and Benchmarking Methods},
  journal   = {Journal of Imaging Informatics in Medicine},
  year      = {2026},
  month     = dec,
  issn      = {2948-2933},
  doi       = {10.1007/s10278-026-02583-x}
}
```

To cite the benchmark data: Histo-DG-Benchmark, [10.5281/zenodo.19471815](https://doi.org/10.5281/zenodo.19471815).

---