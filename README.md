# TSAC-Solver

Research code for *Residual-Guided Neural Correction for AC Power Flow under N-1 Contingencies*. TSAC uses a five-layer neural gate to control voltage corrections and checks each trial step against the AC power-balance equations. The same gate is reused after a connected single-branch outage.

The repository includes the IEEE 14-, 118-, and 300-bus systems and the PEGASE 1354-bus system. The input folder for the latter is named `IEEE_1354`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `DataGen/cases/` | Original bus, branch, and generator inputs for the four systems |
| `DataGen/` | C++ reference and undamped N–R solvers, dataset generation, and independent PYPOWER checks |
| `run.py`, `campaign_queue.py` | Train and evaluate one system or run all four |
| `enhance_data.py`, `enhance_physics.py` | Dataset reader and AC power-balance equations |
| `topology_model.py`, `topology_full.py`, `topology_batch.py` | Neural gate, training loss, sparse corrections, and batched inference |
| `comparison/`, `Ablation/` | Matched N–R/TSAC comparison and gate/memory ablations |

## Installation

Run the commands from the repository root on Linux. Training and TSAC evaluation use a CUDA-enabled GPU. The dataset generator and conventional N–R solver run on the CPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Build the two C++ programs with GCC, Make, and the Linux x86-64 NICSLU SDK. Keep `NICSLU_ROOT` set when generating data or running the N–R comparison so the programs can locate the SDK license. [NICSLU upstream](https://github.com/chenxm1986/nicslu)

```bash
git clone --depth 1 https://github.com/chenxm1986/nicslu.git ../nicslu
export NICSLU_ROOT="$(cd ../nicslu/nicslu202110 && pwd)"
make -C DataGen -j2
```

## Generate the data

```bash
python DataGen/generate.py --systems 14
```

This creates `Data/IEEE_14/`. Training and validation use the intact network. Each system has three held-out test sets.

| Test set | Cases per system | Construction |
| --- | ---: | --- |
| Base grid | 4,000 | Vary the injections and starting voltages on the intact network |
| N−1 outages | 200 | Each case pairs a connected single-branch outage with an operating point. Exactly 100 cases have injections within the training range and 100 have injections outside it |
| N–R divergence | 100 | Perturb the starting voltages at solvable base-network operating points. Keep cases where undamped Newton iteration produces a nonfinite or sharply increasing mismatch within 50 steps |

The first two sets use `meta.csv` and `state.csv`. The divergence cases are stored separately in `nr_divergence.csv`, with one row per bus and both the initial and reference voltages. To generate only these 100 cases, run `python DataGen/generate.py --systems 14 --divergence-only`. To build all four complete datasets, run `python DataGen/generate.py`.

## Train and evaluate

```bash
python run.py --system 14 --phase probe
python run.py --system 14 --phase train
python run.py --system 14 --phase test
python comparison/paired_mlp5.py --system 14
```

The probe chooses a training batch size for the available GPU. Training saves the validation-selected checkpoint to `Results/RJMNC/IEEE_14/model_best.pt`. The test phase evaluates the 4,000 base cases and 200 outage cases. The default correction budget is 400 steps for the three IEEE systems and 800 for PEGASE 1354.

The comparison reuses the TSAC test measurements, evaluates the 100 divergence cases, and runs undamped N–R from the same starting voltages. Both solvers use a maximum power-mismatch tolerance of `1e-4` p.u. Per-case results and `summary.csv` are written to `Results/comparison/IEEE_14/all/`. The summary includes success rates, residuals, solve times, sample standard deviations, and sample variances. N–R times are measured per CPU solve. TSAC times are synchronized GPU batch times divided by batch size.

For all four systems, generate their datasets and run `python campaign_queue.py` to train and test each gate. The ablation compares the gate and secant memory using one trained checkpoint per system. The fixed-gate variants share a coefficient pair selected on the validation set.

```bash
python Ablation/run_ablation.py --system 14 --phase select
python Ablation/run_ablation.py --system 14 --phase test
```

## Experimental environment

| Component | Configuration |
| --- | --- |
| CPU and memory | 2 × Intel Xeon Gold 6526Y, 16 physical cores per CPU, 247 GiB system RAM |
| GPU | NVIDIA GeForce RTX 5090, 32 GB |
| Operating system and compiler | Ubuntu 26.04 LTS, GCC 15.2.0 |
| Python and GPU software | Python 3.10.20, PyTorch 2.11.0 with CUDA 12.8, NVIDIA driver 595.84 |
