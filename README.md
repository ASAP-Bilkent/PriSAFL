# Pri-SAFL: Reproduction Package

Code and processed data for "Pri-SAFL: Privacy-Preserving Survival Analysis via Federated Learning Under
Homomorphic Encryption".

All commands run in a Docker image. The image pins the Python packages and builds OpenFHE 1.3.0 with its
Python binding from source (see Software stack below).

## Contents

```
PriSAFL/
├── baseline/        # PiDeeL baseline (CoxPH 4-layer, ReLU, bias terms, Adam, early stopping)
├── ablation/        # HE-ready plaintext models (SGD, polynomial activation, no bias), federated simulation
│   ├── results/         # result CSVs of the manuscript (15 test runs each)
│   ├── make_tables.py   # prints Figure 2 and Supplementary Tables 1 to 6 from results/
│   └── fig_boxplots.py  # draws Figure 2 and Supplementary Figure 4 from results/
├── he/              # encrypted CKKS training pipeline
│   ├── tests/           # correctness tests, level accounting, communication measurement
│   └── e2e/             # encrypted K=10 training run (Supplementary Figure 5)
├── data/            # processed model inputs (see Data)
├── docker_prisafl/  # Dockerfile and build, run and verify scripts
└── README.md
```

## Requirements

- Docker (see `docker_prisafl/README.md`).
- About 30 min for the one-time image build (OpenFHE is compiled from source).
- Up to 35 GB RAM for the encrypted commands. The plaintext models need a few GB.
- Optional: a GPU for the plaintext models (the HE code runs on the CPU). Install
  `nvidia-container-toolkit` and prefix the commands with `GPU=1`.

## Quickstart

```bash
cd docker_prisafl
./build.sh        # build the `prisafl` image
./verify.sh       # 1. openfhe and torch imports
                  # 2. HE correctness: encrypted vs plaintext training
                  # 3. plaintext Pri-SAFL CoxCC 2L median, trained from scratch
                  # 4. HE training run (2 epochs, per-phase timing)
```

`build.sh` uses the native Docker engine. On macOS or Windows, or to use Docker Desktop on Linux,
run `DESKTOP=1 ./build.sh` and `DESKTOP=1 ./run.sh`. `build.sh` compiles OpenFHE with `-march=native`
for the build host. For an image that runs on other x86-64 CPUs, use `GENERIC=1 ./build.sh`.

## Running

`run.sh` runs a command in the container and mounts this folder at `/work`, so output files land here
on the host:

```bash
cd docker_prisafl

# encrypted training: 2-layer CoxCC, 3 samples, 10 epochs, per-phase timing
./run.sh "python -m he.main --n-samples 3 --epochs 10 --bootstrap --timing --dims 37 138 1 --seed 42 --ring-dim-exp 15"

# the same with K=2 parties (multiparty keys, interactive bootstrapping)
./run.sh "python -m he.main --n-samples 4 --epochs 2 --n-clients 2 --bootstrap --timing --dims 37 138 1 --seed 42"

# HE correctness test on random inputs (encrypted vs plaintext risk scores), K=1 and K=2
./run.sh "python -m he.tests.test_pipeline --stage multi_iter --n-samples 3 --n-iters 1 --bootstrap --dims 37 138 1 --seed 42 --ring-dim-exp 15"
./run.sh "python -m he.tests.test_pipeline --stage multi_iter --n-samples 4 --n-iters 1 --bootstrap --n-clients 2 --dims 37 138 1 --seed 42"

# levels consumed per training iteration (Table 1), K=2, about 35 GB RAM
./run.sh "python -m he.tests.test_levels --n-iters 4 --n-clients 2"

# serialized message sizes and interactive bootstrapping times per party, K=2
./run.sh "python -m he.tests.measure_comm --stage multi_iter --bootstrap --n-clients 2 --n-samples 4 --n-iters 2"

# plaintext baseline and Pri-SAFL model
./run.sh "python baseline/main.py --output baseline"
./run.sh "python ablation/main.py --output cc2_k1"

# tables and figures from ablation/results/
./run.sh "python ablation/make_tables.py"
./run.sh "python ablation/fig_boxplots.py"
```

`GPU=1` attaches a GPU to the plaintext commands. Run the HE commands one at a time, because each
one needs a large amount of RAM.

**Ring dimension.** The HE code uses 128-bit security (HEStd_128_classic) by default: ring 2^17 for
K=1 (single-party bootstrapping, depth 34) and ring 2^16 for K>1 (interactive multiparty
bootstrapping, depth 17). The K=1 commands above pass `--ring-dim-exp 15` to reduce memory use and
run time. Remove the flag to run at 2^17. An explicit `--ring-dim-exp` turns off the security
standard (HEStd_NotSet).

## Reproducing the manuscript results

`ablation/results/` holds one CSV per configuration with the test c-index of the 15 runs (5 folds x
3 seeds). `make_tables.py` prints Figure 2 and Supplementary Tables 1 to 6 from them, and
`fig_boxplots.py` draws Figure 2 and Supplementary Figure 4. The commands below regenerate the CSVs.
`--output NAME` writes `ablation/logs/NAME.csv`. Copy the new CSVs into `ablation/results/` to build
the tables from them.

All HE-ready runs use SGD with Nesterov momentum 0.9, no weight decay, 100 epochs, full batch, a
degree-3 polynomial activation fitted on [-15, 15] and seeded initialization. The server scales the
aggregated gradient by 1/N (CoxCC) or 1/E (CoxPH). The `ablation/main.py` defaults are the
two-layer CoxCC model of the manuscript. The commands below give all settings explicitly:

- CoxCC 2-layer: `--loss cox-cc --n-layers 2 --approx-cox-cc 3-15cT4 --lr 0.045` (constrained
  degree-3 fit of the scaled sigmoid on [-15, 15])
- CoxPH 4-layer: `--loss coxph --n-layers 4 --approx-coxph 7-2-m-l8-u8-b16-r2.5-n4-s7 --lr 0.01`
  (the exponential and inverse approximations of the encrypted pipeline)
- Plaintext exact variants: the same command with `--approx-cox-cc exact` or `--approx-coxph exact`

The learning rates were selected on an inner validation split (Supplementary Note 1.4).
Supplementary Table 7 (public datasets) and the validation sweeps (Supplementary Figures 2 and 3)
are not part of this package.

```bash
cd docker_prisafl
CC="--loss cox-cc --n-layers 2 --approx-cox-cc 3-15cT4 --lr 0.045"
PH="--loss coxph --n-layers 4 --approx-coxph 7-2-m-l8-u8-b16-r2.5-n4-s7 --lr 0.01"

# Figure 2 and Supplementary Table 1: baseline, HE-ready and exact models at K = 1, 10, 50
./run.sh "python baseline/main.py --output baseline"
./run.sh "for k in 1 10 50; do
  python ablation/main.py $CC --n-clients \$k --output cc2_k\$k
  python ablation/main.py $PH --n-clients \$k --output ph4_k\$k
  python ablation/main.py ${CC/3-15cT4/exact} --n-clients \$k --output cc2_exact_k\$k
  python ablation/main.py ${PH/7-2-m-l8-u8-b16-r2.5-n4-s7/exact} --n-clients \$k --output ph4_exact_k\$k
done"

# Supplementary Tables 1 and 3 and Supplementary Note 1.4: network depth
# (the 4-layer CoxCC model uses lr 0.025 at K=1 and 0.01 at K=50)
./run.sh "python ablation/main.py --loss cox-cc --n-layers 3 --approx-cox-cc 3-15cT4 --lr 0.035 --output cc3_k1"
./run.sh "python ablation/main.py --loss cox-cc --n-layers 4 --approx-cox-cc 3-15cT4 --lr 0.025 --output cc4_k1"
./run.sh "python ablation/main.py --loss cox-cc --n-layers 4 --approx-cox-cc 3-15cT4 --lr 0.01 --n-clients 50 --output cc4_k50"
./run.sh "python ablation/main.py --loss cox-cc --n-layers 4 --approx-cox-cc exact --lr 0.025 --n-clients 50 --output cc4_exact_k50"
./run.sh "python ablation/main.py --loss coxph --n-layers 2 --approx-coxph 7-2-m-l8-u8-b16-r2.5-n4-s7 --lr 0.0075 --output ph2_k1"
./run.sh "python ablation/main.py --loss coxph --n-layers 3 --approx-coxph 7-2-m-l8-u8-b16-r2.5-n4-s7 --lr 0.0075 --output ph3_k1"

# Supplementary Table 2: polynomial activation sweep (CoxPH 4-layer, K=1, degree d on [-I, I])
./run.sh "for d in 3 5 7 9; do for i in 3 5 10 15; do
  python ablation/main.py $PH --activation \$d-\$i --output act_\${d}_\$i
done; done"

# Supplementary Table 4: patient-level splits (339 spectra with a verified patient ID)
P="--patient-grouped --verified-only"
./run.sh "python baseline/main.py $P --output patient_baseline"
./run.sh "for k in 1 10 50; do
  python ablation/main.py --loss cox-cc --n-layers 2 --approx-cox-cc 3-15cT4 --lr 0.02 $P --n-clients \$k --output patient_cc2_k\$k
  python ablation/main.py --loss coxph --n-layers 4 --approx-coxph 7-2-m-l8-u8-b16-r2.5-n4-s7 --lr 0.0035 $P --n-clients \$k --output patient_ph4_k\$k
  python ablation/main.py --loss cox-cc --n-layers 2 --approx-cox-cc exact --lr 0.02 $P --n-clients \$k --output patient_cc2_exact_k\$k
  python ablation/main.py --loss coxph --n-layers 4 --approx-coxph exact --lr 0.0035 $P --n-clients \$k --output patient_ph4_exact_k\$k
done"

# Supplementary Table 5: one-factor ablation of the plaintext exact models (patient-level splits, K=1)
CCX="--loss cox-cc --n-layers 2 --approx-cox-cc exact $P"
PHX="--loss coxph --n-layers 4 --approx-coxph exact $P"
./run.sh "python ablation/main.py $CCX --optimizer adam --lr 0.001 --output patient_cc2_adam_k1"
./run.sh "python ablation/main.py $PHX --optimizer adam --lr 0.0003 --output patient_ph4_adam_k1"
./run.sh "python ablation/main.py $CCX --lr 0.02 --epochs 2000 --early-stop 150 --output patient_cc2_earlystop_k1"
./run.sh "python ablation/main.py $PHX --lr 0.0035 --epochs 2000 --early-stop 150 --output patient_ph4_earlystop_k1"
./run.sh "python ablation/main.py $CCX --activation relu --lr 0.065 --output patient_cc2_relu_k1"
./run.sh "python ablation/main.py $PHX --activation relu --lr 0.01 --output patient_ph4_relu_k1"

# Supplementary Table 6: label-skewed clients (Dirichlet beta over event x survival-median strata)
./run.sh "for k in 10 50; do for b in 5.0 1.0 0.5; do
  python ablation/main.py $CC --n-clients \$k --dirichlet-beta \$b --output noniid_cc2_b\${b}_k\$k
  python ablation/main.py $PH --n-clients \$k --dirichlet-beta \$b --output noniid_ph4_b\${b}_k\$k
done; done"
```

**Encrypted training.** `he/e2e/` trains the 2-layer CoxCC model under multiparty CKKS at K=10 for
100 epochs, next to the plaintext model on the same fold (Supplementary Figure 5). See
`he/e2e/README.md`. `he.main --timing` prints the time of each training phase.

**Software stack.** The result CSVs were produced with PyTorch 2.7.1 (CUDA 12.8). The image pins
PyTorch 2.0.1 (CUDA 11.7), the version of the original PiDeeL code. With `GPU=1`, the image
reproduces `cc2_k1.csv` run for run. The seeded baseline gives a median of 67.35% with PyTorch 2.0.1
(`ablation/results/baseline_pytorch201.csv`) and 67.61% with PyTorch 2.7.1, with per-run
differences of at most 0.29 percentage points (Supplementary Note 1.5). CPU runs differ from GPU runs
in the last digits (verify.sh step 3: 0.6648 on the CPU, 0.6685 on the GPU).

## Data

`data/` holds the processed model inputs:

- `predicted_quant.pickle`: metabolite quantifications (model input)
- `survival.pickle`, `censorship.pickle`: survival times and event indicators
- `result.csv`: pathway mask (37 metabolites x 138 pathways)
- `patient_group.csv`: patient group of each spectrum, and whether its raw file matches an earlier
  Zenodo release (`verified`), for `--patient-grouped` and `--verified-only`

These derive from the HRMAS NMR brain-tumor dataset of the original
[PiDeeL study](https://doi.org/10.1093/bioinformatics/btad684). See the manuscript for the source of
the raw data.
