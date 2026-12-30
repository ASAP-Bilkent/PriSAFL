# Encrypted K=10 training run (Supplementary Figure 5)

`e2e_fold.py` trains the 2-layer CoxCC model under multiparty CKKS (OpenFHE, K=10 parties, ring 2^16,
depth 17, HEStd_128_classic, interactive bootstrapping) for 100 epochs. The plaintext model of
`ablation/main.py` (`--loss cox-cc --n-layers 2 --approx-cox-cc 3-15cT4 --lr 0.045`) trains alongside
it on the same fold, with the same initial weights, client partition and sampled pairs. The K parties
run in one process. Decryption is used only to compare the encrypted run with the plaintext run and
is never fed back into training. The run uses seed 81, fold 2, the run with the median test c-index
among the 15 runs at K=10.

Rerun from the repository root, inside the Docker image (about 16 h, 16 GB RAM):

    python -u -m he.e2e.e2e_fold --epochs 100
    python he/e2e/plot_e2e.py he/e2e/e2e_rerun

The first command writes to `he/e2e/e2e_rerun/`. Without an argument, `plot_e2e.py` plots the
included run in `e2e_out/`. Start the container with `GPU=1` to reproduce the included run. On the
CPU, the seeded initial weights differ.

## Results

![weight difference and test c-index](e2e_out/e2e_gap.png)

- After training, the encrypted model computes the risk scores of all 245 training and 77 test
  spectra under encryption. After decryption, these scores differ from the plaintext scores by at
  most 3.1e-6, with scores up to 10.2 in magnitude. The encrypted and the plaintext scores order
  all spectra in the same way and give the same test c-index.
- The largest difference between the encrypted and the plaintext weights, relative to the largest
  plaintext weight, rises from 4e-8 after the first epoch to about 4e-7 and stays below 5.2e-7 over
  the 100 epochs.
- Encrypted training took 553 s per epoch on average, with the ten clients and the server computed
  one after the other (15.4 h for 100 epochs, 15.7 GB peak memory).

## Files

- `e2e_out/eval.jsonl`: per-epoch weight difference and test c-index, with the encrypted-inference
  c-index every 25 epochs
- `e2e_out/epoch_times.csv`: per-epoch encrypted training time and peak memory
- `e2e_out/scores_e{25,50,75,100}.npz`: encrypted (`he_tr`, `he_te`) and plaintext (`pt_tr`,
  `pt_te`) risk scores of the training and test spectra
- `e2e_out/e2e_gap.{pdf,png}`: Supplementary Figure 5
