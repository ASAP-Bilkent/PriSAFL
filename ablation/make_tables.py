"""Prints the Figure 2 medians and Supplementary Tables 1 to 6 from ablation/results/*.csv.

Median and mean (%) over the 15 test runs (5 folds x 3 seeds). Run inside the container:

    ./run.sh "python ablation/make_tables.py"
"""
import csv
import statistics
from pathlib import Path

LOGS = Path(__file__).parent / "results"
K_VALUES = (1, 10, 50)


def cell(name, dash=False):
    path = LOGS / f"{name}.csv"
    if not path.exists():
        return "missing"
    with open(path) as f:
        v = [100 * float(r["c_index"]) for r in csv.DictReader(f)]
    diverged = sum(x < 30 for x in v)
    if diverged and dash:
        return "-- (diverged)"
    note = f" ({diverged} run diverged)" if diverged else ""
    return f"{statistics.median(v):.2f} / {statistics.mean(v):.2f}{note}"


def table(title, header, rows, dash=False):
    print(f"\n{title} (median / mean, %)\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for label, names in rows:
        print(f"| {label} | " + " | ".join(cell(n, dash) if n else "-" for n in names) + " |")


def k_rows(rows):
    return [(label, [prefix.format(k) for k in K_VALUES]) for label, prefix in rows]


if __name__ == "__main__":
    ks = [f"K={k}" for k in K_VALUES]
    table("Figure 2: baseline and HE-ready models", ["Config"] + ks,
          [("PiDeeL baseline", ["baseline", None, None])]
          + k_rows([("CoxPH 4L polynomial", "ph4_k{}"), ("CoxPH 4L exact", "ph4_exact_k{}"),
                    ("CoxCC 2L polynomial", "cc2_k{}"), ("CoxCC 2L exact", "cc2_exact_k{}")]))
    table("Supplementary Table 1: HE-ready configurations", ["Config", "K=1", "K=50"],
          [("Baseline CoxPH 4L", ["baseline", None]),
           ("HE-ready CoxPH 4L", ["ph4_k1", "ph4_k50"]),
           ("HE-ready CoxPH 2L", ["ph2_k1", None]),
           ("HE-ready CoxCC 4L (lr 0.025 / 0.01)", ["cc4_k1", "cc4_k50"]),
           ("HE-ready CoxCC 2L (Pri-SAFL)", ["cc2_k1", "cc2_k50"]),
           ("Plaintext exact CoxPH 4L", ["ph4_exact_k1", "ph4_exact_k50"]),
           ("Plaintext exact CoxCC 2L", ["cc2_exact_k1", "cc2_exact_k50"])])
    table("Supplementary Note 1.4: plaintext exact CoxCC 4L, lr 0.025", ["Config", "K=50"],
          [("Plaintext exact CoxCC 4L", ["cc4_exact_k50"])])
    table("Supplementary Table 2: polynomial activation sweep, CoxPH 4L, K=1", ["Degree", "I=3", "I=5", "I=10", "I=15"],
          [(str(d), [f"act_{d}_{i}" for i in (3, 5, 10, 15)]) for d in (3, 5, 7, 9)], dash=True)
    table("Supplementary Table 3: network depth, K=1", ["Layers", "CoxCC", "CoxPH"],
          [("2", ["cc2_k1", "ph2_k1"]), ("3", ["cc3_k1", "ph3_k1"]), ("4", ["cc4_k1", "ph4_k1"])])
    table("Supplementary Table 4: patient-level splits", ["Config"] + ks,
          [("PiDeeL baseline", ["patient_baseline", None, None])]
          + k_rows([("HE-ready CoxCC 2L", "patient_cc2_k{}"), ("HE-ready CoxPH 4L", "patient_ph4_k{}"),
                    ("Plaintext exact CoxCC 2L", "patient_cc2_exact_k{}"),
                    ("Plaintext exact CoxPH 4L", "patient_ph4_exact_k{}")]))
    table("Supplementary Table 5: one-factor ablation, patient-level splits, K=1", ["Change", "CoxCC 2L", "CoxPH 4L"],
          [("None (exact loss, SGD, polynomial)", ["patient_cc2_exact_k1", "patient_ph4_exact_k1"]),
           ("Adam", ["patient_cc2_adam_k1", "patient_ph4_adam_k1"]),
           ("Checkpoint selection (early stopping)", ["patient_cc2_earlystop_k1", "patient_ph4_earlystop_k1"]),
           ("ReLU", ["patient_cc2_relu_k1", "patient_ph4_relu_k1"])])
    table("Supplementary Table 6: label-skewed partitions", ["Config", "K=10", "K=50"],
          [(f"{label}, {part}", [f"{pre}_k{k}" for k in (10, 50)])
           for label, loss in (("CoxCC 2L", "cc2"), ("CoxPH 4L", "ph4"))
           for part, pre in (("stratified", f"{loss}"), ("beta = 5", f"noniid_{loss}_b5.0"),
                             ("beta = 1", f"noniid_{loss}_b1.0"), ("beta = 0.5", f"noniid_{loss}_b0.5"))])
