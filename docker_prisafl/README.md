# Docker environment

The image runs all code of this package (`baseline/`, `ablation/` and the encrypted pipeline in
`he/`). It contains one Python 3.11 environment with the pinned packages of `context/requirements.txt` and
`context/requirements-torch.txt`, and OpenFHE 1.3.0 with its Python binding, compiled from source.

## Build and verify

```bash
./build.sh        # about 30 min
./verify.sh       # imports, HE correctness, plaintext median, HE training run
GPU=1 ./verify.sh # the plaintext check on a GPU
```

`build.sh` and `run.sh` use the native Docker engine (`/var/run/docker.sock`) and fall back to
`sudo docker` if the user is not in the `docker` group. On macOS or Windows, or to use Docker Desktop
on Linux, set `DESKTOP=1` for both scripts. Docker Desktop runs the containers in a virtual machine,
so the HE commands run slower there.

## Running

`run.sh` without arguments opens a shell in the container. With an argument, it runs that command
in `/work`, which is the repository root on the host:

```bash
./run.sh "python -m he.main --n-samples 3 --epochs 10 --bootstrap --timing --dims 37 138 1 --seed 42 --ring-dim-exp 15"
./run.sh "python ablation/main.py --output cc2_k1"
./run.sh "python ablation/make_tables.py"
```

The main `README.md` lists all commands. Run the HE commands one at a time, because each one needs
up to 35 GB RAM. The GPU is used only by the plaintext models. The HE code runs on the CPU.

## Environment variables

`run.sh`:

| Variable | Default | Effect |
|---|---|---|
| `GPU` | `0` | `1` adds `--gpus all` (needs `nvidia-container-toolkit`, see `install-nvidia-toolkit.sh`) |
| `DESKTOP` | `0` | `1` uses Docker Desktop instead of the native engine |
| `CPUSET` | all cores | restricts the container to these cores, for example `0-15` |
| `IMAGE` | `prisafl` | image to run |

`build.sh`:

| Variable | Default | Effect |
|---|---|---|
| `GENERIC` | `0` | `1` builds OpenFHE for any x86-64 CPU (`WITH_NATIVEOPT=OFF`, `-march=x86-64`) instead of `-march=native` |
| `DESKTOP` | `0` | `1` uses Docker Desktop instead of the native engine |
| `IMAGE` | `prisafl` | name of the image |

The Dockerfile pins the Miniforge installer (`MINIFORGE_VERSION`) and the OpenFHE source tags
(`OPENFHE_DEV_TAG`, `OPENFHE_PY_TAG`).

## Troubleshooting

A build can stop with "THESE PACKAGES DO NOT MATCH THE HASHES" or with a `bad CRC` error from the
Miniforge installer when a download arrives damaged. The Dockerfile retries each download. If the
build still stops, run `./build.sh` again.
