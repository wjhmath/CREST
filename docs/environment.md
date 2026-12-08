# Running environment

CREST's method, Figure 7 tutorial, and paper replay have separate entry points. Use a Python 3.9 environment and select the dependencies for the task you are running. Set `checkout` to the root of the CREST checkout.

```bash
checkout="/path/to/CREST"
```

## Figure 7 tutorial and paper replay

Create the recorded Linux environment with the
[Conda package lock](../environment/replay-linux-64.lock) and install the
[Python packages layered on it](../environment/replay-extra.txt). This recipe
pairs the Conda Matplotlib build with FreeType 2.14.1.

```bash
export CREST_ENV_PREFIX="/path/to/crest-replay-env"
conda create --yes --prefix "$CREST_ENV_PREFIX" --file "$checkout/environment/replay-linux-64.lock"
python_bin="$CREST_ENV_PREFIX/bin/python"
"$python_bin" -m pip install -r "$checkout/environment/replay-extra.txt"
```

[The tutorial](../tutorial/spatial.md) uses NumPy, pandas, Matplotlib and
Liberation Sans. Its notebook uses Jupyter Client and IPython Kernel.
[Paper replay](../paper/README.md) uses Git, Bash, GNU `sha256sum` and `strace` on the command path. Install Poppler for `pdftoppm`. A C compiler builds the relocation adapter when replaying from an extracted archive.

Confirm the paper environment at any working directory:

```bash
"$checkout/crest" env
```

The [replay environment manifest](../paper/manifests/environment.json) records the Python version, numerical libraries, Poppler and strace versions, FreeType and font checksums used in the accepted replay. The validation host supplies Liberation Sans through `liberation-sans-fonts-1.07.2-16.el7` and DejaVu Sans through the locked Matplotlib build. The font names and SHA-256 values in the manifest identify the exact files for the PDF comparison. The exact comparison runs in Agg mode and sets the numerical libraries to one thread. The tutorial likewise provides a one-thread command for matching its saved plots.

## CREST method

The [method guide](method.md) describes the AnnData input and output tables. For an existing environment with the method dependencies, run this command to see the method options:

```bash
method_python="/path/to/method-env/bin/python"
PYTHONPATH="$checkout/src" "$method_python" -m crest --help
```

To prepare a Python 3.9 method environment, use the [PyTorch version instructions](https://pytorch.org/get-started/previous-versions/) for the CUDA build and install the [recorded method dependencies](../environment/method.txt).

```bash
"$method_python" -m pip install 'torch==1.13.1+cu117' \
  --extra-index-url https://download.pytorch.org/whl/cu117
"$method_python" -m pip install -r "$checkout/environment/method.txt"
"$method_python" -m pip install "$checkout"
"$method_python" -m crest --help
```

A configured environment can also install the checkout with `pip install --no-deps --no-build-isolation` using its installed Setuptools and wheel. The source launch and the installed launch use the same CLI. The `--check-input` command is CPU-only. A full method run uses a CUDA-capable NVIDIA GPU with a driver compatible with the selected PyTorch build.

## Validation platform

| Item | Observed environment |
| --- | --- |
| Operating system | CentOS Linux 7, x86_64, glibc 2.17 |
| CPU | Intel Xeon Gold 5320 |
| Python | 3.9.23 |
| Paper toolchain | Git 2.45.2, GCC 4.8.5, Poppler 0.26.5, strace 4.24 |
| Method imports | PyTorch 1.13.1+cu117, Scanpy 1.10.3, AnnData 0.10.9; full direct dependency versions are in the method list |
| Hardware observed for method setup | NVIDIA RTX A6000, 49,140 MiB of reported memory, driver 535.146.02 |
| Validation scope | Method installation, imports, help and input preflight; tutorial execution; frozen figure replay |

The recorded hardware describes the acceptance machine. See the tutorial's measured resource table for its CPU run. The acceptance timing records cover the CPU tutorial and frozen figure replay.

## Observed resource use

| Workflow | Elapsed time | Peak RSS |
| --- | --- | --- |
| Install the CREST source package into a prepared method environment | 5.03 s | 39.9 MiB |
| Run the Figure 7 tutorial from its three frozen inputs | 2.29–4.04 s | About 117.4 MiB |
| Verify the 11 paper figures from restored inputs | 125.85 s | 1.34 GiB |

These are supercomputer measurements for the organized delivery candidate
`ec0684a`. Peak RSS is as reported by GNU time for each command. The full
replay timing covers rendering, hash checks and PDF comparison. The package
installation timing covers building and installing CREST into an environment
with its dependencies already installed. The acceptance receipt records the
measurements for the exact delivered checkout.
