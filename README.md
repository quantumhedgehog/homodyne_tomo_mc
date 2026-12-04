# Fast quantum homodyne tomography with histogram-bootstrap uncertainties

A phase-stratified histogram bootstrap for estimating statistical uncertainties in optical quantum-state tomography from homodyne tomography data. The example uses homodyne measurements of a single-photon-added coherent state (SPACS) originally published in Fadrný et al., Experimental preparation of multiphoton-added coherent states of light, npj Quantum Information 10, 89 (2024). The method reconstructs the state by maximum likelihood with a known detection efficiency and evaluates cubic nonlinear squeezing as in Kala et al., Genuine continuous quantumness, npj Quantum Information (2026) and other state characteristics from the experimental and Monte Carlo (MC) density matrices.

## Example dataset

`23_10_19_run17_SPACS_quadratures` (3500 measured phase–quadrature pairs).
The following values are taken from the archived cluster log. The notebook independently recomputes them from the included matrices.

| Characteristic | Experimental | MC mean | MC SD | Q15 | MC median | Q85 |
|---|---:|---:|---:|---:|---:|---:|
| Mean photon number | 3.398127 | 3.373734 | 0.062236 | 3.311343 | 3.373634 | 3.441917 |
| Purity | 0.999999 | 0.998264 | 0.005912 | 0.999998 | 1.000000 | 1.000000 |
| Wigner minimum | -0.071029 | -0.060320 | 0.009462 | -0.070062 | -0.060448 | -0.050333 |
| Negative volume | 0.049947 | 0.038939 | 0.006705 | 0.032196 | 0.038400 | 0.045631 |
| Cubic nonlinear squeezing | 0.732359 | 0.767044 | 0.034659 | 0.733120 | 0.762415 | 0.796994 |

For cubic nonlinear squeezing, values below one indicate variance below the optimized Gaussian benchmark. The MC ensemble is conditional on the chosen histogram model, Fock-space cutoff, and fixed detection efficiency.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── homodyne_tomo_mc.py
├── results_reporting.ipynb
├── documentation/
│   ├── homodyne_tomo_mc.tex
│   └── homodyne_tomo_mc.pdf
├── data/
│   ├── README.md
│   └── 23_10_19_run17_SPACS_quadratures.npy
└── results/
    ├── 23_10_19_run17_SPACS_quadratures.log
    ├── 23_10_19_run17_SPACS_quadratures_exp.npy
    └── 23_10_19_run17_SPACS_quadratures_MC.npy
```

All experimental data, reconstructed density matrices, and the original cluster log for the selected example are included. `homodyne_tomo_mc.py` generates the reconstructions, `results_reporting.ipynb` analyzes the saved matrices, and `documentation/` contains the derivations in LaTeX and PDF.

## Installation

Use Python 3.14.7 to match the testing environment. The requirements file pins only the direct numerical and plotting dependencies. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the notebook, install JupyterLab separately in the same environment and launch it:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Select the Python kernel from this environment. On Windows, activate the environment using `.venv\Scripts\activate` (Command Prompt) or `.venv\Scripts\Activate.ps1` (PowerShell). The Jupyter frontend is not needed to run the reconstruction script. Other compatible library versions may work, but exact bootstrap samples and the last digits of the results can depend on the versions used.

## Analyze the saved reconstructions

Open `results_reporting.ipynb` from the repository root and run all cells. The notebook imports `homodyne_tomo_mc.py` as a module, loads the saved density matrices, checks physicality, plots the experimental Wigner function, and evaluates all five characteristics for the experimental matrix and each MC matrix. It uses the original `metrics()` and `report()` functions, so the numerical definitions and the reporting conventions are shared with the reconstruction script. It also compares all 40 summary numbers with the archived log, displays the cubic-squeezing distribution and reports the measured phase-bin occupancy. The notebook does not modify any archived files. No new ML reconstruction is performed.

The archived log includes iteration counts, convergence distances, and likelihood diagnostics. These are displayed as recorded, not reconstructed from the saved density matrices. Trace, Hermiticity, and minimum eigenvalue are independently checked in the notebook for all 201 states. The experimental log-likelihood and its gap bound are also recomputed directly from the raw data. The individual MC samples and iteration histories were not saved, so MC likelihood and iteration diagnostics are only available from the archived log.

## Repeat the reconstruction (optional)

The original script processes every `.npy` file in `data/` by default. With only the example data present, run:

```bash
python -u homodyne_tomo_mc.py
```

The final settings match the archived log: `DIM=12`, `ETA=0.57`, `PHASE_BINS=160`, `QUADRATURE_BINS="auto"`, `N_MC=200`, `SEED=123`, `EPS=1e-16`, `MAX_ITER=int(1e8)`. By default 24 worker processes are used; reduce `N_WORKERS` on machines with fewer allocated cores. Each process uses a single numerical-library thread when configured before import.

**Important:** this command overwrites the corresponding log and NPY outputs in `results/`. Preserve the original archived results before rerunning, or set `RESULTS_DIR` to a separate directory in a local copy of the script. Reproduction of the exact archived MC ensemble additionally depends on the original library versions and RNG implementation.

## Method and references

See [the technical documentation](documentation/homodyne_tomo_mc.pdf) for the loss-corrected homodyne POVM, maximum-likelihood iteration, phase-stratified bootstrap, state characteristics, complete Gaussian-unitary optimization of cubic nonlinear squeezing, and implementation details. The methods are based on published results:

- M. Ježek, J. Fiurášek, and Z. Hradil, *Quantum inference of states and processes*, Phys. Rev. A 68, 012305 (2003), [DOI](https://doi.org/10.1103/PhysRevA.68.012305).
- A. I. Lvovsky, *Iterative maximum-likelihood reconstruction in quantum homodyne tomography*, J. Opt. B 6, S556 (2004), [DOI](https://doi.org/10.1088/1464-4266/6/6/014).
- V. Kala et al., *Genuine continuous quantumness*, npj Quantum Information (2026), [DOI](https://doi.org/10.1038/s41534-026-01389-7).

## Relevant GitHub repositories

- J. Fadrný, [PACs-preparation](https://github.com/FadrnyJ/PACs-preparation)
- J. Fadrný, [Genuine_quantumness](https://github.com/FadrnyJ/Genuine_quantumness)

## Tested computational environment

The archived reconstruction and MC results were generated and tested on a Linux x86-64 compute node with an AMD EPYC 7443P processor (24 physical cores, 48 logical CPUs, AVX2/FMA, 128 MiB L3 cache). The example run used 24 worker processes, each restricted to one numerical-library thread. The 200 MC samples were generated and reconstructed within approximately 10 seconds.

| Software | Version |
|---|---|
| Python | 3.14.7 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| QuTiP | 5.3.1 |
| Matplotlib | 3.11.2 |

NumPy and SciPy were built with GCC 14.2.1 and OpenBLAS for BLAS/LAPACK: NumPy uses OpenBLAS 0.3.34.237.2 (64-bit integer interface), and SciPy uses OpenBLAS 0.3.31.dev (32-bit integer interface). The code relies on vectorized operations and compiled numerical libraries, with process-level parallelism; it does not explicitly use Numba, llvmlite, or a custom Cython extension. The versions above describe the reported cluster environment for the archived computation, not a separately verified Jupyter frontend environment.

## License

The source code and Jupyter notebook are licensed under the GNU General Public License v2.0 (GPL-2.0). The experimental data, reconstruction results, and technical documentation are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0). See LICENSE and LICENSE-CC-BY-4.0 for details.
