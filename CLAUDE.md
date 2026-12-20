# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python 3.14 project managed with `uv` (README installs via `conda env create -f environment.yml`, then `uv sync`).

```bash
uv sync --group dev                                  # install (what CI runs)
uv run pytest tests/                                 # full suite (CI: -v --tb=short)
uv run pytest tests/test_qfi.py::TestName::test_x -v # single test
LMG_QFI_SLOW_TESTS=1 uv run pytest tests/test_fortran_solver.py  # adds N=60/80 reference cases

uv run python quantum_fisher_information_simulation_mpmath.py [--init-state GS_phys] [--system-size 20] [--x-coupling 0.4] [--plot]
uv run python quantum_fisher_information_simulation_quspin.py  # same CLI, double precision, ~1000x faster
uv run python compare_solvers.py                     # QuSpin vs mpmath agreement check
uv run python scripts/plot_sld_mismatch.py --steps 3200 --time-step 1   # SLD calibration study (~75 min)

make -C fortran            # build fortran/build/lmg_qfi (needs gfortran)
make -C fortran test       # Fortran unit tests
```

`tests/test_fortran_solver.py` builds the Fortran binary itself and skips if `gfortran`/`make` are missing.
There is no linter configured.

## Architecture

The library simulates QFI dynamics in the Lipkin-Meshkov-Glick (LMG) model driven by a Floquet kick and AC field:

```
H(t) = -(2J/N) Sz² - 2B Sx - π Σ δ(t - mT) Sx + V(t)
```

All matrix computations in `lmg_qfi/` (except `quspin_solver.py`) use **mpmath** (arbitrary precision) via `mp.matrix`. System size `N` spins → Hilbert space dimension `N+1` (Dicke basis).

### Algorithm (shared by all three solvers)

1. Build the one-period Floquet unitary `U_T(h)` by Trotterizing the AC field over `steps-floquet-unitary` sub-steps, then the kick (`evolution.calculate_unitary_T`).
2. Do this at `h`, `h+ε`, `h-ε`; eigendecompose each once into a `UF` (eigenvalues, U, U⁻¹).
3. For each integer time `t` (in periods), `U_T^t` is computed from eigenvalue powers, so large `t` (up to 10⁶) is cheap.
4. `∂_h|ψ⟩` is a central finite difference; QFI, SLD (`sld.py`) and method-of-moments sensitivities for `Sz`, parity `X`, `Y = i Sz X` (`mom.py`) are computed per time point in `qfi.process_time_point_mp`.

Time grids come from `simulation.generate_time_interval` (log-spaced integers). Trotter error is first order in `1/steps`, and it, not `dps`, usually limits accuracy (see README "SLD calibration mismatch").

### Three solver backends

| Backend | Location | Precision | Output |
|---|---|---|---|
| mpmath (reference) | `lmg_qfi/simulation.py` | `dps` digits | `results/InitialState.<STATE>_N=<N>_B=<B>.csv` |
| QuSpin/NumPy | `lmg_qfi/quspin_solver.py` | double | `results/quspin.<state>_N=…csv` |
| Fortran + OpenMP | `fortran/` | `real128` | `results/fortran.<STATE>_N=…csv` |

They read the same `parameters.ini` and write the same CSV columns. Changes to the physics must be mirrored across backends; `tests/test_quspin_solver.py` and `tests/test_fortran_solver.py` compare them against the mpmath results.

### Configuration

`parameters.ini` (next to the entry script) → `config.read_defaults_args_from_config` → `SimulationParams`. The CLI (`config.parse_arguments`) only overrides `N`, `B` and the initial state; everything else (`dps`, `num-points`, `steps-floquet-unitary`, AC-field parameters) is set in the ini file.

### Key operator conventions

- `create_spin_xyz_operators(n)` returns `(Sz, Sx, Sy)` — **note: Sz first**, not Sx
- `ac_time(S_x, S_y, S_z, ...)` takes `(Sx, Sy, Sz)` — **note: Sx first**
- `calculate_unitary_at_time_mp(...)` returns one Floquet period `U_T`, not `U(t)`.
- `sld_squared_expectation` equals the QFI only when `Re⟨ψ|∂ψ⟩ = 0`; MoM centres the observable for the same reason.

### Precision control

`mp.workdps(dps)` context wraps the entire simulation. `epsilon = 1e-(dps//2)` is the finite-difference step. Default `dps=15` (double); use 50+ for high precision. All `mp.mpf` values should be set inside the `workdps` context.

`lmg_qfi/__init__.py` sets `mp.dps = 100` on the mpmath *module*, which does not change the working
precision (still 15 digits); code that needs more digits must use `mp.workdps`.

### Fortran solver (`fortran/`)

Port of the mpmath simulation in `real128` with OpenMP; details (method, validation, Slurm scripts in `fortran/slurm/`) in `fortran/README.md`.

- `GS_phys` orientation is explicit (`--gs-phys-orientation up|down`); mpmath's is arbitrary.
- The reference files in `results/` were produced with `steps=250, num-points=300` (N = 20, 40)
  and `steps=100, num-points=50` (N = 60, 80), `dps=60`, not with the committed `parameters.ini`.
- Built with `-ffp-contract=off` so the time grid matches NumPy bit for bit; don't remove it.

### Initial states

| `InitialState` | CLI name | Construction |
|---|---|---|
| `GS_PHYS` | `GS_phys` | Ground state + first excited state (normalized) |
| `GS_CAT` | `GS_cat` | Ground state of H₀ |
| `PHYS` | `Phys` | Fock state `|N/2, N/2⟩` (top spin state) |
| `CAT_SUM` | `CatSum` | Superposition of top and bottom Fock states |
