# mslr-recon

**Multi-scale Low-Rank (MSLR) Reconstruction in Julia**

Iterative reconstruction of 3D + time MRI data. Uses a SENSE forward model and a **multi-scale low-rank decomposition** regularizer optimized with a proximal gradient method (FPGM by default, POGM available). Supports both CPU (multi-threaded) and GPU (CUDA) execution.

---

## Background

Accelerated MRI acquisitions collect only a fraction of k-space at each time frame. Recovering a clean image from undersampled data requires exploiting the structure of the signal — in this case, the fact that nearby voxels tend to have correlated temporal dynamics as they belong to the same functional nuclei, which can be modelled as a form of local low-rank structure.

This codebase implements the **multiscale low-rank matrix decomposition** of [Ong & Lustig (2016)](#references), which represents the image as a sum of components each regularized at a different spatial scale:

```
X_final = X_global + X_regional + X_local + ...
```

Each component independently captures low-rank temporal structure at its own patch size, from a single global component spanning the whole volume down to small local patches and single voxels (sparsity). Data consistency is enforced on the sum. This is more expressive than promoting low-rankness at different scales sequentially, as the scales cannot interfere with each other.

---

## Algorithm

The reconstruction solves:

$$\min_{\{\mathbf{X}_k\}_{k=1}^{K}} \quad \frac{1}{2} \left\| \mathcal{A}\left(\sum_{k=1}^{K} \mathbf{X}_k\right) - \mathbf{Y} \right\|_F^2 \quad+\quad \lambda_G \sum_{k=1}^{K} \lambda_k \sum_{p=1}^{P_k} \left\| \mathcal{P}_k(\mathbf{X}_k)_p \right\|_*$$

where:
- $K$ is the number of scales (`Nscales`)
- $\mathcal{A}$ is the block-diagonal SENSE encoding operator (one block per time frame)
- $\mathbf{Y}$ is the measured k-space data shaped as a (space x time) matrix
- $\mathcal{P}_k(\mathbf{X}_k)_p$ is the $p$-th of $P_k$ spatial patches extracted from component $k$, reshaped as a (voxels × time) matrix
- $\|\cdot\|_*$ is the nuclear norm, which is the convex relaxation of the rank of a matrix.
- $\lambda_G$ is a single global multiplier applied to all per-scale weights, exposed here as `λ_GLOBAL` (see below)
- $\lambda_k$'s *relative* weighting across scales is set automatically via the Ong & Lustig (2016) formula:

$$\lambda_k = \sqrt{\nu_k} + \sqrt{N_t} + \sqrt{\log\left(\frac{N_{vox} \cdot N_t}{\max(\nu_k, N_t)}\right)}$$

where $\nu_k$ is the number of voxels in a patch at scale $k$ (not to be confused with the patch index $p$ above). The paper specifies this weight only up to a constant (it is written with "$\sim$"), so the logarithm base is free: this code uses the natural log, whereas Ong & Lustig's reference MATLAB implementation uses $\log_2$ (giving a ~2–3% larger $\lambda_k$). The overall scale of all $\lambda_k$ together is still a free parameter — the paper itself sets it by visual inspection, not from the formula — and is exposed here as `λ_GLOBAL`. See the tuning note below.

Optimization uses `pogm_restart` (from `src/mirt_mod.jl`) with gradient restart. The momentum scheme is configurable via the `mom` parameter (`:fpgm` default, `:pogm` for the Proximal Optimized Gradient Method, `:pgm` for the plain Proximal Gradient Method, i.e. no momentum). The Lipschitz constant is $L = N_{scales} \cdot \sigma_1(\mathcal{A})^2$.

---

## Repository structure

```
mslr-recon/
├── Project.toml              # Julia package dependencies
│
├── src/
│   ├── recon.jl              # Patch extraction/recombination, SVST, k-space utilities
│   ├── mirt_mod.jl           # GPU-compatible pogm_restart + poweriter (modified MIRT port)
│   ├── metrics.jl            # tSNR maps, convergence plots
│   ├── activation.jl         # Barebones GLM t-map for ranking recons (standalone module)
│   └── sense_gpu.jl          # GPU-native SENSE operator (requires CUDA.jl)
│
├── scripts/
│   ├── reconstruct.jl        # Reconstruction module — called by experiment files
│   └── report.jl             # Post-reconstruction reporting (`run_report`)
│
├── utils/
│   └── recon_cache.jl        # `params_match`: skips recomputation when saved params match
│
├── tests/
│   ├── kernel_tests.jl       # SENSE operator adjoint consistency (⟨Ax,y⟩ ≈ ⟨x,A'y⟩)
│   └── sigma1A_tests.jl      # Measure σ₁(A) via power iteration
│
├── examples/
│   └── simulated_demo.jl     # Self-contained toy example (simulated data, CPU, minutes) — start here
│
└── experiments/
    ├── 20260317tap.jl        # Finger-tapping, 18 coils, Nt=387, 1-scale half-overlapping; λ sweep over 2 datasets
    └── 20260409tap.jl        # Finger-tapping, 21 coils, Nt=375, 1-scale half-overlapping; λ sweep over 2 datasets
```

---

## Getting started

### Requirements

- Julia ≥ 1.9 (tested on 1.12)
- [BART](https://mrirecon.github.io/bart/) for computing sensitivity maps (external, not included)
- NVIDIA GPU + [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl) ≥ 5.4 for GPU acceleration (optional; tested with 5.11.0)
- Tested package versions are in the `[compat]` section of `Project.toml`; the full resolved set is in `Manifest.toml` (git-ignored, created by `Pkg.instantiate()`)

### Installation

```bash
git clone https://github.com/your-username/mslr-recon.git
cd mslr-recon
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Try it without data (simulated demo)

No download and no GPU needed. `examples/simulated_demo.jl` simulates a small 3D + time experiment (24×24×10 voxels, 6 coils, 80 frames, two task-activated regions, time-varying R = 4 undersampling, noise), reconstructs it with `run_recon` on the CPU, and evaluates NRMSE and the task-activation GLM against the zero-filled adjoint and a fully sampled reference:

```bash
julia -t auto --project=. examples/simulated_demo.jl
```

The first run precompiles packages (a few minutes); the three reconstructions then take seconds each. Representative output (CPU; the seed is fixed):

```
method                      NRMSE    peak t   #vox t>5  mean t, ROI  mean t, elsewhere
fully sampled (R=1)         0.018    15.6     32        11.7         -0.04
zero-filled SENSE adjoint   0.181    3.6      0         1.2          0.23
MSLR λ_GLOBAL=0.03          0.011    16.5     725       14.5         4.75
MSLR λ_GLOBAL=0.1           0.024    12.3     1271      10.4         6.34
MSLR λ_GLOBAL=0.3           0.055    6.2      473       5.8          4.92
```

MSLR cuts the error from 0.18 to ~0.01–0.05 and recovers the simulated activation. Note the last column: low-rank denoising also inflates OLS t-statistics outside the active regions (the fully sampled reference is ≈ 0 there), because the reconstructed residuals are no longer white. This is the same effect that inflates tSNR in real data (see the GLM section below): compare reconstructions at a fixed sampling pattern, and read the activation (ROI) and non-activation (elsewhere) columns together, rather than treating either as a calibrated statistic. Environment variables `MSLR_DEMO_NT`, `MSLR_DEMO_ITERS` and `MSLR_DEMO_PATCHES` (e.g. `"6,6,5"`) shrink or change the problem.

### Memory and run time

`run_recon` reads the whole k-space file into memory before extracting the sampled points, so peak memory is dominated by `Nx·Ny·Nz·Nvc·Nt × 8 bytes` (≈ 30 GB for the paper data: 90×90×60 voxels, 21 coils, 375 frames), plus one `Nx·Ny·Nz·Nt × 8 byte` image series per scale (≈ 1.5 GB each) and working copies during the iterations. A three-scale GPU run on that data used about 33 GB of VRAM. On a typical desktop, use the simulated demo above, or reconstruct a reduced version of your own data (fewer frames, fewer slices or a cropped FOV; keep the k-space and sensitivity maps consistent).

### Running a reconstruction

Copy an existing experiment file, update the paths and scan parameters, and run:

```bash
cp experiments/20260409tap.jl experiments/my_experiment.jl
# edit my_experiment.jl — set paths and use_gpu
```

**CPU** (multi-threaded patch SVDs):
```bash
julia -t auto experiments/my_experiment.jl
```

**GPU** (cuFFT for A/A' + CUSOLVER for patch SVDs, recommended):
```bash
julia experiments/my_experiment.jl
```

Set `use_gpu = true` or `false` inside the experiment file to choose the backend. Output is saved to the path specified by `fn_recon`.

### Generating a report

```bash
julia scripts/report.jl /path/to/recon.mat
```

Optional flags:
```bash
--no-components     # skip per-scale component figures
```

Three artifacts are written to the same directory as the input `.mat`, with a filename prefix matching its basename:
- `<prefix>_report.png` — single 2×2 figure: optimization convergence, relative iterate change, mean magnitude montage, tSNR montage.
- `<prefix>_report.txt` — short text summary: parameters used, convergence stats (iterations reached, restarts, final costs, final `‖Δx‖/‖x‖`), and image-quality stats (intensity range + tSNR).
- `<prefix>_scale<k>.png` — per-scale mean magnitude (one per scale when `Nscales > 1`).

#### Task-activation GLM (`src/activation.jl`)

For task fMRI, tSNR is a misleading quality metric — over-regularization shrinks
temporal variance, *inflating* tSNR while suppressing the BOLD signal. Activation
is the principled arbiter: static structural aliasing is temporally constant, so
it projects onto the intercept regressor and **cannot inflate the task
t-statistic**, whereas it directly inflates tSNR via the temporal mean.

`src/activation.jl` provides a standalone `ActivationGLM` module with a barebones
GLM t-map for ranking reconstructions. It is **not** wired into `run_report` — use
it directly from the REPL or an analysis script:

```julia
include("src/activation.jl")
using .ActivationGLM

paradigm = (
    tr        = 0.8f0,
    onsets    = [collect(0f0:40f0:320f0), collect(20f0:40f0:320f0)],  # tap, rest (s)
    durations = [fill(20f0, 9), fill(20f0, 9)],
    contrast  = [1f0, -1f0, 0f0],                                     # tap > rest
    n_discard = 0)

t_vol, brain_mask, df = activation_tmap(X_recon, paradigm)
stats = activation_summary(t_vol, brain_mask)
```

This cleanly arbitrates **recon parameters at a fixed sampling pattern**.
Comparing *across* sampling schemes (e.g. static-mask CAIPI vs time-varying) is
still confounded — a static mask biases both tSNR and whole-brain suprathreshold
count; use peak *t* at a fixed anatomical voxel there instead.

This is a deliberately minimal arbiter for *ranking* recons — it has **no new
dependencies** (Lanczos HRF, fixed-*t* cutoff, intensity-threshold brain mask) and
its t-values match the full pipeline exactly (validated, *r* = 1.0). For
publication-grade maps — BET masking, FDR correction, NIfTI/fsleyes export,
orthogonal slice views — use the separate [`fmri-analysis`](https://github.com/your-username/fmri-analysis) repo.

---

## Writing an experiment file

Each experiment file calls `run_recon(; ...)` with keyword arguments. Here is a minimal example:

```julia
using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Revise
Revise.includet(joinpath(@__DIR__, "..", "scripts", "reconstruct.jl"))
using .Reconstruct

run_recon(
    fn_ksp          = "/data/my_experiment/kspace.mat",
    fn_smaps        = "/data/my_experiment/smaps_bart.mat",
    fn_recon        = "/data/my_experiment/recon.mat",
    PATCH_SIZES     = [[90,90,60], [10,10,10]],   # one component per scale
    STRIDES         = [[90,90,60], [10,10,10]],   # non-overlapping
    σ1A = 1.0,                           # set to `nothing` to compute via power iteration
    use_gpu         = true,              # false for CPU
    mom             = :fpgm,            # :fpgm (default), :pogm, or :pgm
    # NITERS, conv_tol, λ_GLOBAL, cycle_spin have defaults; override if needed:
    # NITERS          = 200,
    # conv_tol        = 1e-5,
    # λ_GLOBAL        = 1.0,            # global scaling factor for all λ_k
    # cycle_spin      = false,           # random spatial shifts for shift-invariant regularization
)
```

Image dimensions (`Nx`, `Ny`, `Nz`), number of coils (`Nvc`), and number of frames (`Nt`) are inferred automatically from the k-space file. The sensitivity maps must match the k-space spatial dimensions and coil count — an assertion fires at load time if they don't.

Real experiment files declare all parameters as `const` and use a three-branch guard around `run_recon`:
- **Output missing** → run reconstruction and report.
- **Output exists, params match** → skip reconstruction, regenerate report only.
- **Output exists, params differ** → print a warning and skip entirely (no overwrite).

This prevents accidentally clobbering a previous run when parameters change. To run with new parameters, move the old output to a subdirectory first, then re-run.

### Patch schedule guide

| Schedule | `PATCH_SIZES` | When to use |
|:---------|:-------------|:------------|
| Single-scale local LR | `[[6,6,6]]` | Fastest; good starting point |
| Global + local | `[[90,90,60], [6,6,6], [1,1,1]]` | When global temporal drift is present |
| Full multi-scale | `[[90,90,60],[30,30,30],[10,10,10],[6,6,6],[1,1,1]]` | Maximum expressivity |

Set `STRIDES = PATCH_SIZES` for non-overlapping patches (fastest). Use `STRIDES = [cld.(p, 2) for p in PATCH_SIZES]` for half-overlapping (smoother boundaries).

---

## GPU acceleration

GPU support requires [CUDA.jl](https://github.com/JuliaGPU/CUDA.jl):

```bash
julia -e 'using Pkg; Pkg.add("CUDA")'
```

When `use_gpu = true`, the reconstruction:
- Moves sensitivity maps and k-space to GPU with `cu()`
- Replaces `MIRT.Asense` (FFTW-based) with `Asense_gpu` (cuFFT-based, defined in `src/sense_gpu.jl`)
- Runs patch SVDs sequentially via CUSOLVER instead of multi-threaded LAPACK
- Brings results back to CPU before saving

The GPU operator `Asense_gpu` uses the same FFT convention and normalization as `MIRT.Asense` with `fft_forward=true, unitary=true`, giving $\sigma_1(\mathcal{A}) \leq 1$ (exactly 1 for the fully-sampled operator; slightly less under subsampling).

**Memory requirements**

Peak VRAM is set by three terms that are simultaneously live:

```
peak ≈ N_opt × |X| + |img| + 3 × |ksp| + persistent
```

where `|X| = Nx·Ny·Nz·Nt·Nscales × 8 B` (the full reconstruction tensor), `|img| = |X|/Nscales` (gradient transient), `|ksp| = (Nx·Ny·Nz/R)·Nvc·Nt × 8 B` (k-space appears 3×: 1 stored + 2 `dc_cost` transients), and `persistent` covers smaps, the sampling mask, and small index arrays. `N_opt` depends on `mom`: 6 for `:fpgm` (default), 9 for `:pogm`, 5 for `:pgm`.

**Worked example** — N=90×90×60, Nt=387, Nvc=21, R=6, Nscales=2, `mom=:fpgm` (default):

| Term | Size |
|:-----|-----:|
| 6 × \|X\| (FPGM buffers) | 18.1 GB |
| \|img\| (gradient transient) | 1.5 GB |
| 3 × \|ksp\| (k-space terms) | 15.8 GB |
| persistent (smaps + Ω + idx) | 0.5 GB |
| **Total** | **~35.9 GB** |

With `mom=:pogm` the buffer term rises to 9 × \|X\| ≈ 27.1 GB, giving ~44.9 GB total.

Note that `|ksp|` does not scale with `Nscales` — adding more scales raises only the POGM buffer term. For high Nvc or long Nt, the k-space terms can dominate. The same formula applies to CPU RAM (see `CLAUDE.md` for minor CPU/GPU differences); RAM is rarely the binding constraint.

---

## Input data format

| File | Format | Key | Shape |
|:-----|:-------|:----|:------|
| K-space | HDF5-backed `.mat` (v7.3) | `ksp_epi_zf` | `(Nx, Ny, Nz, Nvc, Nt)` ComplexF32 |
| Sensitivity maps | `.mat` | `smaps` | `(Nx, Ny, Nz, Nvc)` ComplexF32 |

Zero entries in the k-space file are treated as unsampled. The sampling mask is inferred automatically.

## Output file format

The length of the per-iteration traces is `Niters_run+1`, where `Niters_run ≤ NITERS` (early stopping may exit before the cap).

| Key | Shape | Description |
|:----|:------|:------------|
| `X_recon` | `(Nx, Ny, Nz, Nt)` ComplexF32 | Reconstructed image as sum of all components |
| `X` | `(Nx, Ny, Nz, Nt, Nscales)` ComplexF32 | Individual scale components |
| `omega` | `(Nx, Ny, Nz, Nt)` Bool | k-space sampling mask |
| `dc_costs` | `(Niters_run+1,)` | Data-consistency cost per iteration |
| `reg_costs` | `(Niters_run+1,)` | Regularization cost per iteration |
| `restarts` | `(Niters_run+1,)` Bool | Momentum restart events |
| `rel_changes` | `(Niters_run+1,)` | Relative iterate change `‖Δx‖/‖x‖` (NaN at iter 0) |
| `lambdas` | `(Nscales,)` | Per-scale regularization weights |
| `patch_sizes` | nested vectors | Per-scale patch shapes |
| `strides` | nested vectors | Per-scale strides |
| `R` | scalar | Acceleration factor |
| `sigma1A` | scalar | Spectral norm of $\mathcal{A}$ |
| `L` | scalar | Lipschitz constant `Nscales · σ₁(A)²` |
| `Nscales` | scalar | Number of decomposition scales |
| `Niters` | scalar | NITERS cap (compare to `length(dc_costs)-1` to detect early stop) |
| `used_gpu` | Bool | Whether GPU was used |
| `device` | string | GPU name, or `<CPU model> (<n> threads)` |
| `mom` | string | Momentum scheme (`fpgm` / `pogm` / `pgm`) |
| `conv_tol` | scalar | Early-stopping tolerance |
| `lambda_global` | scalar | Global λ scaling factor (`λ_GLOBAL`) |
| `cycle_spin` | Bool | Whether random cycle spinning was enabled |
| `runtime_s` | scalar | Wall-clock seconds for the optimizer |
| `iter_time_s` | scalar | Average wall-clock seconds per iteration |

---

## Tips

**λ's relative scaling is automatic; its overall magnitude is not.** The Ong & Lustig formula fixes the *relative* weighting of $\lambda_k$ across scales from patch geometry and Nt, and assumes the input k-space is prewhitened (σ_ksp ≈ 1) — BART's noise-prewhitening step satisfies this. But the formula is only specified up to a constant, and the paper itself sets that constant by visual inspection rather than deriving it — there is no formula-driven value for `λ_GLOBAL`. Expect to manually sweep `λ_GLOBAL` (see `LAMBDA_SWEEP` in experiment files) and pick a value by inspecting reconstructions.

**Lipschitz constant.** `σ₁(A) ≤ 1.0` always — the unsubsampled operator is exactly unitary but subsampling reduces the spectral norm slightly (empirically `σ₁(A) ≈ 0.968` for the 20260409tap dataset). Set `σ1A = nothing` on the first run to measure it via power iteration (~20 min via `tests/sigma1A_tests.jl`), then hard-code the result. Using `1.0` is safe (conservative step size) but ~6.7% suboptimal.

**Memory.** If VRAM is tight, reduce `Nscales` (each scale adds `N_opt × Nx·Ny·Nz·Nt × 8 B` to the optimizer buffer, where `N_opt` is 6 for `:fpgm`, 9 for `:pogm`) or reduce `Nvc` at the BART sensitivity-map compression step. The k-space term `3 × |ksp|` is fixed regardless of `Nscales` or `mom`. Switch to `use_gpu = false` to use RAM instead of VRAM; set `-t auto` to use all CPU threads for the patch SVDs.

**Convergence.** Early stopping fires when the relative image-iterate change `‖x_new − x_prev‖_F / ‖x_prev‖_F` falls below `conv_tol` (default `1e-5`). The check is gated by a `conv_min_iter`-iteration grace period (default 10) after each gradient restart — a restart resets momentum so the next step's rel_change is momentum-free and systematically smaller than the values used to calibrate `conv_tol`, making an immediate check unreliable. The grace period decays by 1 each time a restart fires (floored at 1), so a chain of restarts near convergence does not permanently block early stopping. The iterate compared is the prox-step output (before momentum extrapolation). The default `NITERS=200` acts as a hard cap. Set `conv_tol=0` to always run all iterations. For fMRI, underfitting (stopping too early) is the main risk — aliasing artifacts left by an underconverged reconstruction appear as spurious spatial structure that tSNR cannot detect, since temporally static artifacts do not inflate temporal variance.

**REPL workflow.** Experiment files use `Revise.includet` so you can re-run them in the same REPL session without restarting Julia. Revise also automatically picks up edits to `src/` files while the REPL is open.

---

## References

Full BibTeX entries are in [`REFERENCES.bib`](REFERENCES.bib). Key citations:

**Core algorithm**
- Ong & Lustig (2016). Beyond low rank + sparse: Multiscale low rank matrix decomposition. *IEEE J. Sel. Top. Signal Process.*, 10(4), 672–687. https://doi.org/10.1109/JSTSP.2016.2545518 — MSLR regularizer and λ_k formula.

**Optimizer**
- Kim & Fessler (2018). Adaptive restart of the optimized gradient method for convex optimization. *J. Optim. Theory Appl.*, 178(1), 240–263. https://doi.org/10.1007/s10957-018-1287-4 — POGM with gradient restart; ported in `src/mirt_mod.jl`.
- Beck & Teboulle (2009). A fast iterative shrinkage-thresholding algorithm. *SIAM J. Imaging Sci.*, 2(1), 183–202. https://doi.org/10.1137/080716542 — FISTA / FPGM (default `mom=:fpgm`).

**Forward model**
- Pruessmann et al. (1999). SENSE: sensitivity encoding for fast MRI. *Magn. Reson. Med.*, 42(5), 952–962. https://doi.org/10.1002/(SICI)1522-2594(199911)42:5<952::AID-MRM16>3.0.CO;2-S
- Fessler & Sutton (2003). Nonuniform fast Fourier transforms using min-max interpolation. *IEEE Trans. Signal Process.*, 51(2), 560–574. https://doi.org/10.1109/TSP.2002.807005 — NUFFT underlying `MIRT.Asense`.

**Related fMRI reconstruction**
- Chiew et al. (2015). Recovering task fMRI signals from highly under-sampled data with low-rank and temporal subspace constraints. *NeuroImage*, 114, 98–111. https://doi.org/10.1016/j.neuroimage.2015.03.055 — k-t FASTER; closest comparable fMRI reconstruction approach.

---

## Acknowledgements

The POGM optimizer uses `pogm_restart` from [MIRT.jl](https://github.com/JeffFessler/MIRT.jl) (Donghwan Kim & Jeff Fessler, University of Michigan).