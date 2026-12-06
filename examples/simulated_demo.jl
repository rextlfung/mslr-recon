#=
simulated_demo.jl
Self-contained toy example: no data download, no GPU, runs on a desktop CPU.

Simulates a small 3D + time "fMRI" experiment (phantom with two task-activated
regions, multi-coil receive, time-varying R = 4 undersampling in ky-kz, noise),
reconstructs it with MSLR (`run_recon`), and compares against the zero-filled
SENSE adjoint and a fully sampled reference using NRMSE and the task-activation GLM
(`src/activation.jl`).

Run (from the repo root):
    julia --project=. examples/simulated_demo.jl            # multi-threaded: add `-t auto`

Outputs go to examples/output/ (git-ignored). Set MSLR_DEMO_NT / MSLR_DEMO_ITERS
to shrink the problem further, e.g.  MSLR_DEMO_NT=40 MSLR_DEMO_ITERS=30.
=#

using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Random, LinearAlgebra, Statistics, FFTW, MAT
using MIRT: Asense

include(joinpath(@__DIR__, "..", "scripts", "reconstruct.jl"))
include(joinpath(@__DIR__, "..", "src", "activation.jl"))
using .Reconstruct
using .ActivationGLM

# ── Problem size ──────────────────────────────────────────────────────────────
const Nx, Ny, Nz = 24, 24, 10          # voxels
const Nvc        = 6                   # receive coils
const Nt         = parse(Int, get(ENV, "MSLR_DEMO_NT", "80"))      # frames
const TR         = 2.0                 # s
const R          = 4                   # acceleration (ky-kz)
const TSNR_IMG   = 40.0                # image-domain SNR of the baseline signal
const NITERS     = parse(Int, get(ENV, "MSLR_DEMO_ITERS", "60"))
const LAMBDAS    = [0.03, 0.1, 0.3]    # λ_GLOBAL sweep
# Patch sizes, one entry per scale (default: global + local); e.g. MSLR_DEMO_PATCHES="6,6,5" for local only
const PATCH_SIZES = [parse.(Int, split(ps, ",")) for ps in split(get(ENV, "MSLR_DEMO_PATCHES", "24,24,10;6,6,5"), ";")]
const STRIDES     = [cld.(ps, 2) for ps in PATCH_SIZES]            # half-overlapping
const OUTDIR     = get(ENV, "MSLR_DEMO_OUT", joinpath(@__DIR__, "output"))

rng = MersenneTwister(0)
mkpath(OUTDIR)

# ── Task paradigm: 20 s tap / 20 s rest blocks ────────────────────────────────
nblocks   = cld(Nt * TR, 40)
onsets    = [collect(20.0:40.0:(40.0 * nblocks)), collect(0.0:40.0:(40.0 * nblocks - 20.0))]  # tap, rest
durations = [fill(20.0, length(onsets[1])), fill(20.0, length(onsets[2]))]
paradigm  = (tr = Float32(TR), onsets = onsets, durations = durations,
             contrast = [1.0, -1.0, 0.0], n_discard = 0)               # tap > rest
design    = build_design_matrix(onsets, durations, Nt, TR)
task      = design[:, 1] ./ maximum(design[:, 1])                       # peak-normalized regressor

# ── Phantom: static anatomy + 2 task-activated blobs ──────────────────────────
xs = range(-1, 1; length = Nx); ys = range(-1, 1; length = Ny); zs = range(-1, 1; length = Nz)
X = [xs[i] for i in 1:Nx, j in 1:Ny, k in 1:Nz]
Y = [ys[j] for i in 1:Nx, j in 1:Ny, k in 1:Nz]
Z = [zs[k] for i in 1:Nx, j in 1:Ny, k in 1:Nz]
head = (X ./ 0.8) .^ 2 .+ (Y ./ 0.9) .^ 2 .+ (Z ./ 0.9) .^ 2 .< 1
base = Float64.(head)
for _ in 1:6                                        # smooth static texture
    c = 0.5 .* (2 .* rand(rng, 3) .- 1); w = 0.15 + 0.15 * rand(rng); a = 0.4 * (2 * rand(rng) - 1)
    base .+= a .* exp.(-((X .- c[1]) .^ 2 .+ (Y .- c[2]) .^ 2 .+ (Z .- c[3]) .^ 2) ./ (2w^2))
end
base .*= head
roi = falses(Nx, Ny, Nz)
for c in ([0.35, 0.25, 0.1], [-0.35, -0.2, -0.1])
    roi .|= ((X .- c[1]) .^ 2 .+ (Y .- c[2]) .^ 2 .+ (Z .- c[3]) .^ 2) .< 0.2^2
end
roi .&= head
truth = Array{Float32}(undef, Nx, Ny, Nz, Nt)
for t in 1:Nt
    truth[:, :, :, t] = base .* (1 .+ 0.05 .* task[t] .* roi)   # 5 % BOLD-like change
end

# ── Coil sensitivities: Gaussian lobes around the object with smooth phase ────
smaps = zeros(ComplexF32, Nx, Ny, Nz, Nvc)
for c in 1:Nvc
    θ = 2π * (c - 1) / Nvc
    p = 1.4 .* (cos(θ), sin(θ))
    d2 = (X .- p[1]) .^ 2 .+ (Y .- p[2]) .^ 2
    smaps[:, :, :, c] = exp.(-d2 ./ (2 * 1.0^2)) .* cis.(0.8 .* (cos(θ) .* X .+ sin(θ) .* Y) .+ 0.2 .* Z)
end
smaps ./= sqrt.(sum(abs2.(smaps); dims = 4)) .+ eps(Float32)     # run_recon normalizes the same way

# ── Time-varying variable-density mask in (ky, kz); kx is fully sampled ───────
nsamp  = (Ny * Nz) ÷ R
ky_idx = [abs(j - (Ny + 1) / 2) / (Ny / 2) for j in 1:Ny, k in 1:Nz]
kz_idx = [abs(k - (Nz + 1) / 2) / (Nz / 2) for j in 1:Ny, k in 1:Nz]
pdf    = exp.(-((ky_idx .^ 2 .+ kz_idx .^ 2) ./ 0.35^2)) .+ 0.05
calib  = (abs.(ky_idx) .<= 2 / Ny * 2) .& (abs.(kz_idx) .<= 2 / Nz * 2)   # always-sampled center
Ω = falses(Nx, Ny, Nz, Nt)
for t in 1:Nt
    keys = log.(rand(rng, Ny, Nz)) ./ pdf                      # weighted sampling without replacement
    keys[calib] .= Inf
    sel = partialsortperm(vec(keys), 1:nsamp; rev = true)
    m2  = falses(Ny, Nz); m2[sel] .= true
    Ω[:, :, :, t] .= reshape(m2, 1, Ny, Nz)
end
println("Simulated problem: $(Nx)x$(Ny)x$(Nz) voxels, $Nvc coils, $Nt frames, R = $(round((Nx*Ny*Nz)/sum(Ω[:,:,:,1]); digits=2))")

# ── Forward model: k-space = A x + noise (same Asense operator run_recon uses) ─
σ_noise = mean(base[head]) / TSNR_IMG / sqrt(2)                # per real/imag component; unitary FFT keeps σ
ksp0    = zeros(ComplexF32, Nx, Ny, Nz, Nvc, Nt)
zf      = zeros(ComplexF32, Nx, Ny, Nz, Nt)                    # zero-filled SENSE adjoint (baseline)
full    = zeros(ComplexF32, Nx, Ny, Nz, Nt)                    # fully sampled (R = 1), same noise level
for t in 1:Nt
    A = Asense(Ω[:, :, :, t], smaps; fft_forward = true, unitary = true)
    y = A * truth[:, :, :, t]                                  # (Nsamples, Nvc)
    y = ComplexF32.(y .+ σ_noise .* complex.(randn(rng, size(y)...), randn(rng, size(y)...)))
    tmp = zeros(ComplexF32, Nx * Ny * Nz, Nvc)
    tmp[vec(Ω[:, :, :, t]), :] = y
    ksp0[:, :, :, :, t] = reshape(tmp, Nx, Ny, Nz, Nvc)
    zf[:, :, :, t] = A' * y
    Afull = Asense(trues(Nx, Ny, Nz), smaps; fft_forward = true, unitary = true)
    yfull = Afull * truth[:, :, :, t]
    yfull = yfull .+ σ_noise .* complex.(randn(rng, size(yfull)...), randn(rng, size(yfull)...))
    full[:, :, :, t] = Afull' * ComplexF32.(yfull)
end
fn_ksp, fn_smaps = joinpath(OUTDIR, "sim_ksp.mat"), joinpath(OUTDIR, "sim_smaps.mat")
matwrite(fn_ksp,   Dict("ksp_epi_zf" => ksp0); compress = true)
matwrite(fn_smaps, Dict("smaps" => smaps);     compress = true)

# ── Reconstruct (CPU) for each λ ──────────────────────────────────────────────
recons = Dict{Float64, Array{ComplexF32,4}}()
for λ in LAMBDAS
    fn_out = joinpath(OUTDIR, "sim_recon_lambda$(λ).mat")
    run_recon(fn_ksp = fn_ksp, fn_smaps = fn_smaps, fn_recon = fn_out,
              PATCH_SIZES = PATCH_SIZES, STRIDES = STRIDES, NITERS = NITERS,
              σ1A = 1.0, use_gpu = false, mom = :fpgm, conv_tol = 1e-3, λ_GLOBAL = λ)
    recons[λ] = ComplexF32.(matread(fn_out)["X_recon"])
end

# ── Evaluate: NRMSE vs truth and task-activation GLM ──────────────────────────
mask = simple_brain_mask(dropdims(mean(truth; dims = 4); dims = 4))
function evaluate(name, img)
    mag = Float32.(abs.(img))
    α   = dot(vec(truth[mask, :]), vec(mag[mask, :])) / dot(vec(mag[mask, :]), vec(mag[mask, :]))   # scale (adjoint is ~1/R)
    nrmse = norm(α .* mag[mask, :] .- truth[mask, :]) / norm(truth[mask, :])
    t_vol, bm, _ = activation_tmap(img, paradigm; brain_mask = mask)
    s = activation_summary(t_vol, bm)
    (name = name, nrmse = nrmse, peak_t = s.peak_t, nsupra = s.n_supra,
     roi_t = mean(t_vol[roi .& mask]), bg_t = mean(t_vol[mask .& .!roi]))
end
rows = [evaluate("fully sampled (R=1)", full), evaluate("zero-filled SENSE adjoint", zf)]
append!(rows, [evaluate("MSLR λ_GLOBAL=$λ", recons[λ]) for λ in LAMBDAS])

println("\n", rpad("method", 28), rpad("NRMSE", 9), rpad("peak t", 9), rpad("#vox t>5", 10), rpad("mean t, ROI", 13), "mean t, elsewhere")
for r in rows
    println(rpad(r.name, 28), rpad(round(r.nrmse; digits = 3), 9), rpad(round(r.peak_t; digits = 1), 9),
            rpad(r.nsupra, 10), rpad(round(r.roi_t; digits = 1), 13), round(r.bg_t; digits = 2))
end
println("(ROI = the 2 simulated active blobs, ", count(roi .& mask), " voxels in the mask; 'elsewhere' = mean t over all other brain voxels.)")
println("""

How to read this:
  * NRMSE: error vs the noise-free truth after a scalar fit; MSLR should be far below the zero-filled adjoint.
  * ROI t: task-activation strength; MSLR should recover it (near or above the fully sampled R = 1 reference).
  * 'elsewhere' t should be ~0 (see the fully sampled row). For MSLR it is not: low-rank denoising makes the
    residuals non-white, which inflates OLS t-statistics (and tSNR) everywhere. Use these t-values to rank
    reconstructions at a fixed sampling pattern (see src/activation.jl), not as calibrated statistics, and
    compare 'ROI' against 'elsewhere' rather than reading either alone.""")
println("\nFiles written to $OUTDIR")
