# Oscillon / SCTLN

<p align="center">
  <img width="50%" alt="Image" src="https://github.com/user-attachments/assets/769beeef-268a-46e7-bfed-89a6ee60d541" />
</p>

[![Actions Status][actions-badge]][actions-link]
[![Documentation Status][rtd-badge]][rtd-link]

[![PyPI version][pypi-version]][pypi-link]
[![Conda-Forge][conda-badge]][conda-link]
[![PyPI platforms][pypi-platforms]][pypi-link]

<!-- SPHINX-START -->

<!-- prettier-ignore-start -->
[actions-badge]:            https://github.com/lburtle/oscillon/actions/workflows/ci.yml/badge.svg
[actions-link]:             https://github.com/lburtle/oscillon/actions
[conda-badge]:              https://img.shields.io/conda/vn/conda-forge/oscillon
[conda-link]:               https://github.com/conda-forge/oscillon-feedstock
[pypi-link]:                https://pypi.org/project/oscillon/
[pypi-platforms]:           https://img.shields.io/pypi/pyversions/oscillon
[pypi-version]:             https://img.shields.io/pypi/v/oscillon?include_prereleases
[rtd-badge]:                https://readthedocs.org/projects/oscillon/badge/?version=latest
[rtd-link]:                 https://oscillon.readthedocs.io/en/latest/?badge=latest
[coverage-badge]:           https://codecov.io/github/lburtle/oscillon/branch/main/graph/badge.svg
[coverage-link]:            https://codecov.io/github/lburtle/oscillon
<!-- prettier-ignore-end -->

`oscillon` is a Python implementation of Combinatorial Threshold-Linear Networks (CTLNs) and of the **SCTLN**
(Soft-topology CTLN) method for fitting a CTLN's graph structure and dynamics to target activity with a
gradient-free evolutionary search. This repository is the code supplement for:

> Landon Burtle. **"SCTLNs: Learning Graph Structure and Dynamics in Combinatorial Threshold-Linear Networks via
> Evolution Strategies."** November 28, 2026.

No arXiv preprint has been posted yet; this repository is currently the only public reference for the paper's
methods and results.

## Abstract

Combinatorial Threshold Linear Networks (CTLNs) are an emerging class of continuous-time Recurrent Neural
Networks which provide a new avenue to analyzable RNNs by leveraging their combinatorial structure. These models
have shown capable of exhibiting several types of attractors, however have conventionally been constructed by
hand, and as such, there is no current mechanism for computationally fitting these models to desired target
dynamics. We present the Soft topology Combinatorial Threshold Linear Network (SCTLN), a soft relaxation of the
CTLN family, as a method for fitting these networks to target dynamics, leveraging a gradient-free evolutionary
search (OpenAI-ES) and a soft-topology search mechanism, as well as a frozen affine readout to map the learned
basis to the desired activations. We achieve an oscillation emergence rate of 0.99 (148/150) from unstructured
asymmetric initialization, whereas Adam with gradient clipping produced no oscillation in 180 runs, showing that
the evolutionary search on soft topology reliably discovers non-canonical cyclic structure, with a Hamiltonian
cycle recovery rate of 0.92 (138/150), as well as a high-fidelity warm-start fit at the seeded cycle's own period
achieving a mean readout MSE of 0.0028 compared to a constant-mean baseline of 1.05. Thresholding the learned
gates yields a genuine CTLN whose graph is unambiguous and to which the existing graph rules apply, but whose
dynamics differ substantially from the trained network's, so the theory characterizes the discovered structure
rather than certifying trained dynamics. In ablations, a fixed acyclic topology and gradient descent each failed
to produce oscillation in this setting, and a fixed cyclic topology oscillated but fit poorly.

## Setup

The package is installed in the usual way, either with [`uv`](https://docs.astral.sh/uv/) (this project ships a
`uv.lock`) or plain `pip`:

```bash
uv sync                       # creates .venv and installs oscillon + dependencies
# or
pip install -e .
```

Core dependencies are `jax`, `jaxlib`, `numpy`, `networkx`, `matplotlib`, and `torch` (see `pyproject.toml`).
Requires Python >= 3.10. GPU/CUDA extras are available as `oscillon[cuda12]`, `[cuda12-local]`, `[cuda13-local]`.

The `experiments/` scripts described below are not part of the installed package; run them in place with the
package on your path (`uv run python experiments/n_cycle.py` or, after `pip install -e .`, plain
`python experiments/n_cycle.py`).

Training was run on UVA Rivanna CPU nodes (8 cores, 16 GB). With the hyperparameters in Appendix A.4
(`P = 512` candidates, 9,000 topology-search + 5,000 refinement generations, ~7.2M rollouts per run), a full
150-seed sweep (Sections 4.1-4.3) takes roughly 9 hours.

## Repository structure

```
.
├── docs/                          Sphinx docs (published on readthedocs; includes this README)
├── examples/                      Minimal runnable demos of the public `oscillon` API (not the paper's figures)
│   ├── basic_simulation.py          build a soft-topology CTLN, roll it out, plot the trajectory
│   └── evolve_topology.py           evolve a topology against a target signal with OpenAI-ES
├── experiments/                   Paper-specific scripts, sweep logs, and result dumps (not packaged)
│   ├── n_cycle.py                   main discovery sweep -> Fig. 1, Fig. 5 (Sec. 4.1-4.3)
│   ├── n_cycle_cyclic.py            seeded-initialization run -> Fig. 3, Fig. 6 (Sec. 4.1, App. A.6)
│   ├── n_cyclic_MSE.py / .sh        z=2 sub-sweep feeding Sec. 4.1's "at z=2, 49/50" statistic
│   ├── n_seeded_MSE.py / .sh        seeded-initialization sweep, Appendix A.6
│   ├── gradient_baseline.py / .sh   Adam/gradient-clipping ablation -> Table 1 (Sec. 5.1)
│   ├── topo_ablation_sweep.py       fixed-topology ablation, current version (Sec. 5.2, App. A.7)
│   ├── soft_top_ablation.py         legacy fixed-topology ablation (superseded, kept for provenance)
│   ├── random_substrate_baseline.py untrained-substrate baseline (Sec. 5.3)
│   ├── hardening_analysis.py        gate-saturation / soft-vs-hardened divergence stats (Sec. 4.3)
│   ├── recover_topology.py          recompute adjacency/Hamiltonian rate from saved edge-commitment values
│   ├── topology_analysis.py         interior-fixed-point / Jacobian analysis helpers (App. A.2)
│   ├── ...                          ~70 further diagnostic, analysis, and sanity-check scripts
│   ├── images/                      all generated figures, including the ones used in the paper
│   │   └── phase_portraits/           per-ablation phase-portrait and grid plots
│   ├── hyperparameters/             hyperparameter dumps + `*.jsonl` sweep logs (current)
│   ├── hyperparameters_before_bug_fix/   same, from before the z_std-handling fix (kept for provenance)
│   ├── results/                     main sweep, gradient-baseline, and seeded-MSE result files
│   ├── results_topo_abl_v2/         fixed acyclic-chain ablation, per-seed records + merged summary (current)
│   ├── results_topo_abl_cycle_v2/   fixed-cycle ablation, per-seed records + merged summary (current)
│   ├── results_random_baseline/     Sec. 5.3 records
│   ├── results_before_bug_fix/      superseded topology-ablation results (kept for provenance)
│   └── *.out / *.err                stdout/stderr logs from the Slurm batch runs on Rivanna
├── src/oscillon/                  the installable `oscillon` package
│   ├── ctln/                        topology, dynamics, graph, and readout -- the (S)CTLN model itself
│   ├── search/                      OpenAI-ES optimizer (`es.py`) and the warm/crystallize training loop (`train.py`)
│   ├── analysis/                    placeholder -- post-hoc analysis still lives in `experiments/` scripts
│   ├── io/                          placeholder -- result serialization is still ad hoc in `experiments/`
│   └── cli.py                       `oscillon simulate` smoke-test entry point
├── tests/                          pytest unit tests for `src/oscillon`
├── pyproject.toml / uv.lock        package metadata and locked dependencies
├── LICENSE                         BSD-3-Clause
└── README.md                       this file
```

## Package overview

The paper's model and search live in `src/oscillon/ctln` and `src/oscillon/search`:

- `ctln/topology.py` -- soft-gate parameterization (`BlockSoftSpec`, Eq. 3-4), hardening (Eq. 5), and the
  asymmetric-logit initializations used in the sweeps.
- `ctln/dynamics.py` -- forward-Euler simulation of the threshold-linear ODE (Eq. 1-2).
- `ctln/graph.py` -- graph construction/visualization (`plot_network_graph`, used for Fig. 1a and Fig. 3).
- `ctln/readout.py` -- closed-form ridge-regression readout (Sec. 3.1).
- `search/es.py` -- OpenAI-ES optimizer (antithetic sampling, fitness standardization; Sec. 3.4.2).
- `search/train.py` -- the warm/crystallize training loop and saturation-penalty schedule (Sec. 3.4.1, Alg. 1).

**Two API surfaces coexist in this repo.** `examples/` demonstrates the cleaned-up, top-level public API
(`from oscillon import SoftNetworkSpec, ...`). The scripts under `experiments/` that actually produced the
paper's numbers instead import the lower-level `oscillon.ctln.topology.BlockSoftSpec` interface directly, which
is the one `src/oscillon/analysis/__init__.py` and `io/__init__.py` note has not yet been fully promoted into the
public package. Both are functionally equivalent for N=5, single-motif networks; if you're trying to exactly
reproduce a paper number, follow the imports in the relevant `experiments/*.py` script rather than `examples/`.

## Results

The paper evaluates SCTLN on 5-node, single-motif oscillatory targets (phase-shifted sinusoids, Sec. 3.2) along
three axes: reconstruction fidelity against a constant-mean baseline, recovered graph structure, and whether a
*hardened* (genuine CTLN) version of the trained network preserves the trained network's dynamics.

**4.1 - Oscillatory target.** From sparse asymmetric initialization, the search recovers non-canonical cyclic
topologies that fit phase-shifted sinusoidal targets through the linear readout (**Fig. 1**). At `z=2`, 49/50
runs oscillated with median normalized readout MSE 0.013 (IQR [0.011, 0.037]) against a constant-mean baseline
of 1. Because every unstructured target has a fixed reference period of `2π`, trained cycles only match it
through integer multiples: pooled over all three initialization scales, 108/150 runs realized `2×` the target
period, 36 realized `3×`, and 4 realized `1×`, with `2×` fits about 6x better than `3×`. A seeded-initialization
variant (Appendix A.6), which does not need to cross a bifurcation, reaches a mean readout MSE of
0.0028 ± 0.00044 at its own natural period -- about 4-7x better than the unstructured result.

**4.2 - Discovery from unstructured initialization.** Across 150 runs (`z ∈ {1,2,3}`, 50 seeds each), oscillation
emerged in 148/150 (0.99) and a Hamiltonian cycle in 138/150 (0.92); no run recovered the canonical n-cycle, and
the interior fixed point was unstable in every run.

**4.3 - Gate saturation and hardening.** Thresholding the soft gates (Eq. 5) yields a genuine CTLN to which the
existing graph rules apply directly -- but simulating the soft and hardened networks from the same initial
condition, the median trajectory divergence (0.727) is more than half the target variance, and this divergence
is uncorrelated with gate commitment (r = -0.019, **Fig. 5**). So the structural theory characterizes the graph
the method *discovers*, not the trained network's own dynamics -- those are separately certified via the
closed-form Jacobian on the trained weights (worked example in Appendix A.2.2).

**Ablations (Sec. 5).**

| Ablation | Result |
|---|---|
| Gradient descent (Adam + clipping, same objective) | 0/180 runs oscillated (Table 1 below) |
| Fixed acyclic-chain topology | 0/150 runs oscillated; median normalized MSE 0.876 |
| Fixed cyclic topology | All 137/150 runs that kept the cycle oscillated, but at median normalized MSE 0.396 (~30x worse than the unrestricted search), and at ~5x the target period |
| Random/untrained substrate + trained readout | 17-24/300 random digraphs and 2/150 soft inits oscillate by chance; even picking the most favorable (own-period) target, median normalized MSE ≈ 0.02, about 7x worse than the seeded result |

<details>
<summary>Table 1 — Adam/gradient-clipping baseline (Sec. 5.1), 20 seeds per learning rate</summary>

| Learning rate | Non-finite runs | Median final loss | Runs with drop > 0.02 | Emerged |
|---|---|---|---|---|
| 1e-6  | 1 | 1.0488 | 0 | 0 |
| 1e-5  | 1 | 1.0444 | 1 | 0 |
| 1e-4  | 1 | 1.0376 | 3 | 0 |
| 1e-3  | 0 | 1.0358 | 1 | 0 |
| 1e-2  | 0 | 1.0330 | 5 | 0 |
| 3e-2  | 0 | 1.0333 | 5 | 0 |
| 1e-1  | 3 | 1.0480 | 0 | 0 |
| 3e-1  | 6 | 1.0494 | 0 | 0 |
| 1     | 7 | 1.0494 | 0 | 0 |

Constant-mean loss is ≈1.049; the ES reaches a soft-network median of ≈0.013.
</details>

See the paper's Sections 4-6 for the full exposition, caveats, and discussion (relation to reservoir computing
and NEAT, limitations around N=5/single-motif scope, and the band-parameter `ε, δ` sensitivity that was not
explored).

## Reproducing paper results

| Paper result | Script | Command (from `experiments/`) | Output |
|---|---|---|---|
| Oscillatory target + discovery sweep (Sec. 4.1, 4.2, 4.3; Fig. 1, Fig. 5) | `n_cycle.py` | `python n_cycle.py` | `images/learned_graph_N5.png`, `images/scale_N5.png`, `images/commitment_hist.png`, `results/uniform_pop512.json` |
| Seeded-initialization run (Fig. 3, Fig. 6) | `n_cycle_cyclic.py` | `python n_cycle_cyclic.py` | `images/learned_graph_N5_cyclic.png`, `images/scale_N5_cyclic.png`, `images/commitment_hist_cyclic.png` |
| Seeded-initialization sweep (Appendix A.6) | `n_seeded_MSE.py` | `n_seeded_MSE.sh` (loops seeds) | `results/seeded_mse_runs.jsonl` |
| z=2 sub-sweep (Sec. 4.1 "49/50 at z=2") | `n_cyclic_MSE.py` | `n_cycle_MSE.sh` (loops seeds) | `results/mse_runs.jsonl` |
| Gradient baseline (Table 1, Sec. 5.1) | `gradient_baseline.py` | `python gradient_baseline.py` (or `gradient_baseline.sh`) | `results/grad_baseline.jsonl` |
| Fixed-topology ablation (Sec. 5.2, acyclic chain) | `topo_ablation_sweep.py` | `python topo_ablation_sweep.py --seeds 0-49 --zs 1.0,2.0,3.0` then `--merge` | `results_topo_abl_v2/topo_abl_v2.json` |
| Fixed-topology ablation (Sec. 5.2, cyclic mask) | `topo_ablation_sweep.py` | `MASK=cycle python topo_ablation_sweep.py --seeds 0-49 --zs 1.0,2.0,3.0` then `--merge` | `results_topo_abl_cycle_v2/topo_abl_v2.json` |
| Random substrate baseline (Sec. 5.3) | `random_substrate_baseline.py` | `python random_substrate_baseline.py` then `--summary` | `results_random_baseline/records.json` |
| Gate saturation / hardening divergence (Sec. 4.3) | `hardening_analysis.py` | `python hardening_analysis.py results/uniform_pop512.json` | stdout |
| Topology recovery from saved edge-commitment values | `recover_topology.py` | `python recover_topology.py <file>.npz [N]` | stdout |

`experiments/` also contains roughly 70 further scripts (`check_*.py`, `diagnose_*.py`, `compare_*.py`,
`verify_*.py`, `audit_*.py`, ...) used during development to sanity-check specific claims in the paper (NaN
handling, order-vs-cycle-cutoff ties, task fidelity, readout conditioning, etc.). These are not individually
documented here; they are kept for provenance and are generally single-purpose.

## Figures used in the paper

| Figure | Description | File | Produced by |
|---|---|---|---|
| 1 | (a) learned 5-node graph, (b) its activations, sparse unstructured init | `experiments/images/learned_graph_N5.png`, `experiments/images/scale_N5.png` | `n_cycle.py` |
| 2 | Hypercube geometry of the soft-topology relaxation (schematic) | — | Hand-built illustration, not generated by a script in this repo |
| 3 | Seeded 5-cycle: learned topology + sequential activations | `experiments/images/learned_graph_N5_cyclic.png`, `experiments/images/scale_N5_cyclic.png` | `n_cycle_cyclic.py` |
| 4 | Model schematic (soft topology -> saturation -> readout) | — | Hand-built illustration, not generated by a script in this repo |
| 5 | Edge-gate histogram, unstructured initialization | `experiments/images/commitment_hist.png` | `n_cycle.py` |
| 6 | Edge-gate histogram, seeded initialization | `experiments/images/commitment_hist_cyclic.png` | `n_cycle_cyclic.py` |

Figures 2 and 4 are schematic/illustrative and were not produced by any script in `experiments/`; if you have the
original source files for them, drop them under `experiments/images/` and update this table.

## Worked examples

Appendix A.2's by-hand stability derivations (canonical 5-cycle in A.2.1, the discovered cycle in A.2.2) are
symbolic and not scripted, but their numeric counterparts -- building `W`, finding the active-support fixed
point, and checking the sign of the Jacobian's eigenvalues -- are exactly what `topology_analysis.py`'s
`analyze_interior_fixed_point` and `recover_topology.py` do on saved runs.

## Provided results

- `experiments/results/uniform_pop512.json` -- the authoritative 150-run unstructured-initialization sweep
  behind Sections 4.1-4.3 (one record per seed × z_std, including `emerged`, `hamiltonian_cycle`, `hard_mse`,
  `soft_mse`, `frac_committed`, etc.).
- `experiments/results_topo_abl_v2/` and `experiments/results_topo_abl_cycle_v2/` -- per-seed records plus a
  merged `topo_abl_v2.json` summary for the two fixed-topology ablations (Sec. 5.2). These are the current,
  bug-fixed versions; see Known caveats.
- `experiments/results_random_baseline/records.json` -- the untrained-substrate baseline (Sec. 5.3).
- `experiments/results/grad_baseline.jsonl`, `experiments/results/mse_runs.jsonl`,
  `experiments/results/seeded_mse_runs.jsonl` -- gradient baseline and seeded/z=2 sub-sweep logs feeding Table 1
  and the Sec. 4.1 per-z statistics.
- Trained parameter checkpoints (`results*/params_seed*.npy`, `results/grad_params_seed*.npy`) are included for
  most runs, unlike `SCTLN-old`'s supplement, which omitted raw checkpoints for size reasons.
- `experiments/results_before_bug_fix/` and `experiments/hyperparameters_before_bug_fix/` -- superseded runs,
  kept only for provenance; do not use these to reproduce the numbers in the paper.

## Known caveats

- **Soft vs. hardened dynamics differ substantially, by design of the experiment, not a bug** (Sec. 4.3): the
  median divergence between soft and hardened trajectories is 0.727 (more than half the target variance) and is
  uncorrelated with gate commitment. This is the central caveat of the paper, not an artifact of this codebase.
- **`topo_ablation_sweep.py` ("v2") supersedes `soft_top_ablation.py`.** The original sweep's `z_std` loop did
  not actually vary the initialization (see the docstring at the top of `topo_ablation_sweep.py`), and its
  adjacency check read raw (masked) logits instead of the simulated weights. `results_topo_abl_v2/` and
  `results_topo_abl_cycle_v2/` are the corrected results; `results_before_bug_fix/` and `soft_top_ablation.py`
  are kept only for provenance.
- **Two runs are conservatively excluded from the 148/150 emergence count** (Sec. 4.2): seed 31 at `z=3` and
  seed 46 at `z=2` oscillate on a 3-neuron subset that excludes neuron 0, and the emergence criterion reads
  period off neuron 0 specifically. Reading it off the most active neuron instead would give 150/150.
- **`experiments/results/seeded_mse_runs.jsonl` as committed reflects `n_seeded_MSE.sh`'s `{1..10}` seed loop**,
  not the full 30-seed sweep reported in Appendix A.6; re-run with a wider range to reproduce the exact
  paper statistics.
- **19/180 gradient-baseline runs are non-finite** (Table 1) -- 16 at learning rates >= 0.1 where Adam diverges,
  3 at <= 1e-4 which is undiagnosed (suspected near-degenerate readout fit); this is reported as-is in the paper,
  not a bug to fix here.
- The package's public top-level API (`examples/`) and the internal API the paper's experiments actually use
  (`oscillon.ctln.topology.BlockSoftSpec`, imported directly in `experiments/*.py`) have diverged; see "Package
  overview" above.
- Badges and `pyproject.toml` URLs point at `github.com/lburtle/oscillon`, while the paper's title page links to
  `github.com/lburtle/SCTLN`. These have not been reconciled; check which is the live repository before relying
  on either link.
- All experiments are `N=5`, single-motif, with `ε=0.1, δ=0.5` fixed throughout (Sec. 6.3); the band parameters
  were not swept.

## Testing / docs

```bash
nox -s tests   # pytest over src/oscillon
nox -s lint    # pre-commit hooks
nox -s docs    # build the Sphinx docs (which include this README)
```

## Citation

No arXiv entry exists yet. Until one is posted, cite the repository directly:

```bibtex
@misc{burtle2026sctln,
  title  = {{SCTLNs}: Learning Graph Structure and Dynamics in Combinatorial Threshold-Linear Networks via Evolution Strategies},
  author = {Burtle, Landon},
  year   = {2026},
  howpublished = {\url{https://github.com/lburtle/SCTLN}},
  note   = {Code repository; no preprint posted}
}
```

## License

BSD-3-Clause. See `LICENSE`.
