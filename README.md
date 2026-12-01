# SCTLN

Code and results accompanying:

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

```bash
pip install jax jaxlib numpy networkx matplotlib torch
export PYTHONPATH=$PYTHONPATH:$(pwd)/src
```

Requires Python >= 3.10. Everything below (scripts in `experiments/`) runs against the code in `src/sctln/`
via that `PYTHONPATH`, the same way `SCTLN-old` worked -- nothing here needs to be `pip install`-ed as a package.

Training was run on UVA Rivanna CPU nodes (8 cores, 16 GB). With the hyperparameters in Appendix A.4
(`P = 512` candidates, 9,000 topology-search + 5,000 refinement generations, ~7.2M rollouts per run), a full
150-seed sweep (Sections 4.1-4.3) takes roughly 9 hours.

## Repository structure

```
.
├── experiments/                   
│   ├── n_cycle.py                   
│   ├── n_cycle_cyclic.py            
│   ├── n_cyclic_MSE.py / .sh        
│   ├── n_seeded_MSE.py / .sh        
│   ├── gradient_baseline.py / .sh   
│   ├── topo_ablation_sweep.py      
│   ├── soft_top_ablation.py         
│   ├── random_substrate_baseline.py 
│   ├── hardening_analysis.py        
│   ├── recover_topology.py          
│   ├── topology_analysis.py         
│   ├── ...                          
│   ├── images/                      
│   │   └── phase_portraits/           
│   ├── hyperparameters/            
│   ├── hyperparameters_before_bug_fix/  
│   ├── results/                     
│   ├── results_topo_abl_v2/         
│   ├── results_topo_abl_cycle_v2/   
│   ├── results_random_baseline/     
│   ├── results_before_bug_fix/      
│   └── *.out / *.err               
├── examples/                      
│   ├── basic_simulation.py          
│   └── evolve_topology.py           
└── src/sctln/                     
    ├── ctln/                         
    └── search/                       
```

## Code overview

- `src/sctln/ctln/topology.py` -- soft-gate parameterization (`BlockSoftSpec`, Eq. 3-4), hardening (Eq. 5),
  and the asymmetric-logit initializations used in the sweeps.
- `src/sctln/ctln/dynamics.py` -- forward-Euler simulation of the threshold-linear ODE (Eq. 1-2).
- `src/sctln/ctln/graph.py` -- graph construction/visualization (`plot_network_graph`, used for Fig. 1a and
  Fig. 3).
- `src/sctln/ctln/readout.py` -- closed-form ridge-regression readout (Sec. 3.1).
- `src/sctln/search/es.py` -- OpenAI-ES optimizer (antithetic sampling, fitness standardization; Sec. 3.4.2).
- `src/sctln/search/train.py` -- the warm/crystallize training loop and saturation-penalty schedule
  (Sec. 3.4.1, Alg. 1).

Note that `examples/` imports a newer, cleaned-up top-level interface (`from sctln import SoftNetworkSpec,
...`) that didn't exist when the paper's runs were produced. The `experiments/*.py` scripts that actually
generated the paper's numbers instead import `sctln.ctln.topology.BlockSoftSpec` directly -- if you're trying
to exactly reproduce a paper number, follow the imports in the relevant `experiments/*.py` script, not
`examples/`.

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

## Citation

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
