# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Reorganized `src/sctln` into subpackages: `ctln` (weight construction,
  simulation, dynamics, readout), `search` (OpenAI-ES optimizer, fitness,
  training loop), plus placeholder `analysis` and `io` subpackages for
  future fixed-point/oscillation-metric and config/result-serialization
  code. Added an optional `sctln` CLI entry point (`sctln.cli:main`).
- Moved the accumulated research scripts, sweep logs, and result dumps
  from `examples/` into `experiments/` (paper-specific, not packaged).
  Replaced `examples/` with a couple of short, runnable scripts that
  import `sctln` and demonstrate basic usage.
- Renamed the package from `oscillon` to `sctln` and dropped the package
  deployment scaffolding (pyproject.toml, uv.lock, docs/, tests/, .github/,
  noxfile.py); this repo is a plain code supplement, not an installable
  package.

## [0.1.0] - Unreleased

- Initial CTLN model: soft/block topology specs, forward-Euler dynamics
  simulation, closed-form readout fitting, and OpenAI-ES-based topology
  search.
