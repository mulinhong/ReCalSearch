# Reproduction notes

This public source-and-evidence release accompanies the Information Sciences (INS) version of ReCalSearch. The definitive coverage table is [Public reproduction scope](REPRODUCTION_SCOPE.md). The README records the INS training profile and explicit command-line settings.

## Self-contained statistical replay

The supported CPU-only command is:

```bash
python -m pip install 'numpy>=1.24,<3'
python analysis/paired_bootstrap.py --replicates 3000 --seed 20261104
```

With the included `derived_ranks/`, it reproduces six-language paired TEST intervals for Nomic direct retrieval vs ReCalSearch. Source file manifests and `SHA256SUMS` provide byte-level integrity checks.

## Frozen experiment results

- Four-source ablation: `experiments/reviewer_revision_results/hn_source_ablation/final_protocol/`.
- 2×2 Nomic↔Jina verifier-only crossover: `experiments/reviewer_revision_results/hn_source_ablation/crossover/r1_1_final_statistics_v1/r1_1_crossover_statistics.json` (10,000 resamples, frozen 100,529 TEST queries; 76,274 shared-hit).
- CodeRankLLM vs ReCalSearch: `experiments/coderankllm_frozen_results/recal_vs_coderank_paired_bootstrap.json` (10,000 paired resamples).
- Multi-seed VALID: `statistics/`.

The per-query rank sources for the two 10,000-replicate studies are NOT bundled. Their summary numbers must not be described as newly independently re-executed from this ZIP; only the Nomic-vs-ReCalSearch bootstrap is replayable as distributed.

INS Section 4.2.3 specifies Qwen2.5-Coder-7B-Instruct with attention-only LoRA rank 8/alpha 16, dropout 0.05, one epoch, learning rate 1e-4, 3% warmup, effective batch 16, and maximum length 1,024. The main seed is 42, and the four-source/crossover controls use seeds 13, 42, and 87. Use the explicit README command to override the archived generic trainer defaults. The frozen four-source training manifest records the same hyperparameter profile for its controlled runs.

INS also reports CodeRankLLM+RRF, fused crossover, and frozen-threshold routing. Their dedicated result artifacts and complete replay inputs still need to be supplied for repository-based recomputation. The source inventory in REPRODUCTION_SCOPE.md maps these additions to the currently available materials.

VALID seed variation, TEST query bootstrap, and hierarchical bootstrap over seeds and queries have distinct sampling units. CoSQA lambda=5 is a reported sensitivity point. Runtime observations use the measurement scopes specified in INS Section 4.2.3 and Table 4. Offline fixed-budget latency and frozen-threshold cached-score quality come from separate experiments.

No GPU inference, retraining, or full TEST evaluation is necessary for the release audit.

## Environment

For installable dependency profiles and recorded Work1 versions, see [ENVIRONMENT.md](ENVIRONMENT.md). `requirements.txt` is a proposed portable training profile, not a byte-accurate frozen historical lock.
