# Public reproduction scope

This inventory follows the Information Sciences (INS) manuscript *ReCalSearch: Retriever-Calibrated Code LLM Verification for Cost-Aware Neural Code Search* supplied by the author. `RELEASE_INFO.json` records its filename and SHA256 fingerprint. The repository is publicly accessible at https://github.com/mulinhong/ReCalSearch.

## Shared availability statement

The public release provides implementation sources, training and evaluation scripts, frozen statistical summaries, paired Nomic/ReCalSearch rank arrays for six languages, and bootstrap analysis scripts, corresponding to the material categories listed in the INS Data availability statement. The arrays and CPU script support replay of the top-100 Nomic/ReCalSearch reconstruction and paired confidence intervals in INS Table 1. Full training and inference require external CodeSearchNet/CoSQA datasets, model weights or adapters, upstream dependencies, candidate pools, experiment-specific inputs, and path configuration.

## Coverage of the distributed materials

| Experiment or material | Included | Reproduction supported by the repository alone |
|---|---|---|
| Nomic Direct versus ReCalSearch paired statistical comparison | Twelve rank arrays covering six languages, paired bootstrap implementation, and reference summaries | CPU statistical replay with Python and NumPy, using 3,000 replicates and seed 20261104 |
| Three-seed VALID study | Validation seed summaries and table inputs | Inspection of archived summaries; model training requires external inputs and checkpoints |
| Four-source negative-mining study | Construction and experiment scripts, frozen protocols and summaries | Inspection of archived protocols and results; complete training/inference requires external inputs and checkpoints |
| Nomic/Jina verifier-only crossover | Statistical entry point and frozen 10,000-resample summary | Summary inspection; the complete per-query inputs for independent recomputation are not bundled |
| ReCalSearch versus CodeRankLLM | Integration wrappers, statistical scripts, and frozen 10,000-resample summary | Summary inspection; per-query reranking outputs and upstream runtime are separate dependencies |
| ReCalSearch versus CodeRankLLM+RRF, INS Table 1 | Manuscript reports +2.12 pp macro MRR [1.97, 2.28], with equal-weight RRF and k=60 | Dedicated RRF implementation/results and aligned rank/bootstrap artifacts remain to be supplied |
| Fused Nomic/Jina crossover, INS Table 2 | Manuscript reports +0.32 pp interaction [0.19, 0.44] | Dedicated fused-crossover result artifacts, full per-query inputs, and hierarchical-bootstrap replay inputs remain to be supplied |
| Margin routing and frozen thresholds, INS Table 4 | General calibration/routing analysis scripts and verifier runtime script | INS threshold table, cached scores, and full-test threshold-replay artifacts remain to be supplied |
| Runtime benchmark, INS Table 4 | `code/benchmark_verifier_runtime.py` | Requires the original 6,000-query timing inputs, cached pools, verifier checkpoint, and compatible GPU/runtime |
| CoSQA transfer, INS Table 5 | Historical evaluation sources; results reported in the supplied manuscript | Requires external CoSQA data, checkpoint, and experiment-specific evaluation inputs |
| Full retrieval, verifier training, and inference | Implementation and experiment scripts | Requires the original data, checkpoint/model versions, candidate pools or caches, dependencies, and path configuration |

The repository does not distribute raw CodeSearchNet/CoSQA datasets, model weights or adapters, all ranking caches and candidate pools, or the upstream CodeRankLLM runtime. Installation profiles, current observed versions, and the separate CodeRankLLM environment are documented in [ENVIRONMENT.md](ENVIRONMENT.md). The environment metadata describes a collected environment snapshot; it does not lock every historical experiment environment. The portable GPU profile is an installation starting point and does not add the external experiment inputs omitted from this release.

## Statistical provenance

INS Table 1 retains the original main-paper aggregate macro MRR of 59.68% and 62.45%. The paired top-100 reconstruction in `statistics/macro_micro_paired_ci.csv` gives 59.6499% and 62.4204%, delta +2.7705 pp [2.6043, 2.9280]. Its micro delta is +2.8733 pp [2.7713, 2.9767]. `analysis/paired_bootstrap.py` uses 3,000 replicates and seed 20261104, with zero reciprocal rank for targets outside the top 100.

The direct CodeRankLLM comparison uses aligned full ranks and 10,000 paired replicates. INS describes 10,000 hierarchical replicates for the four-source and fused-crossover contrasts across seeds 13, 42, and 87. The archived verifier-only crossover has its own 10,000-resample summary. Preserve each experiment's rank source, sampling unit, and label when reporting results.

The frozen-threshold routing result of 60.66% TEST calls and 91.82% retained gain comes from cached-score replay. The 41.55% verifier-stage latency reduction comes from the separate offline 60% fixed-budget timing experiment over 6,000 queries. The manuscript and submission files are maintained separately from this code repository.

## INS training profile and historical defaults

INS Section 4.2.3 specifies attention-only LoRA rank 8/alpha 16 on `q_proj`, `k_proj`, `v_proj`, and `o_proj`, dropout 0.05, one epoch, 30,000 training groups and 270,000 instances, main seed 42, AdamW learning rate 1e-4, linear decay with 3% warmup, effective batch 16, and a 1,024-token limit. The four-source and crossover controls use matched settings at seeds 13, 42, and 87. These hyperparameters also appear in the archived four-source training manifest.

The generic trainer retains historical defaults that differ from this profile. The explicit command in the README sets the INS parameters. Matching a historical checkpoint and its reported numerical results requires the corresponding original inputs, checkpoint provenance, and environment records.
