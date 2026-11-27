# ReCalSearch — Retriever-Calibrated Code LLM Verification for Cost-Aware Neural Code Search

This public repository accompanies the **Information Sciences (INS)** manuscript *ReCalSearch: Retriever-Calibrated Code LLM Verification for Cost-Aware Neural Code Search*. This README follows the author-supplied `ReCalSearch_INS_Manuscript.pdf`, with the version fingerprint recorded in `RELEASE_INFO.json`. It provides implementation sources, experiment scripts, frozen statistical summaries, and six-language paired Nomic/ReCalSearch rank arrays.

The bundled Nomic/ReCalSearch arrays and CPU bootstrap script support statistical replay of the paired top-100 reconstruction used for the Nomic contrast in INS Table 1. Full training and inference require externally prepared CodeSearchNet/CoSQA data, model weights or adapters, candidate pools, upstream dependencies, and path configuration. The coverage table below maps the INS results to the materials currently distributed. See [Reproduction scope](docs/REPRODUCTION_SCOPE.md) for the detailed inventory.

## Start here

| Directory | Contents |
|---|---|
| `code/` | Main Qwen verifier training/evaluation, Nomic retrieval, UniXcoder control and runtime benchmark entry points (original source bytes) |
| `code_original_full/` | Selected **paper-related** original Work1 helper, negative-mining, dataset-building, cross-retriever and evaluation scripts |
| `experiments/reviewer_revision/` | Reviewer revision scripts, including the frozen Nomic↔Jina crossover statistics entry point |
| `experiments/reviewer_revision_results/` | Frozen manifest, four-source ablation, crossover and training protocols/results |
| `experiments/coderankllm_frozen_results/` | Frozen ReCalSearch-versus-CodeRankLLM comparison statistics |
| `baselines/coderankllm_integration/` | ReCalSearch wrappers around an **external** upstream listwise-reranking implementation |
| `analysis/`, `derived_ranks/` | CPU-only paired bootstrap and six-language Nomic/ReCalSearch frozen rank arrays |
| `statistics/` | Validation and bootstrap table inputs |
| `results/` | Numerical paper summary (not original raw inference traces for all experiments) |
| `metadata/` | A *current* environment snapshot, not a precise lock of all historical runs |

## INS configuration and training entry point

The following settings come from INS Section 4.2.3. The archived [four-source training manifest](experiments/reviewer_revision_results/hn_source_ablation/final_protocol/r1_1_12run_training_manifest.json) also records this hyperparameter profile for the controlled experiments.

| Setting | INS value |
|---|---|
| Base verifier | Qwen2.5-Coder-7B-Instruct, pointwise Yes/No completion |
| LoRA | `r=8`, `alpha=16`, dropout `0.05`, attention modules `q_proj k_proj v_proj o_proj` |
| Main training data | 30,000 Nomic-mined groups, 5,000 per language, two positive copies and seven negatives per group, 270,000 instances |
| Training | One epoch, main seed 42, AdamW, learning rate `1e-4`, linear decay, warmup ratio `0.03` |
| Batch and precision | Effective batch 16, maximum length 1,024 tokens, FP16 base model and FP32 trainable LoRA parameters |
| Controlled studies | Four negative sources and Nomic/Jina crossover use matched training settings with seeds 13, 42, 87 |
| Main evaluation | Dense pool 100, verify top 15, query-local z-score fusion with `lambda=1`, selected on VALID |

The archived generic `code/train_qwen_verifier.py` defaults include `r=16`, `alpha=32`, learning rate `2e-4`, length 1,536, and additional MLP target modules. Pass the INS settings explicitly when using this entry point. After preparing the original-format JSONL training instances and obtaining the base model, run on a configured single-GPU Linux environment with these paths replaced by your own.

```bash
python code/train_qwen_verifier.py \
  --train-file /path/to/combined_nomic_hn7_30k.jsonl \
  --model-name-or-path /path/to/Qwen2.5-Coder-7B-Instruct \
  --output-dir /path/to/ins_nomic_seed42 \
  --epochs 1 --seed 42 --batch-size 1 --gradient-accumulation-steps 16 \
  --lr 1e-4 --warmup-ratio 0.03 --optim adamw_torch --max-length 1024 \
  --dtype float16 --trainable-dtype float32 \
  --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
  --target-modules q_proj k_proj v_proj o_proj --gradient-checkpointing
```

Training-file construction scripts are listed in [SOURCE_COVERAGE.md](docs/SOURCE_COVERAGE.md). Recreating a specific historical run also requires its training inputs, checkpoint provenance, and compatible environment.

## INS results and distributed reproduction coverage

These values are reported in the supplied INS manuscript. Archived summaries and supplied rank arrays provide the following coverage.

| INS experiment | Reported result | Materials and supported use |
|---|---|---|
| Table 1, Nomic versus ReCalSearch | Macro MRR 59.68% to 62.45%, paired delta +2.7705 pp, 95% CI [2.6043, 2.9280] | Twelve paired rank arrays and CPU bootstrap, 3,000 replicates, seed 20261104 |
| Table 1, CodeRankLLM | ReCalSearch leads by +2.45 pp, 95% CI [2.25, 2.64] | Integration wrappers and frozen 10,000-replicate summary, full aligned CodeRankLLM ranks required for independent recomputation |
| Table 1, CodeRankLLM + RRF | ReCalSearch leads by +2.12 pp, 95% CI [1.97, 2.28] | Manuscript result, equal-weight RRF with `k=60`, original Nomic order resolves ties, dedicated RRF outputs and bootstrap artifacts still required |
| Table 2, four-source negatives | Random 60.63±0.10, BM25 60.00±0.19, Jina 62.49±0.07, Nomic 62.50±0.03 macro MRR | Frozen protocols, three-seed summaries, and 10,000-replicate hierarchical-bootstrap summaries, per-query inputs required for replay |
| Table 2, verifier-only crossover | Full-query interaction +1.93 pp [1.68, 2.15], shared-hit +2.75 pp [2.44, 3.02] | Statistical entry point and frozen 10,000-resample summary, complete per-query crossover inputs required for replay |
| Table 2, fused crossover | Interaction +0.32 pp [0.19, 0.44] | Manuscript result, dedicated fused-crossover ranks and hierarchical-bootstrap artifacts still required |
| Table 3, multilingual training | Matched-budget and larger-budget comparisons | Training/evaluation scripts and archived VALID summaries, external training data and checkpoints required |
| Table 4, margin routing | Macro AUROC 0.857, frozen thresholds retain 91.82% of the gain at 60.66% TEST calls | Analysis and runtime source entry points, INS threshold table, cached scores, and replay outputs still required |
| Table 4, runtime | Offline fixed-budget routing at 60% reduces verifier-stage latency by 41.55% | Runtime script, original timing inputs and hardware environment required |
| Table 5, CoSQA transfer | Nomic 59.10%, transferred `lambda=1` 51.52%, sensitivity point `lambda=5` 58.46% MRR | Manuscript results, external CoSQA data and run-specific artifacts required |

The paired top-100 reconstruction yields macro MRR 59.6499% and 62.4204% for Nomic and ReCalSearch. INS Table 1 retains the original aggregate values 59.68% and 62.45% alongside the reconstructed paired intervals. The CPU command below reproduces the reconstruction and its intervals. Keep the aggregate and reconstructed values labelled by their respective source.

The INS timing experiment covers prompt construction, tokenization, and verifier forward passes over cached dense pools for 6,000 queries on an RTX 4090 24 GB, FP16, batch size 4. Full top-15 verification takes 0.553 s/query and offline 60% routing takes 0.323 s/query. Frozen-threshold TEST quality comes from a separate cached-score replay. The paper reports the historical top-100 CodeRankLLM timing separately at 3.307 s/query with vLLM 0.28.0 and BF16.

## Environment installation (added release metadata)

- [`requirements.txt`](requirements.txt): proposed portable training/inference dependencies; install compatible PyTorch separately first.
- [`requirements-work1-snapshot.txt`](requirements-work1-snapshot.txt): **recorded current Work1** non-Torch versions (not historical-run pins).
- [`environment.yml`](environment.yml): minimal Python 3.10 Conda base (no CUDA pin).
- [`requirements-bootstrap.txt`](requirements-bootstrap.txt): CPU-only statistics.
- [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md): installation steps, GPU and CodeRankLLM separation, known limits.
- [`tools/check_environment.py`](tools/check_environment.py) and [`tools/export_environment_summary.py`](tools/export_environment_summary.py): safe local environment inspection, no model execution.

## CPU statistical reproduction

Install NumPy in an isolated environment, then run from repository root:

```bash
python -m pip install 'numpy>=1.24,<3'
python analysis/paired_bootstrap.py --replicates 3000 --seed 20261104
```

The reference macro delta is +2.7705 pp [2.6043, 2.9280], and the micro delta is +2.8733 pp [2.7713, 2.9767]. The script assigns zero reciprocal rank to targets outside the top 100. Complete runs of the other experiments require their corresponding per-query inputs, model checkpoints, and environment. The original scripts frequently use absolute AutoDL paths, so configure paths for your machine and keep generated outputs outside this tracked release.

## Evidence and source completeness

Read [`docs/SOURCE_COVERAGE.md`](docs/SOURCE_COVERAGE.md), [`docs/REPRO_NOTES.md`](docs/REPRO_NOTES.md) and [`docs/RELEASE_VERIFICATION.md`](docs/RELEASE_VERIFICATION.md). `SHA256SUMS` hashes all files except itself.

The full AutoDL collection also contained experimental Work2 integration, Safe-Swap and other exploratory scripts unrelated to this manuscript, plus a malformed historical CoSQA training script. These were **not** placed in this curated GitHub release; the author retains the original source-collection ZIP separately. Unmodified included historical source files can be compared with that original.

## Third-party rights and publication

The CodeRankLLM integration invokes upstream code from a **separate dependency checkout**; upstream model weights and code are not included here. The repository contains **no LICENSE file**. Reuse and redistribution must account for the relevant authorship, third-party license terms, and data permissions.

The repository is publicly available at [github.com/mulinhong/ReCalSearch](https://github.com/mulinhong/ReCalSearch). See [repository access and updates](docs/GITHUB_UPLOAD.md).
