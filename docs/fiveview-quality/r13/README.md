# R13 CPU Worker

The Worker reads the R12 `r12.job.v1` JSONL manifest and generates one target view per job. It preserves the other four source images by reference and byte SHA-256 by default. The published target is lossless RGB PNG. The local result remains `QUALITY_REVIEW_REQUIRED` and keeps its R12 visibility and partition evidence. Training approval is blocked.

## Local commands

Run from the R13 worktree with the existing Python 3.12 CPU environment and model tree.

```bash
cd ~/Uns_Anomaly/outputs/r13-worker-worktree
r13_python=~/Uns_Anomaly/.venv/bin/python
r13_root=~/Uns_Anomaly/outputs
r13_common=(--manifest "$r13_root/r12-archive-first/job_manifest.jsonl" --dataset ~/MV/dataset)

"$r13_python" -m fiveview.r13 diagnose --output "$r13_root/r13-diagnostics"
"$r13_python" -m fiveview.r13 validate "${r13_common[@]}" --output "$r13_root/r13-input-audit"
"$r13_python" -m fiveview.r13 plan "${r13_common[@]}" --per-class 5 --output "$r13_root/r13-production"
"$r13_python" -m fiveview.r13 run "${r13_common[@]}" --per-class 5 --threads 4 \
  --output "$r13_root/r13-production" --yield-after 5
"$r13_python" -m fiveview.r13 run "${r13_common[@]}" --per-class 5 --threads 4 \
  --output "$r13_root/r13-production" --resume
"$r13_python" -m fiveview.r13 audit "${r13_common[@]}" --output "$r13_root/r13-production"
"$r13_python" -m fiveview.r13 stats --output "$r13_root/r13-production"
```

Use `--job-id` one or more times for an explicit job list. The plan records a deterministic category round-robin and favors diverse capture IDs, sources, defect types and views. The first class-balanced production run publishes its complete initial selection before inference. Terminal failures are retained in state and events. A replacement, when enabled, is selected within the same class and linked to the failed job in the plan. `--yield-after` supports a smoke run against the production plan. Repeat an existing plan with `--resume`. A change to generation seed, prompt policy, model bytes, crop, or relevant execution configuration resolves to a new generation ID. Existing committed files retain their IDs.

```bash
"$r13_python" scripts/r13_experiments.py benchmark "${r13_common[@]}" \
  --selection "$r13_root/r13-production/selection.json" --output "$r13_root/r13-benchmark" \
  --condition resident-1 --condition resident-2 --condition resident-4
"$r13_python" scripts/r13_experiments.py recovery "${r13_common[@]}" \
  --selection "$r13_root/r13-production/selection.json" --output "$r13_root/r13-recovery"
"$r13_python" scripts/r13_experiments.py storage --dataset ~/MV/dataset \
  --production "$r13_root/r13-production" --output "$r13_root/r13-storage-smoke"
```

The benchmark uses separate CPU processes and sets PyTorch, OpenMP, MKL and OpenBLAS thread settings before each launch. Its first job warms the model. The measured two jobs and seeds are identical across conditions. Production counts come from the production directory. The recovery experiment targets only subprocesses it starts in a dedicated output directory.

## Configuration and evidence

`configs/r13-worker.toml` records local paths, thread count, minimum memory and disk thresholds, and storage mode. The initial 1,400 MiB available-RAM guard and 1 GiB free-disk guard reserve space for the operating system and the next task. The event log samples process RSS, high-water RSS, system and process swap, available memory, CPU time, and disk availability every 15 seconds while inference runs and at job boundaries. Garbage collection of young objects and glibc heap trimming return eligible pages between jobs. A configuration or budget change takes effect on a new frozen run. The CLI locks the output and takes an additional user-local host lock for inference.

R12 fixes CPU FP32 compute, crop 256, model size 128, 8 steps, edit fraction 0.5 and one attention-refinement iteration. The checkpoint variant is fp16 on disk and loads as FP32. Four denoising steps are active. The last active step invokes CLIP image loss, so the Worker loads the local CLIP model. Upstream attention optimization and image loss need gradients. The Worker preserves upstream gradient scopes and restores UNet processors after inference. Text encoder, UNet and VAE remain resident across ordinary jobs. A new seeded generator, attention controller and job-specific prompt are created per edit.

`configs/r13-prompts.toml` distinguishes official label meaning from the rendered prompt. R11 scratch, stain and provisional damage prompts are preserved for HS, ZW and QS. The remaining prompt mappings keep their existing preview or provisional status. The official QS label is missing parts. The R11 word “damage” remains a provisional rendering choice for QS. [Real-IAD data organization and defect codes](https://realiad4ad.github.io/Real-IAD/)

Each generation has a directory under `jobs/`, per-job state under `state/` and events in `events.jsonl`. Generation results record all five original paths and digests, model hashes, configuration and timings. Staging is written and verified in the same filesystem before atomic rename. Recovery rechecks bytes and pixels before reusing a committed directory, even if state still says RUNNING. Damaged or unfinished artifacts move to quarantine. The `reports/` directory contains the generation manifest, summaries and HTML image review.
