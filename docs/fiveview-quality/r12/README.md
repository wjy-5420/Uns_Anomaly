# R12 Real-IAD preparation

R12 prepares reviewable mask placement jobs for one target camera per Real-IAD capture. Every job references five original normal images. The four non-target views are passthrough inputs. A single annotated view is evidence for candidate selection. Physical visibility remains `UNVERIFIED_SINGLE_VIEW_CANDIDATE`.

## Reproduction

Run from the R12 worktree with the project CPU environment.

```bash
cd ~/Uns_Anomaly/outputs/r12-integration-worktree
r12_python=~/Uns_Anomaly/.venv/bin/python
r12_dataset=~/MV/dataset
r12_research=~/Uns_Anomaly/outputs/gpt-surface-research
r12_output=~/Uns_Anomaly/outputs/r12-reproduction
r12_common=(--dataset "$r12_dataset" --research-root "$r12_research" --output "$r12_output")

"$r12_python" -m fiveview.r12 audit "${r12_common[@]}"
"$r12_python" -m fiveview.r12 run "${r12_common[@]}" --target-per-class 50
"$r12_python" -m fiveview.r12 validate "${r12_common[@]}" --resume
for r12_target in 100 200 300; do
  "$r12_python" -m fiveview.r12 plan "${r12_common[@]}" --resume --dry-run --target-per-class "$r12_target"
done
"$r12_python" -m unittest discover -s tests -q
git diff --check
```

Use `inventory` for the five-view normal capture index and the R10 source reconciliation. `run`, `balance` and `fill` use the same cumulative preparation path. `augment` uses that path with the configured bounded recipes enabled. `export` and `report` revalidate and publish the jobs and CSVs without filling shortages. `audit` also validates the archived augmentation library and rechecks the saved R11 Diffusion outputs. While the original R12-D2 process writes its output, the integrated pipeline accepts D1 and records D2 as an incomplete snapshot. It imports D2 only after both legacy CSVs exist. Separate output folders allow controlled comparisons. Use `--carry-manifest` with a previously prepared JSONL to revalidate and reuse its jobs where a new output still has quota.

Use `--resume` in an existing output. Job masks and checkpoints are written via atomic replacement and protected by a directory lock. Existing valid IDs survive a higher target, a narrower reporting scope and a process restart. If an input is missing or a hash fails, the job is excluded from the validated set and recorded in the validation evidence. A staged PNG without a corresponding checkpoint is unregistered.

## Selection and validation

The primary quota is per category. The planner prioritizes unused source hashes and unused normal capture IDs. Within a reuse tier it prioritizes A, B and C and gives preference to less represented defect types and cameras. Seed 42 orders candidates reproducibly. Changing the seed alone does not create a new job ID. A candidate from the R10 library starts at the actual observed coordinates. The bounded local search can translate the intact mask by up to 64 pixels if the original placement does not fit on the sampled normal images. The exact offset is in the manifest. The allowed shape variants are two small translations, scales 0.9 and 1.1 for HS/ZW/QS, and ±10° rotation for HS. All variants preserve 75–125% of source area, and the implementation rejects clipping detected in image or crop coordinates.

The approximate foreground check uses Lab border color distance, morphological closing and erosion. It gates the entire mask and may reject valid low-contrast regions or bridge small holes. A pass means the approximation and input contract passed. True product segmentation, physical occlusion and material plausibility still require separate evidence.

A is an existing single-positive-view hotspot or a measured R10 location near that hotspot. B is a sparse single-positive capture at the observed position. C is a general NG location. The monoview labels register evidence provenance, including for toy and zipper.

Default limits for new jobs are three uses per source mask hash, one per normal capture and one per target image hash. Legacy jobs may exceed a new cap and remain in the totals. `--max-source-reuse`, `--max-normal-reuse`, `--max-target-reuse`, `--max-augmentations`, `--max-attempts` per source variant, `--max-placement-offset`, `--max-type-fraction` and `--max-view-fraction` control subsequent additions. `--categories` scopes work and reporting. Tier forecasts are capacity upper bounds based on source shape dimensions and available capture slots before foreground, split, Latent and per-type/view feasibility checks. They are useful for identifying guaranteed shortfalls.

## Split and outputs

The default is `UNFILTERED_EXPLORATORY`. For an externally verified official split, `--split-manifest` accepts a JSON object with `authority: OFFICIAL_REAL_IAD`, a `provenance` reference and an `images` mapping of dataset-relative JPG paths to `train`, `validation` or `test`. Supply all splits from the verified source. The code checks that the NG image paired with the mask and all five normal source images are Train. It conservatively flags serial reuse across splits. Serial and capture IDs are distinct from the unknown physical product ID. The local filename-resolution split has notebook provenance and is kept outside this interface. R12 exports preparation jobs and leaves training approval blocked pending generation and output verification.

The output includes `job_manifest.jsonl`, the guidance `masks/`, per-class balances and diversity, type/view/evidence distributions, validation failures, split validation, planning CSVs, execution receipts, and an image review at `contact_sheets/index.html`. The review shows item, target view, defect type, evidence, source mask path, capture and job IDs, original normal image and mask overlays.
