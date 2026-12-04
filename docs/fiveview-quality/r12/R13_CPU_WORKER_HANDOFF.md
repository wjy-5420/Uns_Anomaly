# R13 CPU Worker input

Read one JSON object per line in `job_manifest.jsonl`. The schema identifier is `r12.job.v1`. Use `job_id` as the idempotency key and preserve it with the result. Accept an explicitly supported schema and `PLACEMENT_PRECHECK_PASSED`. Experimental execution must retain `UNFILTERED_EXPLORATORY` where present. Dataset inclusion requires a separately verified split and generated-image checks.

| Field | Worker interpretation |
|---|---|
| `category`, `defect_type`, `target_view` | Product class, observed defect code, and the only view to edit |
| `normal_capture_id`, `normal_physical_product_id` | Real-IAD capture key and nullable physical identity |
| `normal_images`, `normal_image_hashes` | Dataset-relative JPGs and byte SHA-256 by C1–C5 |
| `source_ng_mask`, `source_ng_mask_sha256`, `source_ng_capture_id` | Dataset-relative NG PNG, byte SHA-256 and capture provenance |
| `guidance_mask`, `guidance_mask_sha256`, `guidance_pixel_sha256`, `mask_area` | Local absolute PNG path, byte and decoded-mask identities, and nonzero pixel count |
| `crop` | Half-open `[x0,y0,x1,y1]` in original image coordinates |
| `augmentation`, `placement_offset`, `placement_base`, `placement_base_sha256`, `placement_anchor` | Transform, bounded translation when present, and optional legacy pre-augmentation provenance |
| `evidence_level`, `location_id`, `visibility_status` | A/B/C observed-location evidence and physical visibility status |
| `split_status`, `validation_status`, `origin` | Input split, placement preflight and provenance |
| `generation_config`, `seed` | CPU, internal 128, crop 256×256, 8 steps, edit fraction 0.5, one iteration and job seed |

Verify all source hashes before loading a model and run `fiveview.anomalyany_cpu.validate_edit_input` on the original RGB crop and Boolean mask. Prompt status is `UNVERIFIED`. Follow existing AnomalyAny prompt and safety policy and record the actual resolved prompt, configuration, model checkpoint hash, software revision, execution time and outcome with the generated output. Pass the four non-target JPGs through byte-for-byte. Verify zero changed target pixels outside the full guidance mask and a nonempty change inside it. Record explicit failures and keep the C1–C5 set intact. These fields let a subsequent queue consumer deduplicate, retry and verify its inputs.
