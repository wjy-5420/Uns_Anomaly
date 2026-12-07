# R14 CPU coordinator

Run the server and Workers from the same R14 checkout. The server owns SQLite and the artifact directory. Worker PCs use their local Real-IAD dataset and AnomalyAny weights. Use different Worker IDs and credentials for each PC.

## Install and seed

In the project checkout, install the locked CPU environment with `uv sync --locked --extra distributed --extra anomalyany`. A server that serves only the queue and audits can use the `distributed` extra without `anomalyany`. The coordinator will read the local dataset for independent image checks. It starts without initializing any inference model.

```bash
cp configs/r14-server.example.toml configs/r14-server.local.toml
p=./.venv/bin/python
r14_cfg=configs/r14-server.local.toml
"$p" -m fiveview.r14 pin-model --config configs/r14-worker.example.toml --output outputs/r14-pinned-model.json
"$p" -m fiveview.r14 init --server-config "$r14_cfg"
"$p" -m fiveview.r14 seed --server-config "$r14_cfg" \
  --manifest outputs/r12-archive-first/job_manifest.jsonl \
  --selection outputs/r13-production/run_manifest.json \
  --validated-receipt outputs/r13-input-audit/input_validation.json
"$p" -m fiveview.r14 import-r13 --server-config "$r14_cfg" --output outputs/r13-production
```

Adjust paths to the actual artifact locations. The optional seed receipt must match the manifest SHA-256, cover every row, and have zero failures. Seeds still verify the guidance file hash. The Worker and coordinator independently re-read input bytes for execution and result admission. Omit the receipt to recheck every input during import. The frozen R13 selection enables 150 of the 1,500 registered R12 inputs. Omitting selection enables all imported jobs. Each class has an initial target of 50. Activating a set repeatedly is idempotent.

Export `R14_ADMIN_TOKEN` and `R14_WORKER_TOKENS` through an approved local secret store. The latter is a JSON object mapping Worker ID to distinct credentials, for example three keys named `cpu-1`, `cpu-2`, and `cpu-3`. Give each teammate only its own value in `R14_WORKER_TOKEN`. Restart the server after changing the token inventory. The default bind is localhost. Use explicit `--host` for a team network deployment with the network administrator's settings.

```bash
"$p" -m fiveview.r14 serve --server-config "$r14_cfg"
```

## Worker operations

On each PC, configure the three local model paths and its measured thread count in the Worker TOML. The fingerprint must match the pinned coordinator model and R13 CPU adapter. The example has two threads. The R13 machine used four based on measurement. The default model-load threshold is 7,400 MiB available RAM. Set it from local measurements. The initial per-job guard is 1,400 MiB available RAM and 1,024 MiB free disk.

```bash
p=./.venv/bin/python
"$p" -m fiveview.r14 diagnose --config configs/r14-worker.example.toml --output outputs/r14-worker-cpu-1
"$p" -m fiveview.r14 status --url http://127.0.0.1:8765 --worker-id cpu-1
"$p" -m fiveview.r14 work --url http://127.0.0.1:8765 --worker-id cpu-1 \
  --config configs/r14-worker.example.toml --threads 4 \
  --dataset ~/MV/dataset --output outputs/r14-worker-cpu-1
```

Use each teammate's actual server URL, thread count and local paths. Use `--once` for one claim/reconnect attempt or `--limit 10` for a bounded acceptance run. `Ctrl+C` or SIGTERM stops claims and lets the active job finish. Place an empty `PAUSE` file in the output directory to pause new claims and remove that marker to resume. If a connection fails, keep the output directory and run the same command again. `lease.json` and the finalized local R13 bundle provide the resend spool. A stale bundle remains local for review. Use `--retries` and `--backoff` to set reconnect policy.

As administrator, query `status`, `failures`, and `audit`. Change class targets with `target eraser 100`. Cancel an uncompleted job with `cancel JOB_ID`. The status distinguishes catalog states, enabled queue states, ready workers, physical lease reservations, integrity count, visual approval count and inventory shortfalls. The coordinator reports an ETA only after recent actual completions. The full target ETA also requires sufficient enabled inventory.

## Produce and submit a candidate

Read the category deficit and inventory shortfall first. Use the existing R12 feature/evidence files and manifest from the team's current baseline. Candidate preparation calls the R12 fill engine and validates against the local dataset.

```bash
"$p" -m fiveview.r14 make-candidate --dataset ~/MV/dataset \
  --research outputs/gpt-surface-research --baseline outputs/r12-archive-first/job_manifest.jsonl \
  --category eraser --count 1 --output outputs/r14-candidate-eraser
"$p" -m fiveview.r14 submit --url http://127.0.0.1:8765 --worker-id cpu-1 \
  --manifest outputs/r14-candidate-eraser/candidates.jsonl --job-id JOB_ID
```

Candidates are direct R12 NG placements and remain exploratory. The central server independently checks source/normal hashes, capture association, geometry, foreground, guidance bytes and latent viability. It admits candidates in a serialized transaction only while enabled class inventory is short and all global reuse caps permit the entry. Previously validated baseline captures may already exceed the new-candidate cap. Their reuse is counted against new submissions.

## Backup and recovery

Stop the server cleanly, then run `backup --server-config "$r14_cfg" /safe/location/queue.sqlite3` and copy its `masks/` and `results/` directories as part of the same offline checkpoint. For a rollback, preserve the present directory separately, restore the paired artifact snapshot, and run `restore --server-config "$r14_cfg" /safe/location/queue.sqlite3`. The DB commands take the server's exclusive lock. Run `audit-local --server-config "$r14_cfg"` before serving restored data. `audit-local --reconcile` audits and quarantines invalid results; reopening a job follows its remaining attempt budget.

See [API and recovery](API_RECOVERY.md) and [R15 handoff](R15_HANDOFF.md).
