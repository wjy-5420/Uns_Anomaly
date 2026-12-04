# API and recovery

Worker requests pass the bearer credential and the configured ID in `X-Worker-ID`. Admin requests use only the admin credential. All requests are local HTTP by default.

| Route | Role | Operation |
| --- | --- | --- |
| `POST /workers` | Worker | Register host, CPU, OS, Python, model fingerprint and resource sample |
| `POST /lease` | Worker | Claim one job or retrieve the same Worker's active lease |
| `POST /heartbeat` | Worker | Refresh resource sample and renew the active fence |
| `POST /fail` | Worker | Close the active attempt as retryable or permanent |
| `GET /masks/{sha256}` | Worker | Fetch the content-addressed guidance PNG |
| `POST /leases/{id}/artifact?fence={n}` | Worker | Submit fixed R13 result bundle |
| `POST /candidates` | Worker | Submit direct R12 input and guidance PNG |
| `GET /status`, `GET /failures` | Authenticated | Read operating counters and failed attempts |
| `POST /targets`, `POST /cancel` | Admin | Update class target or cancel an uncompleted job |
| `POST /audit` | Admin | Independently audit committed result packages |

Claiming, expiry, fence validation, class target reservation and completion decisions hold SQLite `BEGIN IMMEDIATE` on a local database. Deficit is `target − independently verified results − active leases`. The scheduler ranks positive deficits first, then favors less-used defect types, views, NG masks and captures. An eligible active lease prevents a second valid reservation for the same job. When a lease expires it is closed as interrupted, and a later claim gets a higher fence.

Each upload package contains exactly `result.json`, `generated.png`, `guidance_mask.png`, `changed_mask.png` and `comparison.png`. A candidate package contains exactly `candidate.json` and `guidance_mask.png`. Both compressed and expanded sizes are bounded; archive paths and image types are checked before use. Worker threads send heartbeats separately from inference and upload. Loading the model precedes the initial claim. A new assignment contains the coordinator-computed R13 identity; the identity reflects that Worker's thread count. The R12 original-image paths remain dataset-relative and local to each machine.

Dropout after upload can leave a SQLite transaction uncommitted after file publication. A subsequent still-authorized upload can verify and republish the artifact. At startup, uncommitted packages and partial staging are quarantined. Committed entries with missing or changed artifacts lose their completion count and are reopened subject to retry limits. A duplicate after a lost response can get the original acknowledgement if the original worker and lease, generation ID and verified digest match. An expired fence cannot overwrite an accepted outcome. Physical inference may repeat during network loss. Accepted R14 results are unique by generation ID and R12 job ID.

The coordinator independently opens the local Real-IAD input and recomputes guidance, outside-mask pixels, encoded masks, file hashes and metrics. A missing independent input is logged as `INDEPENDENT_UNAVAILABLE`; the Worker retains its spool and the server does not advance independent completion. Source validation failures on one Worker are excluded from that Worker’s queue without immediately denying another compatible Worker a claim. Visual and training status remain separate from execution and integrity states.
