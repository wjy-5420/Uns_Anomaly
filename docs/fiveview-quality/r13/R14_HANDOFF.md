# R14 local Worker handoff

| Interface | R13 implementation |
| --- | --- |
| Job supply | `fiveview.r13.jobs.load_manifest` and `select` accept R12 job records and provide reproducible local ordering |
| Input and identity | `prepare` verifies original file hashes and actual Latent viability. `generation_identity` derives an idempotency key from job dependencies, model fingerprint, prompt and execution settings |
| Execution | `fiveview.r13.engine.Editor` holds one local AnomalyAny instance and executes one CPU job at a time |
| Verification | `fiveview.r13.store.pixels` checks original-resolution changes and `audit_folder` verifies the encoded result and every referenced normal view |
| Durable local storage | `Store` keeps staged output, finalized result directories, attempt state and quarantined artifacts on one filesystem |
| Observability | Resource and execution event JSONL, model-component reuse counters, timings and result manifest |

A future lease consumer can supply the same R12 job record to the preparation interface. Use generation ID as the result idempotency key and keep the R12 job ID as the upstream queue identity. Finalization is durable before the local success state. A retry can adopt a valid published result after checking its configuration, hashes and pixels. Attempt numbers are local to the generation. Artifact transfer or a central acknowledgement should preserve the file hashes and the five-view mapping. On another host, dataset-relative raw inputs can be resolved under that host's verified dataset root.

Keep quality decisions distinct from Worker completion. In this phase every successful generated sample has a review-required state and remains exploratory. R14 can add lease ownership and remote acknowledgement around these interfaces.

## 인계 시점의 실행 기준

이 PC는 4 CPU 스레드, 순차 Worker 1개, 참조 저장, 가용 RAM 1,400 MiB 및 디스크 1 GiB 시작 여유를 기준으로 한다. 150건 로컬 계획은 동결되어 있다. 독립 검증을 통과한 생산 Smoke 5건을 재사용할 수 있고 나머지 145건은 시작하지 않은 상태다. R14에서 작업을 이전할 때 완료된 generation ID와 그 정상·생성 이미지 해시를 함께 전달한다. 성능 비교 및 강제 종료 폴더의 산출물은 실험 전용이다.
