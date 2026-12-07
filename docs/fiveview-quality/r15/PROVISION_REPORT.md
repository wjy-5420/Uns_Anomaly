# R15-C/D Provisioning and Resource Diagnostics

## Verification

- New provisioning tests: 3/3 PASS
- Full regression suite: 111/111 PASS
- Regression duration: 52.653 seconds
- Local configuration creation: PASS
- Local configuration gitignore: PASS
- Local resource preflight: PASS
- Existing R14 model pin mismatch rejection: PASS

## Actual worker resources

- Logical CPUs: 4
- Recommended threads: 4
- Total RAM: 10185324 KiB
- Available RAM: 8547656 KiB
- Available disk: 303382568960 bytes
- Minimum model loading RAM: 7400 MiB
- Minimum runtime RAM: 1400 MiB
- Model reload per job: disabled
- Heap trimming: enabled
- Attention restoration: enabled
- Storage mode: reference

## Model compatibility

- AnomalyAny revision: unchanged
- Model component hashes: 13/13 identical
- Weights fingerprint: unchanged
- Code fingerprint: changed
- Existing R14 pin: correctly rejected

## Limitations

- Fresh environment installation: NOT_RUN
- Full dataset content verification: NOT_RUN
- Coordinator connection: NOT_RUN
- Inference through R15 provisioning: NOT_RUN
- Physical multi-PC deployment: NOT_RUN

## Decision

Provisioning implementation and local preflight: PASS.
Fresh installation acceptance remains pending.
Coordinator migration is required before production.
