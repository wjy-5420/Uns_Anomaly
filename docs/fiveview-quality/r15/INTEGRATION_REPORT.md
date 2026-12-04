# R15 Team Integration Report

## Integration baseline

- Team main: d305705
- R14: 127d7a2
- Common ancestor: 8df020b
- Branch: research/r15-team-integration
- Merge conflicts: 0

## Verified results

- Full regression suite: 108/108 PASS
- Regression duration: 52.287 seconds
- Existing central independent audit: 15/15 PASS
- SQLite integrity: ok
- Active leases: 0
- Registered jobs: 1500
- Enabled jobs: 150
- Existing successful jobs: 15
- Remaining enabled jobs: 135

## Real CPU replay

- Categories: fire_hood, mint
- Actual diffusion calls: 2
- Successful jobs: 2
- Independent audit: PASS
- Audit issues: 0
- Model loads: 1
- PNG SHA-256 equality: 2/2
- Pixel equality: 2/2
- Outside-mask changed pixels: 0
- Peak RSS: 7679564 KiB
- Peak worker swap: 0 KiB
- Wall time: 103.797545669 seconds
- Retries: 0
- Replacements: 0

## Generation identity

The only reported identity differences were
model.code_fingerprint and generation_id.

R14 code fingerprint:
f0cdfc4e272f332ee39960038986855dc337f14dca1e20c31eb015cdaf358155

R15 replay code fingerprint:
1d36bcb004ec33317bf1c3a77aab4fee95e8cf7604d6b0e4e18c1787cbf9b82e

Both replay images were byte-identical to the
corresponding existing R14 generated PNG files.

Preserve generation provenance and do not
force old and new generation IDs to match.

## Integration policy

- Preserve team edit_batch implementation.
- Keep sequential edit as the production worker path.
- Preserve attention restoration and heap trimming.
- Preserve existing R14 artifacts and queue history.
- Validate model pin and identity compatibility
  before transitioning the production coordinator.

## Limitations

- Mixed single/batch execution: NOT_RUN
- Production coordinator migration: NOT_RUN
- Physical multi-PC operation: NOT_RUN
- Quality accepted: 0
- Training approved: 0
- Physical exclusive-view visibility: UNVERIFIED

## Decision

R15 source integration and sequential CPU
inference compatibility: PASS.

Distributed production deployment remains pending.
