# 5시점 불량 생성 개선

이 문서는 **문제 관찰과 검증 예정 계획**이다. 이번 작업에서는 모델 구현 변경, 새 생성, ROI 정답 작성, end_cap 정합 재추론을 하지 않았다. 아래 해결 작업은 모두 미완료 상태로 관리한다.

## 기준과 대상 브랜치

- 대상 저장소: `wjy-5420/Uns_Anomaly`, 작업 브랜치: `fix/fiveview-defect-quality`.
- 기준 구현: `926a90d53fad02a48d2f74dcec5f643197f3a57b`, 원격 `whrjsdnr/Uns_Anomaly`의 `feat/vggt-mast3r-anomalyany-integration`.
- 재사용한 번들 초안: `030fb8bd2bee66476db7e5f016a3fb491b7ebdd5`.
- 대상 `main`의 확인 시점 커밋은 `aca7fbca16f35382171f1ddd1d84aa42b49cc433`이다. 기준 구현의 조상이며 대상에만 존재하는 새 커밋은 0개다. 따라서 기존 대상 변경을 잃거나 충돌을 해결할 작업은 없었다. 작업 브랜치는 기준 구현과 번들 초안의 이력을 포함한다.
- 원래 작업 트리에는 미추적 번들 파일이 있어 별도 worktree에서 문서만 보완했다. 이번 작업이 추가·변경하는 범위는 이 디렉터리의 개선 문서와 비교 이미지 3장이다.

## 근거 출처와 확인 범위

현재 작업 폴더에서 `fiveview-quality.bundle`을 찾았고 기준 커밋 fetch 후 `git bundle verify`가 성공했다. 번들의 비교 이미지 3장이 기존 `outputs/ten-products-severe.zip` 안의 이미지와 바이트 단위로 같은지 확인하고, 세 이미지 모두 실제로 열어 보았다. ZIP은 재생성하지 않았다.

- ZIP SHA-256: `86da231f33aecb85ab6fffeead2c095e718f05451fdc41062ff9a2ee43164b4f`.
- ZIP 내부 `run.json`, 각 품목 `product.json`, `verification.json`을 대조했다. 15개 해당 뷰의 품목·코드·변화 픽셀 수를 비교하고 생성 PNG의 SHA-256이 검증 기록과 같은지 확인했다. 전체 검증 기록은 10품목/50장, 가이드 마스크 밖 변경 0픽셀이다.
- 원본 및 생성 PNG는 1024×1024, 비교 JPG는 1600×568이다. 비교 이미지의 위쪽은 C1–C5, 아래쪽은 편집 crop 확대다. **빨간 사각형은 256×256 crop 위치이며, 제품 ROI나 결함 GT가 아니다.**
- 기존 실행은 `foreground_policy=dark`, 내부 크기 128, 원본 crop 256, DDIM 스케줄 4단계 중 `edit_fraction=0.25`로 1단계 편집, refinement 1회, 기본 seed 42에서 파생한 뷰별 seed를 사용했다. 가이드를 AnomalyAny로 다듬은 **시점별 독립 편집**이다.
- `multiview_consistency_verified=false`, `defect_semantics_verified=false`다. 가이드 밖 보존, 제품 표면 ROI 준수, 불량 외관 자연스러움, 동일 3D 결함 일관성은 서로 다른 판정이다.

| 비교 이미지 | SHA-256 |
| --- | --- |
| `evidence/eraser-five-views.jpg` | `24c6a7c5fe33135c816c7bf67724d6af4da41f517c8a63eb6d502d075a207b53` |
| `evidence/mint-five-views.jpg` | `dcd2bb819780ab2c3fee4e994506a2afaf264b009375e99d4088757a118e781c` |
| `evidence/end_cap-five-views.jpg` | `a27edd77d21116d0e48138ffdd67d99d7cbdc67edfeaddf8de56e00749965fff` |

| 작업 | 근거 및 완료 기준 |
| --- | --- |
| 제품별 프롬프트 최적화 | [eraser 사례](01-eraser-prompt.md) |
| 대표 표면 ROI 적용 | [mint 사례](02-mint-roi.md) |
| 공간정합과 마스크 투영 | [end_cap 사례](03-end-cap-registration.md) |
| end_cap 독립 참조 검증 | [이슈 #7 정합·PS 마스크 결과](endcap-issue7/README.md) |
| 5시점 생성 검증 | [생성 실험](04-fiveview-generation.md) |

ROI와 정합·투영을 먼저 검증하고, 두 작업이 통과한 입력으로 5시점 생성을 검증한다. 프롬프트 비교는 병렬로 진행할 수 있다.

## 공통 재현 조건과 미측정 항목

관찰 재현은 해당 비교 JPG를 C1–C5 순서로 열고 각 `product.json`의 프롬프트·seed·crop, `verification.json`의 변화량과 비교한다. 아래 명령은 **향후 기존 생성 조건 재현용이며 이번 문서 작업에서는 실행하지 않았다.** 새 출력 경로를 사용한다. 선택한 정상 원본과 체크포인트·공식 소스 준비는 [기존 실행 기록](../model-validation.md)에 따른다.

```bash
uv run --locked --extra anomalyany python -m fiveview preview \
  --data-root "$HOME/MV/dataset" --source third_party/anomalyany \
  --weights weights/stable-diffusion-v1-5 --clip-weights weights/ViT-L-14.pt \
  --products 10 --size 128 --crop-size 256 --steps 4 --edit-fraction 0.25 \
  --foreground-policy dark --output outputs/fiveview-quality-baseline
```

기본값인 새 `border` 전경 휴리스틱을 기존 예시의 `dark`와 혼동하지 않는다. 어느 휴리스틱도 정렬된 제품 표면 ROI의 정답은 아니다. 기존 ZIP에는 end_cap 정합 수치·P90·대응점 오버레이·제품 ROI 정답이 없다. 재추론·ROI 정렬·배치 실험은 이슈의 미완료 작업으로 남긴다. 가중치, 데이터셋, 전체 ZIP은 커밋하지 않는다.

중단 복구, 직렬 실행 및 ROI 재검증 기록은 [실험 복구 보고서](recovery/README.md)에 있다.
