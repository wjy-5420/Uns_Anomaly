# 대표 ROI → 동일 표면 투영 → 생성 연결 검증 (2026-12-03)

대표 ROI·정합 진단·단일 마스크 투영·순차 AnomalyAny 연결을 구현했다. 실제 정상 이미지로 VGGT와 MASt3R를 실행했지만 **모든 뷰의 정합과 동일 물리 표면 검수를 통과한 제품은 0개**다. 새 투영 경로의 AnomalyAny 실제 추론은 0장이다. 실패한 뷰를 독립 2D 마스크로 대체하지 않았다. 모든 관련 이슈는 열린 상태로 유지한다.

## 입력과 환경

- mint 대표: `mint/OK/S0002/20230908131600`; 다른 개체: `mint/OK/S0003/20230908131935`.
- end_cap 대표: `end_cap/OK/S0001/20231009173002`; 다른 개체: `end_cap/OK/S0002/20231009173048`.
- 원본 `$HOME/MV/dataset`, C1→C5 고정 순서, 모든 입력 1024×1024 RGB. 정확한 제품 선택은 전체 데이터 탐색 없이 단일/중복 품목 디렉터리 구조를 지원하고 중복 뷰를 거부한다.
- WSL RAM 약 9.7 GiB, swap 8.9 GiB, CPU 4스레드. `nvidia-smi` 드라이버 통신 실패로 GPU/VRAM 사용 불가. 실제 VGGT·MASt3R는 CPU에서 실행했다. VGGT 내부 224와 mint 336 비교, MASt3R 긴 변 512 후 공식 크롭을 사용했다.
- 모델 버전·가중치 해시, 원본 이미지 SHA256, 카메라·ROI 설정 출처 및 시점별 수치는 [results.json](results.json)에 기록했다. 로컬 절대 경로는 실행 provenance이며 다른 환경에서는 경로를 바꿔야 한다.

## 대표 ROI와 다른 개체 정렬

`configs/roi/representatives.toml`에 품목×시점, 대표 ID·이미지 SHA256·원본 크기, 마스크·제외 영역·버전을 기록했다. mint는 구멍과 경계 여유, 배경을 제외한다. end_cap은 외곽 테두리 안쪽을 사용하고 중앙 돌출부·구멍의 보수적 직사각형 제외 영역을 둔다. 현재 주석은 이 표본의 육안 검수이며 데이터셋 전체의 ROI 정답이 아니다.

기본 SIFT/homography는 train/held-out 분리, held-out 중앙값≤3 px·P90≤6 px와 면적 검사를 사용한다. 실제 저질감 표본은 특징 수/정렬 기준에 실패했다. 실루엣 bbox affine 후보를 추가하되 IoU≥0.97, 경계 P90≤6 px, ROI 손실≤10%를 모두 검사하고 **자동 승인하지 않는다**. 다른 개체의 실제 오버레이 검수와 이미지·마스크 해시에 묶인 `alignment_review`가 있어야 유효하다. 이는 2D ROI 이전이고 3D 물리 표면 정합이 아니다.

| 제품 | 적용 | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|---|
| mint S0002 | 대표 자체 | valid | valid | valid | valid | valid |
| mint S0003 | 다른 개체, 실루엣 후보+개별 검수 | valid | valid | valid | valid | valid |
| end_cap S0001 | 대표 자체 | valid | valid | valid | valid | valid |
| end_cap S0002 | 다른 개체 | review | review | review | review | review |

mint S0003의 IoU는 C1–C5 각각 0.996/0.988/0.991/0.992/0.991, 경계 P90은 1.414/4.472/2.828/3.000/2.828 px다. 실제 비교에서 중앙 구멍과 배경 제외를 확인했다. end_cap S0002는 C1만 후보 수치 기준을 통과했고 C2–C5 경계 P90은 8.944–11.045 px로 실패했다. 전 뷰를 승인하지 않았다.

![mint 대표와 다른 개체의 구멍 제외 ROI](evidence/mint-roi.jpg)
![end_cap 대표와 다른 개체 검토 상태](evidence/endcap-roi.jpg)

## 실제 정합과 투영

이전 50장 독립 편집의 **가이드 마스크 밖 변경 0픽셀**과 제품 ROI 밖 변경은 다른 지표다. 이전 결과의 제품 ROI 검사는 미실행이다. 과거 통합 0/4쌍은 audiojack S0001의 결과이며 end_cap 수치가 아니다.

이번 end_cap S0001의 C1→C2–C5를 실제 재실행했다. 원래 전체 대응점 기준 중앙값은 160.181/85.349/35.882/546.663 px, P90은 260.874/96.882/49.914/1033.806 px로 **0/4** 통과다. 비교 표는 [metrics.md](metrics.md)에 전체·재투영 가능 점 수와 동일 ROI 대응점 부분집합의 변경 전후 오차를 모두 제공한다. 전체 대응점 오차와 ROI 부분집합 오차를 섞어 개선량으로 계산하지 않았다.

VGGT resize/pad와 K 역변환, MASt3R resize/crop·원본 픽셀 affine, world→camera OpenCV [R|t], 양의 camera-z 깊이, self backproject/reproject를 확인했다. 저장한 audit의 self roundtrip은 1e-3 px 이하, affine roundtrip은 1e-6 이하, det(R)≈1이다. 이는 내부 수학 일관성 검사이며 외부 보정이나 실제 표면 정확도 증명이 아니다. 확인된 근거 없이 좌표 convention이나 깊이 스케일을 변경하지 않았다.

옵션 `--refine-pose`는 원본 ROI 대응점에서 고정된 2/3 train·1/3 held-out PnP RANSAC으로 extrinsic만 보정한다. K·깊이 스케일은 유지한다. 최소 16개, 중앙값≤8 px의 기존 조건을 유지하고 P90≤16 px를 추가했다. end_cap C1 기준 동일 ROI 부분집합 C3는 81.583/92.739→5.704/13.246, C4는 30.459/41.654→3.276/14.207 px로 수치 기준을 통과했다. C2/C5는 거부되고 C3 투영은 깊이·가시성 신뢰도 검사에서 실패했다.

![end_cap 동일 ROI 부분집합의 전후 재투영](evidence/endcap-errors.jpg)

C1과 C2–C5의 중앙 구조/보이는 면이 달라 C2 기준도 실제 실행했다. C2→C3/C4/C5의 ROI 보정 후 중앙값/P90은 1.974/3.524, 0.878/1.468, 1.286/2.279 px지만 C2→C1은 187.728/402.693 px로 실패했다. C3/C4의 `occluded`는 현재 보정 카메라와 깊이로 계산한 **미승인 후보 상태**다. 오버레이상 동일 표면/가림이 확인되지 않아 실제 가림으로 확정하지 않았다. 대칭 구조에서 낮은 대응점 오차만으로 물리 일관성을 승인하지 않는다.

| 실행 / 공통 결함 ID | C1 | C2 | C3 | C4 | C5 |
|---|---|---|---|---|---|
| end_cap C1 기준 (`endcap-after`, manifest ID 참조) | anchor 441 px | registration_failed | 깊이 모호, registration_failed | candidate visible 357 px | registration_failed |
| end_cap C2 기준 `endcap-s1-front-ps001` | registration_failed | anchor visible 441 px | candidate occluded 0 px | candidate occluded 0 px | candidate visible 424 px |
| mint C1 기준, 224 | anchor 441 px | registration_failed | registration_failed | registration_failed | registration_failed |
| mint C1 기준, 336 `mint-s2-surface-336` | anchor 441 px | registration_failed | registration_failed | registration_failed | registration_failed |

mint 224/336 모두 0/4 통과다. 해상도 증가로 일부 오차는 줄지만 전체 해결이 아니었다. 각 출력 manifest는 raw 투영 면적, ROI 교차 면적/손실, 최종 면적·실패 이유를 기록한다. 실패 뷰의 저장 마스크는 비어 있다. ROI 손실>20%, 최종 면적<8px, 지역 대응점<3, 신뢰도<1.1 또는 깊이 허용차 5%·지지율 80% 미통과는 생성에 쓰지 않는다.

![end_cap C2 기준 후보 투영과 미생성 상태](evidence/endcap-projection.jpg)
![mint 336 후보 투영과 미생성 상태](evidence/mint-projection.jpg)

## 생성 연결과 검증 범위

`surface`는 원본 해상도의 기준 마스크를 한 번 만들고 저장된 깊이·카메라로 나머지 뷰에 투영한다. ROI와 교차한 마스크를 동일 좌표로 crop하여 AnomalyAny에 전달하며 원본 위치에 합성한다. 모델은 한 번 로드하고 공통 프롬프트·시드로 가시 뷰를 순차 처리한다. 시점마다 다른 마스크를 만들거나 정합 실패를 가림으로 대체하지 않는다.

실제 생성은 모든 뷰의 ROI·정합/가시성 검사, 원본 이미지 해시, 동일 표면 검수 기록이 필요하다. `--projection-review review.json`은 `source_id`, `defect_id`, `anchor_view`, `registration_sha256`, `roi_config_sha256`, `reviewer`, `rationale`과 C1–C5 `views`를 담는다. 각 view에 `status`, `surface_or_visibility_verified: true`, 저장된 `projected-mask.png`의 `mask_sha256`이 필요하다. 먼저 생성 없이 후보를 저장·검토하고 동일 입력/설정의 새 출력 경로에서 review를 전달한다. 실제 표면을 확인할 수 없는 결과에 검수 기록을 만들지 않는다.

실제 실행에서 두 제품 모두 자격 미달로 `surface --generate`가 exit 3으로 차단됐다. C1–C5 모두 `generation_status=not_run`, 실제 변경·ROI 밖 변경·마스크 밖 변경 수는 **null(미실행)**이다. 최종 마스크 밖 ROI 픽셀은 모든 내보낸 뷰에서 0이지만 실제 생성 픽셀 불변 완료를 뜻하지 않는다. 5뷰 모두 생성/부분 가시 생성 모두 0제품이다.

30개 unittest와 `git diff --check` 통과. 구멍 보존, held-out 좌표 변환, 원본 이중 디렉터리/중복 입력, P90, 보정 거부, ROI 교차 손실, 실패 정합의 빈 마스크, 가림과 실패 구분, 1단계 밝기 변화도 포함한 ROI 밖 불변, 입력·검수 해시, 단일 로드 순차 5호출을 검사했다. **순차 생성 테스트는 합성 카메라·가짜 편집기이며 실제 AnomalyAny 추론이 아니다.** 5장 동시 배치·실제 메모리 측정·eraser 프롬프트/가이드 ablation은 미실행이다.

## 재현

공식 모델 설치·체크포인트·라이선스는 기존 [모델 검증 문서](../../model-validation.md)를 따른다. 프로젝트 루트에서 실행한다. 아래 경로는 원본 workspace의 설치를 재사용한 현재 장비 기준이며 별도 설치에서는 `MODEL_ROOT`를 변경한다. 출력 디렉터리는 매 실행 새 경로를 사용한다.

```bash
uv sync --locked --extra anomalyany
export REALIAD_DATA_ROOT="$HOME/MV/dataset"
export HF_HOME=/tmp/uns-anomaly-hf
MODEL_ROOT="$HOME/Uns_Anomaly"
python -m fiveview roi --data-root "$REALIAD_DATA_ROOT" \
  --source-id mint/OK/S0002/20230908131600 \
  --roi-config configs/roi/representatives.toml --output outputs/repro-mint-roi
python -m fiveview register --data-root "$REALIAD_DATA_ROOT" \
  --source-id end_cap/OK/S0001/20231009173002 --anchor-view C2 \
  --vggt-source "$MODEL_ROOT/third_party/vggt" --vggt-weights "$MODEL_ROOT/weights/vggt/model.pt" \
  --mast3r-source "$MODEL_ROOT/third_party/mast3r" --mast3r-weights "$MODEL_ROOT/weights/mast3r" \
  --vggt-size 224 --mast3r-size 512 --threads 4 --output outputs/repro-endcap-register
python -m fiveview surface --data-root "$REALIAD_DATA_ROOT" \
  --source-id end_cap/OK/S0001/20231009173002 --roi-config configs/roi/representatives.toml \
  --registration outputs/repro-endcap-register --output outputs/repro-endcap-surface \
  --defect-id endcap-s1-front-ps001 --defect-code PS --radius 12 --refine-pose --generate \
  --source "$MODEL_ROOT/third_party/anomalyany" --weights "$MODEL_ROOT/weights/stable-diffusion-v1-5" \
  --clip-weights "$MODEL_ROOT/weights/ViT-L-14.pt" --variant fp16 \
  --normal-prompt 'a photo of an end cap' --prompt 'a photo of an end cap with small surface damage' \
  --defect-word damage --seed 42 --size 128 --steps 4 --edit-fraction 0.5 --threads 4
# 위 표본은 검증 실패로 exit 3이 예상된다. 입력 검증/파일 오류는 exit 2다.
python -m unittest discover -s tests -v
git diff --check
```

현재 worktree에서는 위 `python` 대신 `$HOME/Uns_Anomaly/.venv/bin/python`을 사용했다. C1 기준 재현은 register의 `--anchor-view C1`과 새 출력 경로를 사용한다. mint는 source ID를 위 mint ID로 변경하고 VGGT 224/336을 각각 실행한다. surface 프롬프트는 `'a photo of a mint'` / `'a photo of a mint with small dark debris on its surface'`, `--defect-code YW --defect-word debris`, seed 42로 고정한다.

주요 산출물: register의 `probe.json`, 카메라·깊이 NPZ, 원본 좌표 대응점 NPZ와 재투영 오버레이; ROI의 `roi.json`·마스크·제외 영역·오버레이; surface의 `manifest.json`, `anchor-mask.png`, 시점별 원본/ROI/투영 마스크/오버레이/camera NPZ와 `comparison.jpg`. 실제 추론이 승인되어 실행된 경우에만 `generated.png`와 실제 변경 수가 생긴다. 전체 출력·가중치·원본 데이터는 커밋하지 않았다.

## 이슈 완료 기준

- [#2 ROI](https://github.com/wjy-5420/Uns_Anomaly/issues/2): 표본 ROI/마스크 검사는 완료. 실제 생성 후 ROI 밖 변경 0 검사는 미실행 → OPEN.
- [#3 정합·투영](https://github.com/wjy-5420/Uns_Anomaly/issues/3): 실제 전후 진단 완료. 전체 뷰의 동일 물리 표면/가림 검증 미통과 → OPEN.
- [#4 생성](https://github.com/wjy-5420/Uns_Anomaly/issues/4): 연결 및 모의 계약 테스트 완료. 실제 공유 결함 생성 0장, 동시 배치 미검증 → OPEN.
- [#1 eraser](https://github.com/wjy-5420/Uns_Anomaly/issues/1): 제품별 프롬프트·가이드·편집 강도 분리 비교가 남음 → OPEN. 이 경로의 ROI·투영 검증 후 실험을 진행한다.
