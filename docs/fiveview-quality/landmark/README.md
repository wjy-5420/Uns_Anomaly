# end_cap 기준점 전달 실증

Real-IAD 정상 제품 `end_cap/OK/S0001/20231009173002`의 1024×1024 원본에서 좌표를 지정했다. `surface --landmark-plan`은 선택한 한 쌍에 적용한다. 기존 `surface`의 5뷰 정합·투영 검증은 그대로 사용할 수 있다.

C1→C4를 먼저 평가했다. 기준점 (220, 345), C4 비교 후보 (190, 345), VGGT 투영 (167.85, 313.87)에서 중심 차이는 38.20 px였다. 반지름 16 px에 허용한 최대 위치 오차는 8 px였다. 국소 대응점 49개, VGGT 중앙값/P90 32.82/37.43 px, affine held-out P90 8.46 px였다. 비슷한 윤곽에도 보이는 중심 구조가 달라 같은 표면 특징을 확인하지 못했다.

C2→C5도 각인 후보로 검사했다. 각인 방향을 기준으로 MASt3R 입력을 회전하고 좌표를 원본으로 복원했다. 비교 후보 (320, 747)에 대해 기존 5뷰 깊이·자세의 투영은 (483.16, 1282.23)으로 화면 밖이었다. 두 뷰로 별도 추정한 VGGT의 시험 투영도 화면 밖에 나왔다. 이 후보는 C2 단일 뷰 생성 확인에만 사용했다.

C2→C4에서는 오른쪽 직사각형 걸쇠의 왼쪽 아래 모서리와 아래쪽 홈, 내부 벽의 배치를 두 이미지에서 확인했다. 모서리의 바로 안쪽 평면에 C2 (813, 482), C4 관찰점 (781, 508)을 짚었다. 후보 반경 64 px를 제외한 ROI 대응점으로 PnP 자세만 보정했다. 5뷰에서 추정한 깊이의 국소 중심 차이는 약 7%여서 거부했다. C2와 C4를 한 쌍으로 넣어 VGGT를 다시 실행하고 같은 방식으로 자세를 보정했다.

| C4 국소 검증 | 결과 |
|---|---:|
| VGGT 재투영 중심 | (780.59, 508.04) |
| 실제 이미지 관찰점과 거리 | 0.414 px |
| 국소 대응점 / 재투영 가능 | 48 / 48 |
| 원본 기준점 주변 4사분면 대응점 | 13 / 11 / 13 / 11 |
| VGGT 중앙값 / P90 | 1.081 / 1.619 px |
| affine held-out P90, 24점 | 1.728 px |
| affine 마스크 중심 / 관찰점 거리 | (781.00, 508.76) / 0.757 px |
| 중심 깊이 차이 / 국소 깊이 지지율 | 0.463% / 100% |

대상 마스크는 기준점 기반 근사 마스크다. 기준 뷰에서 한 번 정한 원을 주변 대응점으로 얻은 affine으로 변환해 크기와 방향을 반영했다. 전체 마스크가 ROI 내부이며 관찰점과 VGGT 투영이 수치 기준을 통과해야 사용한다. 개별 마스크 픽셀의 정확한 3D 투영은 추후 검증 항목이다.

[국소 투영 오버레이](evidence/reprojection.jpg) · [실제 생성 비교](evidence/comparison.jpg) · [실행 결과와 뷰별 제외 사유](results.json) · [사용 대응점 원본 좌표](correspondences.csv)

## 실제 생성 결과

공통 결함 ID `endcap-latch-ps03`, 불량 유형 PS, seed 42로 C2와 C4를 생성했다. 공식 AnomalyAny CPU 어댑터가 모델을 한 번 로드해 2뷰를 순차 처리했다. 정상·편집 프롬프트는 두 뷰에 동일하다. 원본 해상도 PNG를 다시 열어 채널 하나라도 값이 바뀐 픽셀을 집계했다.

| 뷰 | 상태 | 최종 마스크 px | 변경 px | ROI 밖 변경 px | 마스크 밖 변경 px | 변경 중심과 마스크 기준점 거리 |
|---|---|---:|---:|---:|---:|---:|
| C1 | 이번 쌍에서 제외 | 0 | 미실행 | 미실행 | 미실행 | 미실행 |
| C2 | 실제 추론 | 797 | 796 | 0 | 0 | 0.012 px |
| C3 | 이번 쌍에서 제외 | 0 | 미실행 | 미실행 | 미실행 | 미실행 |
| C4 | 실제 추론 | 781 | 781 | 0 | 0 | 0.044 px |
| C5 | 이번 쌍에서 제외 | 0 | 미실행 | 미실행 | 미실행 | 미실행 |

결과는 **2/5뷰 기준점 전달 실증**이다. 비교 이미지의 첫째 행이 C2, 둘째 행이 C4다. 두 생성 컷에서 결함이 걸쇠 바로 안쪽 마스크에 나타난다. 색과 외관 차이의 평가는 후속 작업이다. C1과 C5 실험의 제외 근거는 위에 기록했다. C3는 이번 명시적 쌍의 범위 밖이었다. 5뷰 완성·배치 추론은 미실행이며, #3과 #4는 열린 상태로 유지한다. 단위 테스트 32개와 diff 검사를 통과했다. 단위 테스트에 쓰인 합성 카메라와 기존 가짜 편집기 검증은 위 실제 실행 수에 포함되지 않는다.

[걸쇠 특징 확대](evidence/latch.jpg)

## 재현

프로젝트의 [모델 설치 문서](../../model-validation.md)대로 공식 소스와 체크포인트를 준비한다. 이 실행은 WSL CPU 4스레드와 로컬 원본을 사용했다. 각 실행마다 새 출력 경로를 지정한다.

```bash
uv sync --locked --extra anomalyany
export REALIAD_DATA_ROOT="$HOME/MV/dataset"
export HF_HOME=/tmp/uns-anomaly-hf
MODEL_ROOT="$HOME/Uns_Anomaly"
CASE=end_cap/OK/S0001/20231009173002
DOC=docs/fiveview-quality/landmark
uv run --locked --extra anomalyany python -m fiveview register --source-id "$CASE" \
  --anchor-view C2 --output outputs/landmark-register \
  --vggt-source "$MODEL_ROOT/third_party/vggt" --vggt-weights "$MODEL_ROOT/weights/vggt/model.pt" \
  --mast3r-source "$MODEL_ROOT/third_party/mast3r" --mast3r-weights "$MODEL_ROOT/weights/mast3r"
uv run --locked --extra anomalyany python -m fiveview surface --source-id "$CASE" \
  --roi-config configs/roi/representatives.toml --registration outputs/landmark-register \
  --landmark-plan "$DOC/endcap-c2-c4.json" --output outputs/landmark-demo \
  --vggt-source "$MODEL_ROOT/third_party/vggt" --vggt-weights "$MODEL_ROOT/weights/vggt/model.pt" \
  --refine-pose --defect-id endcap-latch-ps03 --defect-code PS --radius 16 --generate \
  --source "$MODEL_ROOT/third_party/anomalyany" \
  --weights "$MODEL_ROOT/weights/stable-diffusion-v1-5" --clip-weights "$MODEL_ROOT/weights/ViT-L-14.pt" \
  --normal-prompt 'a photo of an end cap' --prompt 'a photo of an end cap with small surface damage' \
  --defect-word damage --seed 42 --size 128 --steps 4 --edit-fraction 0.5
uv run --locked --extra anomalyany python -m unittest discover -s tests -q
git diff --check
```

C1→C4 재평가는 `register --anchor-view C1`과 `endcap-c1-c4.json`을 사용하고 `--generate`, 쌍 재추론 및 자세 보정 옵션을 생략한다. C2→C5의 단일 뷰 실행은 `endcap-c2-c5.json`, `--defect-id endcap-landmark-ps02`, register와 동일한 MASt3R 소스·가중치 옵션을 사용하고 쌍 VGGT 재추론 및 자세 보정은 생략한다.

출력의 `manifest.json`은 C1–C5 판정과 변경 픽셀 수, `local-matches.npz`는 원본 좌표 대응점과 VGGT 재투영점을 저장한다. 각 뷰의 원본, ROI, 마스크, 오버레이 및 실제 생성 뷰의 `generated.png`, `changed-overlay.png`, 제품 `comparison.jpg`를 출력한다.
