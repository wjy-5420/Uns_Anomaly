# Real-IAD Synthetic 데이터셋 형식과 팀 통합

## 제품 매니페스트 v1

`dataset_manifest.jsonl`은 제품별 JSON 한 줄을 쓰며, 각 `metadata.json`과 동일한 정보를 담습니다. CSV의 객체·배열 열은 JSON입니다. `dataset_summary.json`의 `schema`는 `real-iad-synthetic.v1`입니다.

| 필드 | 의미 |
| --- | --- |
| `product_id`, `category`, `defect_type`, `defect_view` | 전역 제품 번호와 실제 품목·불량 유형·단일 결함 시점 |
| `views.C1`–`views.C5` | 데이터셋 루트 상대 경로, SHA-256, OK/NG, 해상도 및 Real-IAD 원본 경로와 해시 |
| `source_normal_product_id`, `source_capture_set`, `source_ng_reference` | 정상 제품의 품목·serial·촬영 세트, NG JPEG 및 PNG 참조와 해시 |
| `masks.guidance`, `masks.changed`, `bbox` | 루트 상대 경로, SHA-256, 픽셀 좌표의 `[x0,y0,x1,y1]` 반열린 상자 |
| `job_id`, `generation_id`, `seed`, `worker_id`, `original_worker_id`, `origin` | 생산 및 재사용 계보 |
| `model_fingerprint`, `code_fingerprint`, `package_result_sha256` | 모델·코드 및 출처 메타데이터의 해시 |
| `source_split_status`, `source_split_sha256` | R12 분할 판정과 공식 분할 파일의 해시 또는 null |
| `integrity_status`, `quality_status`, `training_approval` | 무결성, 시각 품질, 학습 승인 각각의 상태 |

가이드는 편집 제한 영역입니다. 실제 변경 마스크는 RGB 채널 절대값 차이가 2 이상인 픽셀의 집합입니다. 결함 의미 영역의 픽셀 단위 기준 자료는 별도로 검증해야 합니다. 제품 경로에서 정상 JPG는 동일 Real-IAD 촬영 세트의 하드링크입니다.

## 검증된 패키지 추가

아래 예시는 이미 구성된 데이터셋과 팀원 패키지의 경로를 사용합니다. 원본, 패키지, 신규 결과는 동일 파일시스템에 있어야 합니다. 파일 편집은 공유 inode에 반영되므로 원본과 최종 이미지 파일을 읽기 전용으로 취급합니다.

```bash
original="$HOME/MV/dataset"
synthetic="$HOME/Uns_Anomaly/datasets/Real-IAD-Synthetic"
python -m fiveview.synthetic_dataset materialize --dataset "$original" \
  --package "$HOME/worker-3-package" --existing "$synthetic" --output outputs/worker-3-addition
python -m fiveview.synthetic_dataset append --dataset "$original" \
  --addition outputs/worker-3-addition --output "$synthetic"
python -m fiveview.synthetic_dataset verify --dataset "$original" --output "$synthetic"
```

신규 루트는 `materialize`에서 `--existing`을 생략합니다. 기존 루트와 중복된 품목은 패키지를 생산한 곳에서 먼저 제외해 전달합니다. 추가 작업은 패키지 품목별 실측 행 수를 사용합니다. 생성 RGB 해시, 정상 제품, 제품 번호, Job ID 및 Generation ID 중복을 거부합니다. 제품 번호는 새 품목·결함 유형·Generation ID 정렬 순으로 기존 최댓값 뒤에 할당합니다. 중단된 append는 같은 추가 디렉터리로 명령을 다시 실행하면 남은 작업을 처리합니다. 완료된 기존 제품 파일은 이동하거나 다시 쓰지 않습니다.

이 명령은 원본 패키지를 유지하고 파일을 하드링크합니다. Worker 1의 일회성 이동·중복 삭제 계획, inode 장부 및 실패 복구 매핑은 로컬 `archives/worker1-production-2250`에 보존합니다. 그 이관 스크립트에는 특정 작업과 경로가 고정되어 있습니다. 최종 검증은 이미 이동된 레거시 생산·패키지 경로 없이 실행합니다. 기존 패키지의 보조 경로 차이는 감사 자료에 기록했고, 이관한 제품 매니페스트는 새 상대 경로를 사용합니다.
