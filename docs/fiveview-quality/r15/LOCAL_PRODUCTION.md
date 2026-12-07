# R15 독립 CPU 생산

## 팀원 빠른 시작

Ubuntu 또는 WSL2 Ubuntu x86-64에서 저장소를 열고 다음을 실행한다. 개발 및 생산에는 Python 3.12와 CPU PyTorch를 사용한다.

```bash
bash scripts/setup_worker.sh
source .venv/bin/activate

# 담당자 번호에 1, 2, 3 중 하나를 지정한다.
python -m fiveview.r15 configure --worker-id 1 \
    --dataset "$HOME/MV/dataset" \
    --inputs "$HOME/Uns_Anomaly/outputs/r15-inputs" \
    --weights "$HOME/Uns_Anomaly/weights/stable-diffusion-v1-5" \
    --clip-weights "$HOME/Uns_Anomaly/weights/ViT-L-14.pt" \
    --output "$HOME/Uns_Anomaly/outputs/local-worker-1"
python -m fiveview.r15 diagnose
python -m fiveview.r15 produce
```

배포받은 R12 입력 폴더를 `~/Uns_Anomaly/outputs/r15-inputs`에 놓는다. 위 기본 위치에 있는 파일은 자동으로 찾는다. AnomalyAny 소스 위치가 다르면 `configure --source /path/to/AnomalyAny`를 추가한다. 개인 설정은 `configs/r15-local.local.toml`에 기록된다. 한 체크아웃에서 여러 구성을 점검하려면 각 명령에 `--config configs/worker-1.local.toml`처럼 서로 다른 파일을 지정한다.

| 담당자 | 품목 | 목표 |
| --- | --- | ---: |
| 1 | audiojack, bottle_cap, button_battery, end_cap, eraser, fire_hood, mint, usb, usb_adaptor, vcpill | 2,000 |
| 2 | mounts, pcb, phone_battery, plastic_nut, plastic_plug, porcelain_doll, regulator, rolled_strip_base, sim_card_set, woodstick | 2,000 |
| 3 | switch, tape, terminalblock, toothbrush, toy, toy_brick, transistor1, u_block, wooden_beads, zipper | 2,000 |

### 데이터셋과 모델

- 데이터셋 경로 바로 아래에 품목별 Real-IAD 디렉터리가 있어야 한다. 후보는 등록된 JPG 5시점 정상 촬영 세트와 동일 품목·시점 NG 마스크를 사용한다.
- AnomalyAny Git 체크아웃의 리비전은 `585198d594582f41442a779dd2f91288066092e7`이다. 소스가 이미 있으면 해당 체크아웃을 사용한다. [AnomalyAny 저장소](https://github.com/EPFL-IMOS/AnomalyAny)
- 기존 검증에서 사용한 SD 1.5 Diffusers 형식 fp16 가중치 폴더와 `ViT-L-14.pt`를 준비한다. 개발 환경의 가중치 fingerprint는 `70ad7a096b62e550a4e8b6fa96b431f5065ff8bc8fd25a32fe83153471bbafcb`다. `diagnose`가 구성 파일과 가중치의 SHA-256을 출력한다.
- 공식 데이터 분할이 준비된 팀은 세 PC에 동일한 분할 파일을 전달하고 처음부터 `configure --split /path/to/official.json`을 공통으로 지정할 수 있다. 이 모드에서는 R12 정책에 따라 모든 정상 시점과 NG 관측 시점이 train이고 동일 품목·serial의 교차 분할 이력이 없는 후보만 사용한다.

### 증강, 진행률과 재개

```bash
python -m fiveview.r15 prepare
python -m fiveview.r15 status
python -m fiveview.r15 audit
```

`produce`는 R12 준비부터 실행한다. `prepare`만 먼저 실행하면 모델 없이 후보 및 부족량을 확인한다. 실물 가시성이 확인되지 않은 결과는 탐색용이다. R12의 A/B/C 근거는 매니페스트에 보존된다. 동일 정상 제품을 한 번 사용하며, 마스크 SHA-256이 같은 NG 원본은 최대 세 번 사용한다. 결과 감사에서는 4개 정상 시점의 원본 상대 경로와 해시를 확인한다.

```bash
tmux new -s r15
python -m fiveview.r15 produce
```

`Ctrl-b d`로 작업을 유지한 채 tmux에서 나가고 `tmux attach -t r15`로 돌아온다. `produce --limit 2`는 이번 실행의 추가 R13 작업 시도를 2회로 제한한다. 재시도도 시도에 포함된다. `status`의 ETA와 처리량은 최근 완료 시간으로 추정하며 실측이 쌓이기 전에는 JSON에서 `null`이다. 새 시도에서 모델을 한 번 로딩하며, 추론 엔진 장애로 복구가 필요하면 R13이 다시 로딩할 수 있다.

작업을 일시 정지하려면 다른 터미널에서 `touch /path/to/local-worker-1/PAUSE`를 실행한다. SIGINT 또는 SIGTERM도 새 시도를 멈춘다. 이미 시작한 작업은 저장과 체크포인트 갱신을 마친다. 재개 시 본인이 만든 `PAUSE` 파일을 지우고 같은 `produce` 명령을 실행한다. 재부팅 후에도 같은 절차로 재개한다.

| 진단 | 조치 |
| --- | --- |
| `MODEL_RAM_LOW` | 다른 작업을 종료하고 가용 RAM을 확인한다. 모델을 처음 로딩할 때 7,400 MiB, 이어지는 작업은 1,400 MiB 가용 RAM 기준을 적용한다. |
| `DISK_LOW` | 출력 볼륨의 여유 공간을 확보한다. 실행 중 최소 여유 기준은 1 GiB다. 실제 전체 보관 공간은 별도로 확보한다. |
| `MODEL_PROCESS_ACTIVE` | 기존 실행의 상태를 확인하고 종료 후 다시 시도한다. |
| `CANDIDATE_SHORTFALL` | `candidate_report.json`에서 목표, 유효 후보, 부족량, NG 관측 및 정상 제품 수, 전경과 Latent 등 거절 원인을 확인한다. |
| `Run contract changed` | 원래 설정·모델·R12 입력을 다시 사용한다. 새 설정으로 생산하는 경우 별도 출력 경로를 사용한다. |
| `RESOURCE_BLOCKED` 또는 불완전 종료 | 진단 후 같은 명령으로 재개한다. 작업 디렉터리의 `events.jsonl`, `state/`, `audit.json`에 실행 기록이 남는다. |

### 결과 전달

```bash
python -m fiveview.r15 package --output "$HOME/worker-1-package"
```

완성된 패키지 폴더를 그대로 관리자에게 전달한다. 패키지에는 생성 PNG, 가이드·변경 마스크, 매니페스트, 감사와 SHA-256 인벤토리가 들어간다. 기본 모드는 정상 JPG 4개를 원본 상대 경로와 SHA-256으로 참조한다. 전송 시 정상 JPG도 필요하면 `package --materialized`를 지정한다.

## 관리자 운영

### 입력 패키지 배포

검증된 R12 최종 매니페스트와 가이드, 배치 근거 마스크, R10 특징 및 R12 evidence를 한 폴더로 준비한다. 생성 및 학습 원본은 기존 Real-IAD 설치에서 읽는다.

```bash
python -m fiveview.r15 build-inputs \
    --dataset "$HOME/MV/dataset" \
    --manifest "$HOME/Uns_Anomaly/outputs/r12-archive-first/job_manifest.jsonl" \
    --research "$HOME/Uns_Anomaly/outputs/gpt-surface-research" \
    --output "$HOME/Uns_Anomaly/outputs/r15-inputs"
```

세 팀원에게 동일한 `r15-inputs` 폴더를 전달한다. 관리자에게 기존 R14/R15 결과가 있으면 해당 담당자 작업 폴더에 `produce` 실행 전에 추가할 수 있다. 각 작업 폴더에서 담당자에 해당하는 항목을 검증하며, 이후 `produce`가 감사 통과분을 수량에 포함한다.

```bash
python -m fiveview.r15 reuse --archive \
    "$HOME/Uns_Anomaly/outputs/r15-migration-20261204-185106/central/results"
```

### 병합과 5시점 Export

```bash
python -m fiveview.r15 merge \
    --inputs ./worker-1-package ./worker-2-package ./worker-3-package \
    --dataset "$HOME/MV/dataset" --output ./merged
python -m fiveview.r15 export \
    --merged ./merged --dataset "$HOME/MV/dataset" \
    --output ./dataset-5view --mode materialized --use exploratory
```

`merge.json`에 품목별 수량, 부족량, 새 생성 및 재사용 수량이 기록된다. 검증 탈락은 `quarantine.jsonl`에서 원본 패키지 위치와 원인으로 확인한다. 초과 결과는 Generation ID 오름차순으로 선택하고 `over_quota.jsonl`에 제외 기록을 남긴다. 감사용 소량 데이터는 각 단계에서 `--allow-partial`을 지정한다. 누락 또는 격리 결과가 있으면 정상 목표용 병합은 종료 코드 2를 반환한다.

`--mode reference`는 합성 결과와 마스크를 복사하고 정상 4시점을 Real-IAD 상대 경로로 연결한다. `--mode materialized`는 각 제품 폴더에 결함 시점 PNG와 정상 JPG 4장을 저장한다. 두 모드 모두 `manifest.csv`, `manifest.jsonl`, `sha256.json`을 생성한다. 가이드 마스크는 편집을 제한하는 영역이고 변경 마스크는 채널 절대차 2 이상이 관측된 영역이다. 정확한 결함 픽셀 정답 여부는 검증되지 않았다.

`--use training --split /path/to/official.json --approvals /path/to/approvals.jsonl`은 공식 분할과 승인 파일을 모두 요구한다. 공식 분할은 R12 형식인 `authority: OFFICIAL_REAL_IAD`, `provenance`, `images`를 포함한다. 승인 JSONL은 행마다 `generation_id`, `generated_sha256`, `reviewer`, `quality_status` 값 `QUALITY_ACCEPTED`, `training_approval` 값 `APPROVED`를 포함한다. Export가 공식 분할의 원본 정상 및 NG 출처를 다시 검사한다. 무결성 통과 결과의 기본 상태는 시각 검토 필요 및 학습 차단이다.
