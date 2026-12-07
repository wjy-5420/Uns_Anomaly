# Uns_Anomaly · Real-IAD Synthetic

Real-IAD 정상 제품의 C1–C5를 유지하면서 지정된 한 시점에 결함을 합성하는 CPU 생산 도구입니다. R12는 같은 품목·시점의 실제 NG 마스크를 증강하고 전경·구멍·Crop·Latent 및 원본 해시를 검사합니다. R13은 AnomalyAny 모델을 CPU에 상주시켜 순차 처리하고, Heap Trim과 Attention 복구를 적용합니다. R15의 기본 운영 방식은 PC별 독립 생산입니다. R14 중앙 큐, Lease 및 Heartbeat는 선택 기능으로 유지합니다.

## 팀원 실행

Ubuntu 또는 WSL2 x86-64에서 Python 3.12와 잠긴 CPU 의존성을 사용합니다. 기존 Real-IAD, AnomalyAny 체크아웃, SD 1.5와 CLIP 가중치 및 배포받은 R12 입력 폴더를 준비합니다.

```bash
bash scripts/setup_worker.sh
source .venv/bin/activate
python -m fiveview.r15 configure --worker-id 1 \
  --dataset "$HOME/MV/dataset" --inputs "$HOME/Uns_Anomaly/outputs/r15-inputs" \
  --output "$HOME/Uns_Anomaly/outputs/local-worker-1"
python -m fiveview.r15 diagnose
python -m fiveview.r15 produce
python -m fiveview.r15 status
python -m fiveview.r15 audit
python -m fiveview.r15 package --output "$HOME/worker-1-package"
```

작업별 체크포인트로 완료 결과를 건너뛰며, 중단 후에는 같은 설정으로 `produce`를 다시 실행합니다. `PAUSE` 또는 SIGTERM은 작업 사이에 멈춥니다. 장시간 실행은 tmux를 사용합니다. 표준 Worker 1–3 분할은 각각 10품목 × 200개입니다. 아래 생산 실적은 별도 15품목 캠페인의 실측입니다. [팀원 분할·설치·실행 가이드](docs/fiveview-quality/r15/LOCAL_PRODUCTION.md)

## 최종 데이터셋

```text
Real-IAD-Synthetic/
  category/
    defect_type/
      product_000001/
        C1.jpg
        C2.jpg
        C3.png
        C4.jpg
        C5.jpg
        masks/
        metadata.json
  dataset_manifest.csv
  dataset_manifest.jsonl
  dataset_summary.json
```

C3는 예시입니다. 생성 PNG와 정상 JPEG는 원본 바이트를 유지합니다. 정상 JPEG는 Real-IAD 원본과 inode를 공유합니다. 실제 Worker 1 이관에서는 신규 생성 파일을 이동하고 동일 마스크를 하드링크로 합쳤습니다. 재사용 가능한 CLI는 검증된 패키지를 하드링크로 구성하고 비어 있는 품목을 추가합니다.

```bash
python -m fiveview.synthetic_dataset verify \
  --dataset "$HOME/MV/dataset" --output "$HOME/Uns_Anomaly/datasets/Real-IAD-Synthetic"
```

다른 팀원이 전달한 패키지는 기존 데이터셋을 기준으로 제품 번호를 할당한 다음 별도 경로에 구성합니다. 감사가 끝나면 빈 품목만 추가합니다. [데이터셋 스키마와 통합 명령](docs/fiveview-quality/SYNTHETIC_DATASET.md)

| 데이터 보유 15품목 | 미편입 15품목 |
| --- | --- |
| audiojack, bottle_cap, button_battery, end_cap, eraser, fire_hood, mint, mounts, pcb, phone_battery, plastic_nut, plastic_plug, porcelain_doll, regulator, rolled_strip_base | sim_card_set, switch, tape, terminalblock, toothbrush, toy, toy_brick, transistor1, u_block, usb, usb_adaptor, vcpill, wooden_beads, woodstick, zipper |

확보한 15품목은 각각 150개입니다. 2,250개 제품의 11,250장에는 신규 결함 2,235장, 검증된 재사용 결함 15장, 정상 원본 9,000장이 포함됩니다. 전체 독립 감사에서 정상 해시 불일치, 중복 결과, 가이드 밖 변경은 0건이었습니다. 이관 순 저장 공간 절약량은 1.74 GiB입니다. 물리적 다시점 일관성과 시각 품질은 검토 대기이며 학습 승인 수는 0입니다. [최종 연구 및 생산 보고서](docs/fiveview-quality/FINAL_PRODUCTION_REPORT.md)

## 유지되는 연구 경로

- [R12 후보 분석과 증강](docs/fiveview-quality/r12/README.md)
- [R13 CPU 상주 추론과 재개](docs/fiveview-quality/r13/README.md)
- [R14 중앙 서버와 결과 무결성](docs/fiveview-quality/r14/README.md)
- [기존 VGGT·MASt3R·AnomalyAny 실험 명령](docs/fiveview-quality/RESEARCH_WORKFLOWS.md)
