# AnomalyAny 독립 입력 텐서 배치 검증

[이슈 #8](https://github.com/wjy-5420/Uns_Anomaly/issues/8)의 [참고 댓글](https://github.com/wjy-5420/Uns_Anomaly/issues/8#issuecomment-7370644573)과 [E9 기준선](https://github.com/wjy-5420/Uns_Anomaly/blob/8097c6b0375ec1b7957aa3c5fc4f1eedf52e0ffa/docs/fiveview-quality/recovery/README.md)을 사용했다. 구현의 출발점은 main `cd33730`이다.

## 구현과 실험 조건

`AnomalyAnyCPU.edit_batch`에 원본, Boolean 마스크, prompt 3종, 토큰 인덱스, seed와 선택적 RGB 가이드를 입력별로 전달한다. 크기, step과 강도는 한 호출에서 공통이다. 최초 VAE 인코딩, 텍스트 인코딩, CFG UNet, DDIM step과 마지막 VAE 디코딩에 실제 배치 텐서를 전달한다. 공식 업스트림의 반복 attention 보정은 분기와 손실이 입력마다 다르므로 입력별로 수행한다. CFG attention에서 해당 샘플의 두 분기만 골라 사용하고, 보정용 store와 난수 생성기는 샘플마다 생성한다. 출력은 입력 순서로 되돌리고 원본의 각 마스크 안에만 합성한다. 기존 `edit` 단일 경로를 사용한 B1을 대조군으로 삼았다.

E9 S0020·S0021 원본 C1, 256px crop, 좁은 스크래치 가이드, seed 42, `a photo of an eraser with severe large scratch`, 128px 추론, 4 step, edit fraction 0.25, attention 반복 10회로 고정했다. 이미 저장된 SD 1.5 fp16 체크포인트를 CPU float32로 로드했다. 공식 AnomalyAny revision은 `585198d594582f41442a779dd2f91288066092e7`이다. 이 스케줄의 활성 denoising은 한 step이고 CLIP 이미지 손실이 활성화되지 않는다. 배치 5 추가 입력은 S0022·S0023·S0024의 동일 절차로 만든 E9다.

배치와 단일을 비교하기 전에 마스크 밖 변경 0픽셀을 필수로 하고, 서로 다른 배치 크기의 CPU 연산 순서 차이는 8비트 채널에서 최대 1단계까지만 허용했다. PNG 해시, 변경 픽셀 수, 중심, 반복성 지표와 확대 영상을 함께 비교했다. 순서 교환과 seed 43 개입의 영향은 동일 배치 크기에서 비교해 영향받지 않아야 하는 출력의 완전 일치를 요구했다.

## 재현

저장소 루트에서 실행한다. 모드별 프로세스를 순차 실행해 RSS를 독립 측정한다. 원본 데이터에 쓰지 않는다.

```bash
OUT="$PWD/outputs/issue8"
mkdir -p "$OUT"
export HF_HOME="$OUT/hf"
for mode in batch2 b1-5 batch5; do
  /usr/bin/time -v .venv/bin/python -m scripts.anomalyany_batch_audit "$mode" \
    --data "$HOME/MV/dataset/raw" --output "$OUT/$mode" > "$OUT/$mode.log" 2>&1
done
.venv/bin/python -m scripts.anomalyany_batch_audit compare --output "$OUT"
.venv/bin/python -m unittest discover -s tests -q
git diff --check
```

각 모드의 `manifest.json`에는 호출별 실제 배치, UNet 호출 수와 shape, 입력·출력 해시, 생성 시간, 메모리와 품질 지표가 기록된다.

## 공식 모델 실측

과거 B0(이미지마다 로드)와 B1(한 번 로드 후 순차)의 두 E9 PNG 해시는 각각 일치했다. 이번에 기존 B1 경로로 재실행한 S0020·S0021도 원본·마스크·출력 해시가 `8097c6b`의 기록과 일치했다. 과거의 B0/B1 두 컷 로드+생성 시간은 각각 53.9초/52.4초였다. 이번 실행에서 B0를 다시 돌리지는 않았다. 이번 환경의 데이터 경로는 원래 명령의 `~/MV/dataset` 아래 `raw`에 있어 `--data "$HOME/MV/dataset/raw"`로 지정했다.

| 모델 호출당 입력 | VAE 입력 | 마스크 | CFG prompt | CFG UNet | DDIM latent | 디코딩 |
|---|---|---|---|---|---|---|
| 2 | [2,3,128,128] | [2,1,16,16] | [4,77,768] | [4,4,16,16] | [2,4,16,16] | [2,128,128,3] |
| 5 | [5,3,128,128] | [5,1,16,16] | [10,77,768] | [10,4,16,16] | [5,4,16,16] | [5,128,128,3] |

실제 배치 2는 기본·역순·seed 변경의 모델 호출 3회로 6개 출력을 냈다. 호출마다 batched CFG UNet forward 2회와 샘플별 attention 보정 forward 54회가 관측됐다. 배치 5는 모델 호출 1회로 5개 출력을 냈으며, CFG forward 2회와 보정 forward 135회가 관측됐다. B1은 재현 2회와 성능 대조 5회에 모두 tensor batch 1을 사용했다. 성능 대조의 각 단일 호출은 CFG forward 2회와 보정 forward 27회였다.

| 입력 | 단일 출력의 편집 픽셀 | 배치 2와 단일의 차이 픽셀 / 최대 채널 | 배치 5와 단일의 차이 픽셀 / 최대 채널 |
|---|---:|---:|---:|
| S0020 | 3,884 | 0 / 0 | 84 / 1 |
| S0021 | 3,886 | 107 / 1 | 113 / 1 |
| S0022 | 3,885 | — | 5 / 1 |
| S0023 | 3,884 | — | 4 / 1 |
| S0024 | 3,884 | — | 7 / 1 |

동일 seed의 모든 비교에서 편집 영역 IoU 1.000, 중심 차이 0px, 마스크 밖 변경 0px였다. 마스크 내 평균 채널 차이의 최대값은 0.01012였다. S0020의 배치 2 출력은 PNG 해시까지 일치했다. 확대 비교에서 S0020의 옅은 대각 흠집과 S0021의 끝이 짙은 자국이 단일·배치에서 동일 위치와 형태로 보였다. S0022–S0024에서도 해당 형태가 유지됐다. 절대적인 결함 외관 승인은 이 비교의 범위 밖이다. [확대 이미지](comparison.png) · [샘플별 비교](comparison.json)

배치 2의 입력을 역순으로 전달했을 때 두 출력에서 해당 샘플의 PNG 해시가 그대로 유지됐다. S0020의 seed만 42에서 43으로 변경하면 S0020의 출력은 3,864픽셀이 달라지고 S0021의 PNG 해시는 유지됐다. 역순·seed 변경 모두 마스크 밖 변경은 0픽셀이다. [배치 2 호출·해시·품질 지표](batch2.json) · [배치 5 호출·해시·품질 지표](batch5.json) · [순차 5컷](b1-5.json)

### 성능

WSL CPU에서 PyTorch 2.5.1+cpu, 4스레드, RAM 약 7.6GiB, swap 2GiB로 실행했다. Peak RSS는 모드별 프로세스 전체의 관측값이다. 배치 2 행의 생성 시간은 기본 호출에 해당하며 RSS는 기본·역순·seed 변경을 포함한 프로세스 최대치다.

| 모드 | 모델 로딩 | 생성 합계 | Peak RSS |
|---|---:|---:|---:|
| B1, 기준 두 컷 재실행 | 10.89초 | 51.81초 | 6,311,640 KiB |
| 배치 2, 기준 두 컷 | 18.51초 | 52.09초 | 5,799,836 KiB |
| B1, 동일한 다섯 컷 순차 | 8.80초 | 125.31초 | 5,447,160 KiB |
| 배치 5, 동일한 다섯 컷 | 16.98초 | 119.60초 | 5,879,008 KiB |

5컷 생성 시간은 배치에서 약 5.7초 짧았다. 전체 벽시계는 B1 144.93초, 배치 5 148.56초였다. 실행 순서와 시스템 캐시 상태가 달라 로딩·전체 시간의 차이를 일반적인 처리량 개선으로 해석하기 어렵다. CUDA가 제공되지 않아 peak allocated/reserved VRAM은 미측정이다. OOM이 관측되지 않아 작은 배치로 복구하는 분기는 미검증이다. 초기 B1 재현 시 데이터 루트 지정 오류를 기록하고 실제 `raw` 경로로 재실행했다. 원본 해상도 PNG와 시간·표준 오류 로그는 `outputs/issue8/`에 있다.

### 완료 기준

| 이슈 #8 기준 | 판정 |
|---|---|
| 실제 배치 2 및 입력별 마스크·prompt·seed·attention 분리 | 통과. E9의 고정 조건에서 형태, 순서 및 seed 개입을 검증했다. |
| 단일 대비 위치·외부 픽셀·품질 비교 | 통과. 동일 입력은 사전 지정 1채널 단계 이내였다. |
| 배치 5 및 동일 표본 순차 비교 | CPU 시간·RSS 통과. CUDA VRAM과 OOM 발생 후 복구는 미검증이다. |
| 배치 성공과 다중 시점 물리 표면 판정 구분 | 통과. 물리 표면 일관성은 #3/#4의 검증으로 남긴다. |

검증 범위는 이번 CPU E9 스케줄이다. 긴 denoising 스케줄과 활성 CLIP 보정의 실제 배치 동등성은 미검증이다. 바이트 단위의 완전 일치는 단일·배치 간 보장하지 않는다.
