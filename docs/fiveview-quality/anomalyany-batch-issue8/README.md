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

## 후속 검증

검증은 [PR #18](https://github.com/wjy-5420/Uns_Anomaly/pull/18)의 `b7c5497`에서 시작했다. 실험 도중 PR이 병합됐고, 후속 브랜치의 기준을 관련 파일이 같은 main `d305705`로 옮겼다. 원래 10회 보정 결과는 위에 보존했다. 이번 CPU 비교에서는 S0020·S0021 E9의 원본, 마스크, RGB 가이드, prompt, seed 42, 128px, SD 1.5 fp16 체크포인트의 float32 실행을 유지했다. 모든 후속 조건의 로컬 attention 반복을 1회로 고정했고 업스트림 초기 보정의 별도 5회 분기는 유지했다.

| 조건 | 설정 DDIM step | 활성 step | CLIP 로드·허용 | 실제 CLIP 적용 조건 |
|---|---:|---:|---|---|
| short-off | 4 | 1 | 꺼짐 | 없음 |
| short-on-bf16 | 4 | 1 | 켜짐 | 활성 구간이 짧아 호출 없음 |
| long-off | 16 | 4 | 꺼짐 | 없음 |
| long-on-checkpoint | 16 | 4 | 켜짐 | 0부터 세는 활성 인덱스 3 |

사전에 단일 대비 최대 8비트 채널 차이 1, 마스크 밖 변경 0px, 역순 격리의 PNG 완전 일치를 기준으로 정했다. 활성 구간은 edit fraction 0.25로 고정했다. CLIP은 활성 인덱스가 활성 step 수의 70%를 초과할 때 실행된다. 모델이 계산한 손실과 latent에 실제 더해지는 CLIP 항의 L2 크기를 호출별로 기록했다. 크기는 원래 loss 계수 0.1과 latent update step size를 적용한 값이다. CLIP을 끈 긴 조건에서는 attention과 DDIM을 그대로 실행했다.

### 재현 명령

아래에서 `OUT`은 새 디렉터리다. 각 모드는 새 프로세스에서 실행하고 워밍업을 하지 않는다. 로컬 원본 해상도 PNG와 stdout/stderr는 이 디렉터리에 저장한다.

```bash
OUT="$PWD/outputs/issue8-followup-repro"
export HF_HOME="$OUT/hf"
for cond in long-on-checkpoint long-off short-on-bf16 short-off; do
  step=4
  clip_args=()
  isolation=(--skip-isolation)
  case "$cond" in long-*) step=16;; esac
  case "$cond" in
    long-on-checkpoint) clip_args=(--clip --clip-checkpoint);;
    short-on-bf16) clip_args=(--clip --clip-dtype bfloat16);;
  esac
  if test "$cond" = long-on-checkpoint; then isolation=(--reverse-only); fi
  mkdir -p "$OUT/$cond"
  for mode in b1-2 batch2 b1-5 batch5; do
    /usr/bin/time -v .venv/bin/python -m scripts.anomalyany_batch_audit "$mode" \
      --steps "$step" --iterations 1 "${clip_args[@]}" "${isolation[@]}" \
      --output "$OUT/$cond/$mode" > "$OUT/$cond/$mode.log" 2>&1
  done
  .venv/bin/python -m scripts.anomalyany_batch_audit compare --output "$OUT/$cond"
done
```

CUDA 지원 WSL에서는 각 조건을 별도 프로세스로 실행한다. 아래는 기존 4-step E9 실행의 계측 진입점이다. 저장된 수치는 바이트 단위이고 RSS는 KiB다. CUDA 동기화 후 로딩 타이머를 종료하고, 첫 생성 직전에 peak를 초기화한다. 벤치마크는 기존 CPU 경로와 같은 float32 설정을 사용한다.

```bash
OUT="$PWD/outputs/issue8-cuda-repro"
export HF_HOME="$OUT/hf"
for mode in b1-2 batch2 b1-5 batch5; do
  .venv/bin/python -m scripts.anomalyany_batch_audit "$mode" \
    --device cuda:0 --skip-isolation --output "$OUT/$mode"
done
.venv/bin/python -m scripts.anomalyany_batch_audit compare --output "$OUT"
```

OOM 실험은 CUDA를 사용할 수 있는 격리된 프로세스에서 충분히 작은 모델 배치가 들어가는 프로세스 메모리 비율을 선택하고, 다른 출력 경로에 `batch5 --device cuda:0 --cuda-memory-fraction "$FRACTION" --retry-oom`으로 실행한다. 일반 성능 측정과 분리한다. `attempts`에 실제 실패·성공 크기와 시작 인덱스를 남긴다. 실패한 traceback을 해제하고 CUDA 캐시를 정리한 뒤 연속 구간으로 분할한다. 반환은 전체 성공 후에 이뤄지고, 감사 스크립트의 이미지 디렉터리는 한 번에 게시한다.

### CUDA와 복구 상태

이 WSL 세션의 `nvidia-smi`는 드라이버 통신 오류를 반환했다. 승인된 샌드박스 외부 검사에서는 `/dev/dxg`가 존재했지만 같은 오류가 났다. 현재 저장소 잠금은 CPU용 PyTorch를 사용하며 실제 환경은 `2.5.1+cpu`, CUDA 빌드 없음, `is_available=False`, 장치 0개였다. CUDA 장치명과 총·가용 VRAM, 배치 2·5의 allocated/reserved는 미측정이다. [환경 기록](followup/environment.json)

예외 주입 테스트에서 요청 5건의 호출 순서는 `5 OOM → 2 성공 → 3 OOM → 1 성공 → 2 성공`이었다. 최종 5개 결과의 ID·seed·순서는 처음부터 같은 작은 배치로 실행한 대조와 일치했다. 실패한 호출의 텐서 참조가 캐시 정리 전에 해제됐고, singleton OOM과 다른 예외는 호출자에게 전달됐다. 분할 뒤 후속 호출이 실패한 테스트에서 게시된 파일은 0개였다. **복구 로직 통제 테스트 통과 · 실제 CUDA 할당기 OOM 복구 미검증.** [통제 테스트 로그](followup/retry-test.log)

### 메모리 제약과 수정 전 기록

CLIP float32의 16-step 시도에서 S0020의 단일 PNG를 저장했고, 마지막 활성 step에서 CLIP 손실 0.82524와 보정 성분 L2 0.0006731을 관측했다. 2GiB 스왑이 거의 소진되고 페이징으로 첫 컷에 314.8초가 걸려 두 번째 컷 도중 해당 실험을 중단했다. CUDA OOM은 발생하지 않았다. [float32 단일 컷 기록](followup/float32-clip-pilot.json)

같은 설정으로 CLIP을 bfloat16으로 실행한 첫 단일·배치 시도는 공식 CLIP LayerNorm의 float32 입력과 bfloat16 파라미터가 충돌해 실패했다. LayerNorm 파라미터만 float32로 유지해 짧은 조건을 완료했다. 긴 bfloat16 조건은 이 CPU의 활성 CLIP 단계에서 단일 컷의 진행이 수 분간 정체돼 종료했다. 긴 조건의 최종 재실행은 공식 CLIP float32를 복원하고 vision transformer에 non-reentrant activation checkpointing을 적용했다. SD·CLIP 가중치와 보정식을 유지한 채 중간 활성값을 역전파 시 재계산한다. [수정 전 오류](followup/clip-bfloat16-before-fix.json)

### CPU 단일과 실제 배치 2

아래는 단일 결과 대비 배치 결과의 차이 픽셀 수와 최대 채널 차이다. 4-step의 CLIP 켜짐·꺼짐끼리는 각 모드의 PNG 해시가 같았다. 꺼짐 대조의 S0020·S0021 단일 PNG, 원본, 마스크, 가이드 해시는 위의 b7c5497 기록도 재현했다. 짧은 활성 구간에서는 CLIP이 호출되지 않았다.

| 조건 | S0020 차이 픽셀 / 최대 채널 | S0021 차이 픽셀 / 최대 채널 |
|---|---:|---:|
| 4-step, CLIP 꺼짐 | 0 / 0 | 107 / 1 |
| 4-step, CLIP 켜짐 | 0 / 0 | 107 / 1 |
| 16-step, CLIP 꺼짐 | 14 / 1 | 0 / 0 |
| 16-step, 활성 CLIP | 8 / 1 | 0 / 0 |

활성 CLIP 단일과 배치 2 모두 샘플마다 활성 인덱스 3(DDIM timestep 1)에서 1회씩 호출됐다. 배치 2의 CLIP 보정 성분 L2는 S0020 0.000673219, S0021 0.000692911이었다. 단일에서는 각각 0.000673104, 0.000692793이었다. 16-step 단일 결과에서 CLIP 켜짐과 꺼짐을 직접 비교하면 S0020 11픽셀, S0021 19픽셀이 달랐다. Activation checkpointing을 적용한 S0020 단일 출력의 PNG 해시·CLIP 손실·보정 성분은 이전 float32 단일 컷과 일치했다. 해당 컷의 생성 시간은 314.8초에서 122.7초로 줄었다. 이번 로컬 비교는 재계산과 추가 gradient 계측을 포함하므로 일반 처리량 측정으로 해석하기 어렵다.

활성 CLIP에서 역순 입력 S0021의 PNG 해시는 유지됐다. S0020은 순서 변경만으로 8픽셀이 1단계 달라져 사전에 정한 역순 완전 일치 기준에 **실패**했다. 두 컷 모두 편집 영역 IoU 1.000, 중심 차이 0px, 외부 변경 0px를 유지했다. CLIP은 각 샘플의 RGB 텐서 한 장만 받아 손실 평균이 샘플 사이를 섞지 않는다. 보정 계수 0.1과 latent step size는 단일·배치에서 같고 attention store와 난수 생성기는 샘플별이다. DDIM은 각 호출에서 새 상태를 만들고 업데이트에서 샘플 간 손실을 집계하지 않는다. 역순의 보정 L2가 최대 약 `5.31e-8` 달라지는 것을 관측했다. 차이가 시작된 연산은 확인하지 못했으므로 엄격한 순서 불변으로 판정하지 않는다.

### 활성 CLIP CPU 배치 5

S0020–S0024 다섯 컷을 분할 없이 한 호출에서 생성했다. VAE 입력 `[5,3,128,128]`, 잠재 마스크 `[5,1,16,16]`, CFG UNet `[10,4,16,16]`, DDIM `[5,4,16,16]`, 디코딩 `[5,128,128,3]`을 관측했다. CFG forward 8회, 샘플별 attention 보정 forward 120회, DDIM 업데이트 4회, CLIP 호출 5회였다. 다섯 CLIP 보정 성분 L2는 약 0.000673–0.001085로 모두 0보다 컸다.

단일과의 차이 픽셀은 S0020부터 차례로 **0, 0, 107, 39, 18**이었다. 최대 8비트 채널 차이 1, 편집 영역 IoU 1.000, 중심 오차 0px, 마스크 밖 변경 0px였다. 확대에서 S0022의 밝고 두꺼운 흠집과 S0023의 어두운 홈이 단일과 배치에서 같은 위치와 형태로 보였다. 이 검증은 같은 입력에 대한 외관 비교이며 불량의 절대 품질이나 다중 시점 물리 일관성은 평가하지 않았다. [활성 CLIP 동일 crop 비교](followup/long-on-checkpoint.png)

| 활성 CLIP, 동일 5컷 | 로딩 | 생성 | 프로세스 전체 | Peak RSS |
|---|---:|---:|---:|---:|
| B1 순차 5회 | 18.78초 | 402.75초 | 482.18초 | 6,982,752 KiB |
| 실제 배치 5 한 번 | 19.31초 | 162.63초 | 251.63초 | 6,710,468 KiB |

이 시간은 각 모드 한 번을 측정했으며, CPU 스왑·페이지 캐시와 gradient 계측 비용이 포함된다.

### 전체 CPU 조건 판정

네 조건 모두 실제 배치 2·5가 직접 성공했다. 아래 5컷 비교는 모드별 워밍업 0회이며, 각 조건에서 B1의 단일 편집 5회와 배치 5 한 호출을 별도 프로세스로 측정했다. 배치 5의 차이 픽셀은 S0020–S0024 순서다.

| 조건 | 배치 5 차이 픽셀 | 최대 채널 차이 | B1 / 배치 5 로딩 | B1 / 배치 5 생성 | B1 / 배치 5 Peak RSS (KiB) |
|---|---|---:|---:|---:|---:|
| [4-step·CLIP 끔](followup/short-off.png) | 84 / 113 / 5 / 4 / 7 | 1 | 6.89 / 12.77초 | 76.48 / 72.47초 | 5,930,752 / 5,450,004 |
| [4-step·CLIP 켬](followup/short-on-bf16.png) | 84 / 113 / 5 / 4 / 7 | 1 | 43.70 / 34.09초 | 86.18 / 73.85초 | 6,234,596 / 6,401,700 |
| [16-step·CLIP 끔](followup/long-off.png) | 5 / 0 / 106 / 48 / 15 | 1 | 11.16 / 7.28초 | 130.55 / 105.31초 | 5,447,908 / 6,045,472 |
| [16-step·활성 CLIP](followup/long-on-checkpoint.png) | 0 / 0 / 107 / 39 / 18 | 1 | 18.78 / 19.31초 | 402.75 / 162.63초 | 6,982,752 / 6,710,468 |

모든 단일·배치 비교에서 마스크 밖 변경은 0px, 편집 영역 IoU는 1.000, 중심 차이는 0px였다. [샘플별 PNG 해시, 전체 텐서 shape, CLIP 호출, 성능 수치](followup/cpu-matrix.json) · [모드별 종료 코드](followup/status.log)

| 후속 목표 | 판정 |
|---|---|
| CUDA 배치 2·5와 peak allocated/reserved VRAM | 미검증. CUDA 실행 환경이 없었다. |
| CUDA 배치 5 직접 성공 | 미검증. CPU 배치 5의 직접 성공은 별도 실측이다. |
| CUDA OOM 후 작은 배치 재시도 | 통제 테스트 통과. 실제 CUDA 할당기 OOM 복구 미검증. |
| 16-step 및 활성 CLIP의 단일 대비 동등성 | CPU 배치 2·5 모두 사전 픽셀 기준 통과. |
| 활성 CLIP의 입력 순서 변경 | 출력 순서·마스크 보호 통과. 두 샘플 중 하나의 엄격한 PNG 동일성 실패. |

로컬 원본 해상도 PNG, 실패 로그, 전체 계측 로그는 `outputs/issue8-followup/`에 보존했다. 기존 PR #18에는 먼저 수행한 CPU E9 검증이 병합됐다. 이슈 #8에서 남은 검증은 CUDA의 실제 배치·VRAM, 실제 CUDA OOM 복구 및 활성 CLIP의 엄격한 순서 불변성이다. 다중 시점의 동일 표면 판정은 #3/#4에서 별도로 다룬다.
