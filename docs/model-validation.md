# 모델 실행 검증 및 10품목 미리보기

2026-12-02~03에 검증했다. `whrjsdnr/Uns_Anomaly`의 원격 기본 브랜치 `main`, 커밋 `aca7fbca16f35382171f1ddd1d84aa42b49cc433`에서 시작했다. 작업 트리가 깨끗하고 로컬 전용 커밋이 없어 별도 worktree 없이 `feat/vggt-mast3r-anomalyany-integration`을 만들었다. 원본은 사용자가 지정한 `~/MV/dataset`을 읽기 전용으로 사용한다. 정상 C1~C5 완전 촬영 묶음 14,568세트를 확인했다.

## 모델별 조사와 수정

| 모델 | 기존 실행 경로와 문제 | 보완 | 검증 범위 |
|---|---|---|---|
| VGGT | `probe` → `VGGTGeometry.infer`로 실제 추론 연결. 카메라·원본 깊이는 계산하지만 요약만 출력하고 버렸다. 랜덤 초기 모델과 체크포인트를 중복 할당했다. | 빈 파라미터 초기화, 입력·카메라 검증, 순서 있는 원본 ID/경로, 카메라·깊이·신뢰도·깊이 역투영 3D NPZ 저장. | 실제 CPU 추론 성공. 정상 5장 224px 입력, 약 90초. 원본 1024×1024 깊이 5개와 유한한 카메라·3D 파일을 다시 읽어 확인. 별도 point head 저장이나 메시·물리 단위 보정은 미구현. |
| MASt3R | `probe` → 공식 DUSt3R `inference` → descriptor reciprocal NN. C1과 나머지 네 장의 쌍. resize/crop 역변환은 있지만 대응점과 affine을 저장하지 않았고, 공식 HF 로컬 디렉터리도 받지 못했다. | 공식 `.pth`와 safetensors 디렉터리 로딩, 서브모듈 오류 안내, 유한성·원본 범위 필터, 원본 `(x,y)` 대응점과 변환 메타데이터 저장. | 실제 CPU 추론 성공. 512px 장축, 약 141초, C1→C2~C5 각각 1,563/175/1,486/114개. 직사각형·세로·정사각형 전처리/역변환 회귀 테스트 성공. confidence/RANSAC/표면 필터는 적용하지 않는다. |
| AnomalyAny | `EPFL-IMOS/AnomalyAny`의 고정 guided diffusion 파이프라인을 CPU에 맞춘 실제 단일 시점 경로가 이미 있었다. 입력·latent 마스크 오류가 무거운 모델 로딩 후에야 발견됐고 텍스트 인코더 해제로 한 번만 호출할 수 있었다. | 로딩 전 입력 검증, 실제 native crop 기준 latent 마스크 검증, 명확한 가중치 오류, 체크포인트 해시·정상 프롬프트 기록. 미리보기에서는 텍스트 인코더를 유지해 모델 재사용. | 실제 CPU 추론 성공. 정상 audiojack C1, 원본 128×128 crop, SD 1.5 fp16 파일을 float32로 계산, DDIM 8 중 편집 4단계, 약 200초. 가이드 2,000픽셀 모두 변화, 영역 밖 변경 0. 의미·불량 유형·다중 시점 물리 일관성은 별도 검수 대상. |

`register`는 VGGT와 MASt3R만 연결한다. 같은 정상 제품 `audiojack/OK/S0001/20231021130235`에서 C1 기준 원본 픽셀 재투영 오차 중앙값은 C2 105.68px, C3 623.56px, C4 106.70px, C5 351.79px다. 기본 진단 기준(대응점 16개 이상, 중앙값 8px 이하)을 통과한 쌍은 0/4다. 수치가 유효한 모델 출력이 실제 제품의 정확한 표면 정합을 뜻하지 않는다.

VGGT/MASt3R 결과를 AnomalyAny에 전달하는 실제 실행 경로는 없다. `generate --mode mock`은 해석적 카메라와 픽셀 편집이며, `generate --mode real`은 검증된 표면·GT가 없어 명시적으로 종료한다. 이 경계를 유지하고 별도 `preview` 진입점을 추가했다.

정상 `python -m fiveview register` 진입점에서도 같은 제품 C1~C5를 실제 두 모델로 실행해 정상 종료했다. 모델 로딩·추론은 약 160.6초였고, 원본 순서와 ID, 카메라/깊이 5개·대응점 4쌍의 NPZ 저장 및 재읽기, 모든 배열의 유한성을 확인했다. 위 오차와 0/4 판정이 동일하게 기록됐다.

## 환경과 가중치

- Linux x86-64, Python 3.12.14, PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu, RAM 약 9.7GiB, swap 약 8.9GiB, 사용 가능한 논리 CPU 4개(i5-12400 호스트). `nvidia-smi`가 드라이버 통신에 실패해 사용 가능한 GPU·VRAM을 확인할 수 없었다. 모두 CPU에서 순차 검증했다.
- `uv sync --locked --extra anomalyany`로 기존 잠금 환경을 설치했다. `accelerate==0.34.2`를 VGGT 메모리 절약 로딩에도 사용하도록 공통 의존성으로 옮겼다. 의존성 버전은 기존과 같다.
- 소스·가중치·원본·실험 출력·토큰은 커밋하지 않는다. `third_party/`, `weights/`, `outputs/`는 `.gitignore` 대상이다. 출력 JSON에는 실제 소스 리비전과 체크포인트 SHA-256을 기록한다.

| 모델 | 고정 소스 / 가중치 | 라이선스 확인 |
|---|---|---|
| VGGT | 소스 `a288dd0f14786c93483e45524328726ab7b1b4ce`; `facebook/VGGT-1B` 리비전 `860abec7937da0a4c03c41d3c269c366e82abdf9`; `weights/vggt/model.pt`, SHA-256 `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0` | [소스 라이선스](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/LICENSE.txt)와 [원본 가중치 카드](https://huggingface.co/facebook/VGGT-1B)는 별개다. 사용한 원본 가중치는 CC-BY-NC-4.0이며 상업용 체크포인트와 구분한다. |
| MASt3R | 소스 `f5209afc300cec36239a7ac992263f36847bbba0`, DUSt3R `3cc8c88c413bb9e34c41db0e0eef99c2ee010b12`, CroCo `d7de0705845239092414480bd829228723bf20de`; [공식 HF metric 512](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric) 리비전 `06e7259f34c3060f322df5cb0c7b9094f57e41fc`; safetensors SHA-256 `0a615eb05fa9db654050aa655945ee5696e7c6c1b7f93f1ee8c37249010f6feb` | [코드 CC BY-NC-SA 4.0](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/LICENSE) 및 [가중치 학습 데이터 조항](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/CHECKPOINTS_NOTICE). NAVER 다운로드 서버가 느려 공식 HF 배포본을 사용했다. |
| AnomalyAny | [공식 소스](https://github.com/EPFL-IMOS/AnomalyAny/tree/585198d594582f41442a779dd2f91288066092e7) `585198d594582f41442a779dd2f91288066092e7`. 독자 학습 체크포인트가 아니라 공식 노트북과 같은 SD 1.5 기반. [SD 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) 리비전 `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`, OpenAI CLIP ViT-L/14 SHA-256 `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836` | 고정 소스 트리 루트에 라이선스 파일이 없다. 외부 소스는 재배포하지 않고 로컬에서 실행한다. 기반 SD 카드는 CreativeML OpenRAIL-M, [OpenAI CLIP](https://github.com/openai/CLIP)은 MIT다. |

공식 AnomalyAny의 `env.yml`은 Python 3.10/PyTorch 1.13.1 CUDA/Diffusers 0.21.1 계열이다. 이 저장소는 고정 소스의 CUDA·dtype·마스크·Diffusers 호출 차이를 런타임에 보정하고 Python 3.12/PyTorch 2.5.1 CPU/Diffusers 0.30.3/Transformers 4.44.2 조합으로 검증한다. upstream 소스 자체를 수정하거나 복사해 커밋하지 않는다. 공식 파이프라인의 두 번째 반환값은 이름과 달리 이 경로에서 디코딩된 RGB 텐서이며, 검증된 결함 GT나 다중 시점 결과를 제공하지 않는다.

가중치 다운로드(README의 공식 소스 체크아웃을 먼저 준비):

```bash
uv sync --locked --extra anomalyany
uv run --locked huggingface-cli download facebook/VGGT-1B \
  --revision 860abec7937da0a4c03c41d3c269c366e82abdf9 \
  --include model.pt config.json README.md --local-dir weights/vggt
uv run --locked huggingface-cli download naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric \
  --revision 06e7259f34c3060f322df5cb0c7b9094f57e41fc --local-dir weights/mast3r
uv run --locked huggingface-cli download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14 \
  --include model_index.json README.md 'tokenizer/*' 'scheduler/*' 'feature_extractor/*' \
    text_encoder/config.json text_encoder/model.fp16.safetensors \
    unet/config.json unet/diffusion_pytorch_model.fp16.safetensors \
    vae/config.json vae/diffusion_pytorch_model.fp16.safetensors \
  --local-dir weights/stable-diffusion-v1-5
curl -fL --retry 3 --create-dirs -o weights/ViT-L-14.pt \
  https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt
```

필요한 가중치만 약 11GB다. VGGT·MASt3R·AnomalyAny를 동시에 로드하지 않는다. 10GiB급 CPU RAM과 swap 환경에서 실행했지만 메모리 경합에 따라 시간이 크게 달라진다. GPU는 이 CPU 전용 잠금 환경의 요구 조건이 아니다.

## 재현 명령

기존 출력은 덮어쓰지 않으므로 새 `--output`을 지정한다.

```bash
export REALIAD_DATA_ROOT="$HOME/MV/dataset"
uv run --locked --extra anomalyany python -m unittest discover -s tests -v
git diff --check
uv run --locked python -m fiveview inventory
uv run --locked python -m fiveview probe --model vggt --source third_party/vggt \
  --weights weights/vggt/model.pt --size 224 --views 5 \
  --source-id audiojack/OK/S0001/20231021130235 --output outputs/reproduce-vggt
uv run --locked python -m fiveview probe --model mast3r --source third_party/mast3r \
  --weights weights/mast3r --size 512 --views 5 \
  --source-id audiojack/OK/S0001/20231021130235 --output outputs/reproduce-mast3r
uv run --locked python -m fiveview register \
  --vggt-source third_party/vggt --vggt-weights weights/vggt/model.pt \
  --mast3r-source third_party/mast3r --mast3r-weights weights/mast3r \
  --source-id audiojack/OK/S0001/20231021130235 --output outputs/reproduce-register
```

단일 시점 AnomalyAny에는 C1과 크기가 같은 마스크가 필요하다. 이번 검증은 `mask[570:610,340:390]=255`인 1024×1024 단일 채널 PNG를 `outputs/integration-check/c1-guidance-mask.png`에 만들었다. 이 영역은 사람이 검증한 결함 GT가 아니다. CLIP 토크나이저로 아래 프롬프트의 9번이 `scratch`임을 확인했다.

```bash
uv run --locked --extra anomalyany python -m fiveview probe --model anomalyany \
  --source third_party/anomalyany --weights weights/stable-diffusion-v1-5 --variant fp16 \
  --clip-weights weights/ViT-L-14.pt --mask outputs/integration-check/c1-guidance-mask.png \
  --source-id audiojack/OK/S0001/20231021130235 \
  --prompt 'a photo of an audio jack with a scratch' --token-index 9 \
  --size 128 --steps 8 --native-region --output outputs/reproduce-anomalyany
```

## 서로 다른 10품목 × 5시점의 큰 불량 예시

사용자 요청에 따라 `preview`는 서로 다른 정상 품목 10개를 하나씩 고르고, 각 품목의 원본 NG 목록에서 실제 관측된 HS/ZW/CH/PS/YW 중 하나를 선택한다. 변형·누락 등 새 형상이 필요한 유형을 검증 없이 다중 시점 GT로 내보내지 않는다.

| 품목 | 기존 관측 유형에서 선택한 코드 |
|---|---|
| audiojack | HS 스크래치 |
| bottle_cap | ZW 오염 |
| button_battery | CH 마모 |
| end_cap | PS 손상 |
| eraser | HS 스크래치 |
| fire_hood | ZW 오염 |
| mint | YW 이물질 |
| mounts | ZW 오염 |
| pcb | YW 이물질 |
| phone_battery | PS 손상 |

```bash
uv run --locked --extra anomalyany python -m fiveview preview \
  --data-root "$HOME/MV/dataset" --source third_party/anomalyany \
  --weights weights/stable-diffusion-v1-5 --clip-weights weights/ViT-L-14.pt \
  --products 10 --size 128 --crop-size 256 --steps 4 --edit-fraction 0.25 --foreground-policy dark \
  --output outputs/ten-products-severe
```

초기 예시는 `dark` 정책의 어두운 픽셀 영역을 바탕으로 가이드 위치를 정하고 큰 고대비 2D 외관을 만든 뒤 실제 AnomalyAny가 다듬었다. 흰 배경을 가정하는 초기 정책이 검은 배경도 전경으로 잡을 수 있음을 확인해, 새 실행의 기본값은 테두리 배경색과의 차이를 사용하는 `border`로 보완하고 검은 배경 회귀 테스트를 추가했다. 이미 생성한 예시는 `dark`를 기록하고 재개 시 같은 정책을 보존한다. 어느 정책도 검증된 제품 표면 분할이나 3D 위치를 제공하지 않는다.

256×256 원본 영역을 내부 128×128에서 처리하고 원본 해상도로 복원한다. 짧은 일정은 SD 디노이징 1단계를 실행하며 CLIP 이미지 손실 단계에 도달하지 않아 CLIP 네트워크를 메모리에 로드하지 않는다. CLIP 가중치는 별도로 다운로드하고 8단계 단일 시점 검증에서 사용했다. 큰 변화량은 육안 비교용 조건이며 실제 유형·심각도의 정량 GT가 아니다.

이번 장시간 생성은 첫 10장 저장 후 프로세스가 종료 코드 143으로 중단되어, 결과 검증과 `--resume --max-new-products 2`를 추가해 두 품목씩 이어 실행했다. 재개는 원본 ID·유형·생성 설정·체크포인트를 비교하고, 기존 이미지와 가이드의 크기·마스크·seed·crop·원본 영역 밖 픽셀을 검사한다. 완료된 이미지는 다시 생성하지 않는다. 다음 배치도 위 명령에 `--resume --max-new-products 2`를 붙여 실행할 수 있다.

- `<품목>/C1/image.png` 등: 원본 해상도 생성 이미지 50장. C1~C5 순서, 가이드 밖 원본 픽셀 유지.
- `<품목>/C1/guidance-mask.png`, `guide.png`: 입력 영역과 2D 안내 외관. 마스크는 결함 GT가 아니다.
- `<품목>-five-views.jpg`: 다섯 시점을 한 장에 배치한 품목별 이미지 10장. 빨간 상자는 편집 crop 위치이고 아래는 해당 영역 확대다.
- `overview.jpg`: 10품목 전체 모음. `run.json`과 `product.json`은 원본 ID, 시점 경로, 관측 코드, 실제 프롬프트·토큰·seed·변화량을 기록한다.

**이 결과는 시점별 독립 편집이다.** VGGT/MASt3R 정합이 진단 기준을 통과하지 못해 동일한 3D 결함이 다섯 시점에서 물리적으로 일관된다는 주장을 하지 않는다. `eligible_for_final_dataset=false`, `multiview_consistency_verified=false`로 저장하고 실제 다중 시점 학습용 GT와 분리한다.

회귀 테스트의 fake 모델은 CLI 연결, 원본 좌표·출력 형식, native crop, 잘못된 입력의 조기 실패, 순서와 contact sheet를 검증한다. 이 테스트 통과를 실제 모델 추론 성공으로 집계하지 않는다. 실제 모델 결과는 위 별도 CLI 실행 및 결과 파일 재검사로 확인한다.

## 완료된 산출물 검사

10품목 × C1~C5 총 **50장 생성 완료**. 원본 해상도 PNG 50장을 모두 다시 열어 정상 원본의 해상도, RGB 모드, 단일 채널 0/255 가이드, 시점 순서, 품목별 기존 관측 코드, crop과 seed, 변화 픽셀 수를 검사했다. 가이드 밖 변경은 50장 모두 0픽셀이다. `outputs/ten-products-severe/verification.json`에 원본·생성 이미지 SHA-256과 검사 수치를 기록했다. 이 픽셀 검사는 불량 의미나 물리적 일관성 판정과 구분한다.

품목별 5시점 JPG 10개는 각각 1600×568이며, 전체 모음은 1600×5680이다. `outputs/ten-products-severe.zip`에 이미지·가이드·실행 기록·검사 기록과 다시 검사할 수 있는 `verify_ten_products.py`를 묶었다. 가중치와 변경 없는 원본 데이터셋은 ZIP이나 Git 커밋에 포함하지 않았다.

`python -m unittest discover -s tests -v`의 기존·신규 테스트 **15건 통과**, `git diff --check` 통과. 정상 원본에서 mock 생성도 별도로 3제품/15장 성공했으며 실제 모델 생성 50장과 분리했다. 실제 다중 시점 데이터셋 출고 명령은 정상 CLI에서도 `NotImplementedError`로 종료함을 확인했다.
