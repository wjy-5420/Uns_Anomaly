# Real-IAD 5시점 미관측 불량 데이터셋

실제 제품의 C1~C5를 묶고 C1 표면에서 정의한 결함을 각 카메라로 투영하는 CPU 프로젝트입니다. 실제 모델 검증과 mock 데이터 흐름을 별도 명령으로 실행합니다. 실제 5시점 데이터셋 생성은 제품 표면과 정합 품질을 검증한 뒤 지원할 예정입니다.

대표 ROI → 단일 표면 마스크 투영 → AnomalyAny 순차 생성 경로는 `roi`, `register`, `surface` 명령을 사용합니다. [실제 표본 검증과 재현 명령](docs/fiveview-quality/validation-20261203/README.md)을 확인하세요. 현재 mint·end_cap은 전체 뷰 정합 검증에 실패하여 새 투영 경로의 실제 생성을 차단합니다.

R12는 실제 NG 마스크를 사용한 단일 대상 시점의 클래스 균형 작업을 준비합니다. 실행 명령과 R13 입력 계약은 [R12 문서](docs/fiveview-quality/r12/README.md)에 있습니다.

R13은 R12 작업을 로컬 AnomalyAny CPU Worker에서 실행합니다. [Worker 실행과 결과 검증](docs/fiveview-quality/r13/README.md)을 참고하세요.
R14는 로컬 CPU Worker를 중앙 작업 서버에 연결합니다. [서버 및 팀원 실행 가이드](docs/fiveview-quality/r14/README.md)를 참고하세요.

## 모델별 역할

- **VGGT**는 실제 C1~C5 이미지에서 카메라 파라미터와 깊이를 추정합니다. 이 정보로 한 시점의 제품 표면에 정의한 결함 위치를 다른 시점에 투영할 수 있습니다.
- **MASt3R**는 두 시점에서 서로 대응하는 이미지 특징점을 찾습니다. 이 대응점을 VGGT의 재투영 위치와 비교해 시점 간 정합 오차를 측정합니다.
- **AnomalyAny**는 정상 안내 이미지와 텍스트 프롬프트, 선택적 마스크를 받아 결함 외관을 생성합니다. 공식 구현의 CUDA 고정 부분을 CPU에 맞춘 단일 시점 검증 경로를 제공합니다.

## 설치와 소량 검증

팀 공용 잠금 환경은 Linux x86-64, Python 3.12, PyTorch 2.5.1+cpu입니다.
원본 조사, A/B/C 분할, mock 생성은 이 환경과 로컬 Real-IAD 원본만 있으면 실행할 수 있습니다.

```bash
uv sync --locked
export REALIAD_DATA_ROOT="$HOME/MV/dataset"
uv run --locked python -m fiveview inventory
uv run --locked python -m unittest discover -s tests -v

mkdir -p outputs
uv run --locked python -m fiveview plan --config configs/smoke.toml > outputs/source-plan.json
uv run --locked python -m fiveview generate --mode mock --config configs/smoke.toml \
  --split-plan outputs/source-plan.json --output outputs/smoke --limit-products 3
```

`--data-root`로 환경변수보다 우선하는 경로를 지정할 수 있습니다. `--output`은 새 경로를 사용합니다. mock의 이미지·마스크·라벨과 결과 요약은 `outputs/smoke/mock/` 아래 저장됩니다. `run.json`의 `final_dataset_view_images`는 0입니다.

`output_resolution = "original"`은 C1~C5 각각의 불량 이미지와 GT 마스크를 해당 원본의 가로·세로 픽셀 크기와 방향 그대로 저장합니다. 검출 박스도 원본 픽셀 좌표를 사용합니다. VGGT·MASt3R의 `--size`는 모델 내부 입력 크기입니다.

## 공식 모델 CPU 검증

실제 VGGT·MASt3R를 검증할 팀원은 공식 소스와 가중치를 별도로 준비합니다. 아래 예시에서 `third_party/`는 소스, `weights/`는 가중치를 두는 로컬 폴더입니다. 두 폴더는 Git에서 제외됩니다. 이미 다른 위치에 설치했다면 `--source`와 `--weights`에 해당 경로를 지정하세요. 가중치 출처는 [조사 기록의 모델 표](docs/survey.md#공식-모델-및-라이선스)에 있습니다.

```bash
git clone https://github.com/facebookresearch/vggt third_party/vggt
git -C third_party/vggt checkout a288dd0f14786c93483e45524328726ab7b1b4ce
git clone https://github.com/naver/mast3r third_party/mast3r
git -C third_party/mast3r checkout f5209afc300cec36239a7ac992263f36847bbba0
git -C third_party/mast3r submodule update --init --recursive

uv run --locked python -m fiveview probe --model vggt --source third_party/vggt \
  --weights weights/vggt/model.pt --size 224 --views 5 --output outputs/vggt-probe
uv run --locked python -m fiveview probe --model mast3r --source third_party/mast3r \
  --weights weights/mast3r --size 512 --views 5 --output outputs/mast3r-probe
uv run --locked python -m fiveview register \
  --vggt-source third_party/vggt --vggt-weights weights/vggt/model.pt \
  --mast3r-source third_party/mast3r --mast3r-weights weights/mast3r \
  --output outputs/registration
```

`probe`는 실제 제품 한 세트에서 모델 출력을 검증하고 체크아웃 리비전과 가중치 SHA-256을 출력합니다. `register`는 MASt3R 대응점과 VGGT 재투영 좌표의 오차를 원본 픽셀로 비교합니다. 소량 검증과 출처는 [조사 기록](docs/survey.md), 입력·출력 계약은 [파이프라인](docs/pipeline.md), 작업 분담은 [협업 가이드](docs/team.md)를 참고하세요.

`--output`을 지정하면 `probe.json`과 VGGT 시점별 `C1-geometry.npz` 등, MASt3R 쌍별 `C1-C2-matches.npz` 등을 저장합니다. geometry에는 원본 해상도 깊이·신뢰도, 내부·외부 파라미터와 깊이에서 역투영한 `world_points`가 있습니다. VGGT의 별도 point head 출력이나 실제 단위가 보정된 메시가 아닙니다. 대응점은 `(x,y)` 원본 픽셀 중심 좌표이고, resize/crop affine은 보고서에 남습니다. `register --output`은 두 모델 산출물과 정합 진단을 함께 저장합니다. 기존 출력 경로는 덮어쓰지 않습니다.

전체 Real-IAD 없이 실행하려면 `probe`나 `register`에 `--images image1.png image2.png ...`를 사용하세요. VGGT·MASt3R·register는 2~5장, AnomalyAny는 1장을 받습니다. 지정 순서를 C1~C5로 기록하고, MASt3R는 첫 장과 나머지를 각각 대응합니다. `--views`는 Real-IAD 입력에만 적용됩니다. 임의 이미지는 `source_id=null`과 실제 파일 경로로 기록하며 `--source-id`와 함께 쓸 수 없습니다.

공식 가중치 다운로드, 이번 정상 원본 실행 결과와 재현 명령은 [모델 실행 검증](docs/model-validation.md)에 있습니다. MASt3R는 공식 `.pth` 파일과 공식 Hugging Face의 `config.json`·`model.safetensors` 디렉터리를 모두 지원하며 네트워크 없이 로드합니다. VGGT는 `accelerate`의 빈 파라미터 초기화와 mmap 체크포인트로 중복 모델 할당을 줄입니다.

초기 검증에서 VGGT와 MASt3R의 개별 CPU 추론에 성공했습니다. 실제 제품 한 세트의 정합은 진단 기준을 통과한 쌍이 0/4였고, mock 출력은 A/B/C 각 1세트씩 총 15장을 검증했습니다.

## AnomalyAny 단일 시점 CPU 검증

공식 [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) Diffusers 가중치 디렉터리와 [OpenAI CLIP ViT-L/14](https://github.com/openai/CLIP) 가중치 파일을 로컬에 준비합니다. 아래 명령의 `--variant fp16`은 체크포인트 파일 이름을 선택하며, 모델 계산에는 CPU float32를 사용합니다. `--mask`에는 C1 원본과 크기가 같은 단일 채널 PNG를 지정하고, `--token-index`에는 CLIP 토크나이저에서 결함 단어에 해당하는 인덱스를 지정합니다.

```bash
uv sync --locked --extra anomalyany
git clone https://github.com/EPFL-IMOS/AnomalyAny third_party/anomalyany
git -C third_party/anomalyany checkout 585198d594582f41442a779dd2f91288066092e7
uv run --locked --extra anomalyany python -m fiveview probe --model anomalyany \
  --source third_party/anomalyany --weights weights/stable-diffusion-v1-5 --variant fp16 \
  --clip-weights weights/ViT-L-14.pt --mask /path/to/c1-mask.png \
  --source-id audiojack/OK/S0384/20231021152147 \
  --prompt 'a photo of an audio jack with a scratch' --token-index 9 \
  --size 128 --steps 8 --output outputs/anomalyany-cpu-probe
```

`--size`는 내부 생성 크기입니다. 마스크가 해당 크기의 latent 격자에서 사라지면 더 큰 내부 크기나 가이드 영역이 필요합니다. `image.png`는 C1의 원본 해상도를 복원하고 마스크 밖은 원본 픽셀을 유지합니다. `guidance-mask.png`는 입력 영역이며, 검증된 결함 GT로 사용하려면 별도 검수가 필요합니다. 이 로컬 산업 이미지 검증은 공식 예제처럼 안전 분류기를 로드하지 않으며, CPU 실험에서는 DDIM과 축소된 단계 수를 사용합니다.

공식 가중치로 audiojack S0384의 C1 편집을 CPU에서 검증했습니다. 내부 128×128, 저장 1024×1024에서 가이드 마스크 밖 변경은 0픽셀이었고, 모델 로딩과 생성에는 약 122초가 걸렸습니다. 결과 설정과 픽셀 검사 수치는 출력 폴더의 `probe.json`에 기록합니다.

원본 픽셀 간격으로 결함을 생성하려면 위 명령에 `--native-region`을 추가하세요. 가이드 마스크를 포함하는 `--size × --size` 영역을 원본에서 그대로 잘라 모델에 넣고, 생성 결과를 확대 없이 원본 좌표에 합성합니다. 마스크 전체가 영역 안에 들어가야 합니다. `probe.json`의 `region_xyxy`와 `rgb_resampled`로 크롭 좌표와 리사이즈 여부를 확인할 수 있습니다.

이 방식으로 audiojack S0384의 C1을 다시 검증했습니다. 128×128 원본 영역을 리사이즈 없이 처리해 1024×1024로 저장했고, 마스크 밖 변경은 0픽셀이었습니다. 모델 로딩과 생성에는 약 70초가 걸렸습니다.

`--edit-fraction`은 안내 이미지 편집에 사용할 디노이징 단계의 비율입니다. 기본값은 0.5입니다. 더 높은 값은 더 많은 노이즈에서 편집을 시작합니다. 큰 가이드 영역과 구체적인 결함 프롬프트를 함께 사용하면 비교하기 쉬운 예시를 만들 수 있습니다.

`--guide-image`에 원본 해상도의 RGB 이미지를 지정하면, 가이드 영역에 미리 정의한 결함 형태를 AnomalyAny가 다듬습니다. 마스크 밖은 원본 RGB와 일치해야 하며, 형태를 남기려면 낮은 `--edit-fraction`을 사용합니다.

## 서로 다른 10품목의 큰 불량 미리보기

```bash
uv run --locked --extra anomalyany python -m fiveview preview \
  --data-root "$HOME/MV/dataset" --source third_party/anomalyany \
  --weights weights/stable-diffusion-v1-5 --clip-weights weights/ViT-L-14.pt \
  --products 10 --size 128 --crop-size 256 --steps 4 --edit-fraction 0.25 \
  --output outputs/ten-products-severe
```

각 품목에 실제 관측된 HS/ZW/CH/PS/YW 중 하나를 골라 큰 2D 외관 가이드를 만들고 AnomalyAny가 다듬습니다. 원본 해상도 이미지 50장, 품목별 `*-five-views.jpg` 10장, 전체 `overview.jpg`를 저장합니다. 다섯 시점은 독립 편집이며 물리적 다중 시점 일관성·결함 GT·심각도는 검증되지 않았습니다. 최종 학습용 데이터 집계에서 제외합니다. 설정·제약·산출물은 [모델 실행 검증](docs/model-validation.md)에 기록합니다.

CPU에서 나눠 실행하려면 `--max-new-products 2`를 추가하고, 다음 실행에는 같은 설정에 `--resume --max-new-products 2`를 추가합니다. 재개 시 원본 ID·코드·설정·체크포인트와 저장 이미지·마스크·가이드를 검사하고 완료된 이미지는 재생성하지 않습니다. `run.json`의 `partial`과 `complete`로 완료 여부를 구분합니다.

새 실행은 테두리 배경색과의 차이로 전경 후보를 찾습니다. 제공한 초기 예시의 `--foreground-policy dark`는 어두운 픽셀 기준의 이전 정책이며, 재개 시 기존 정책을 유지합니다. 전경 후보와 가이드 마스크는 검증된 제품 표면 분할이 아닙니다.

## 대량 생성 설정

[규모 설정 템플릿](configs/scale.toml)에 품목별 승인 불량 코드, 가중치, A/B/C의 제품 세트 할당량을 지정합니다. 50,000장 기준 할당량의 합은 A 2,000세트, B 2,000세트, C 6,000세트입니다. `variants_per_source`는 원본당 최대 변형 수이고, 동일 원본 그룹의 모든 변형은 고정 분할을 사용합니다. 데이터셋 품질 검사를 통과한 실제 이미지의 집계는 실제 생성 지원 이후에 시작합니다.
