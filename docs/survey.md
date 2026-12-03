# 로컬 데이터 및 공식 구현 조사

## 저장소와 원본

이 문서는 초기 구현 당시의 조사 기록이다. 당시에는 Git 작업 트리를 확인할 수 없었고, 원본은 인접 `../project/data`에서 읽었다. 인접 `../project`, `../relearn`, `../mv_gan`의 데이터·모델 계약은 참고 자료로만 사용했다. 현재 Git 저장소 및 `~/MV/dataset` 정상 원본으로 다시 실행한 결과는 [모델 실행 검증](model-validation.md)에 별도로 기록한다. 현재 저장소와 상위 디렉터리에 적용되는 `AGENTS.md`는 발견하지 못했다.

로컬 파일 구조는 `품목/품목/OK/S번호/사진.jpg` 또는 `품목/품목/NG/불량코드/S번호/사진.jpg`이다. 품목이 한 번만 나타나는 구조도 읽는다. 파일명의 품목, 번호, 상태·코드, 촬영 시각을 연결 키로 사용하고 중복 없이 C1~C5가 있는 촬영 묶음만 통과시킨다. 기존 GT는 동일 stem의 PNG다. `vcpill/OK/S141`의 폴더 번호는 파일명의 `0141`과 숫자로 일치한다. `fire_hood`의 S0131·S0132는 로컬 MV Release v2의 `validation/filename_class_resolution.csv`에서 확인한 예외로 두 촬영 묶음의 공식 매핑 QS를 사용했다.

### 원본 가용 수량

아래의 정상·불량은 **완전한 5시점 촬영 묶음**이다. 불량 GT 5개는 파일 존재 기준이며 별도 전수 디코딩 또는 사람 검수는 하지 않았다. 78,210개 불량 제품 시점 중 26,881개는 PNG가 없다. 촬영 시점의 정상/불량은 PNG가 없다는 이유만으로 추정할 수 없다.

| 품목 | 정상 | 불량 | 불량 GT 5개 | 원본 유형 |
|---|---:|---:|---:|---|
| audiojack | 493 | 517 | 111 | BX, HS, QS, ZW |
| bottle_cap | 492 | 511 | 211 | AK, HS, QS, ZW |
| button_battery | 483 | 517 | 351 | AK, CH, HS, ZW |
| end_cap | 482 | 520 | 378 | HS, PS, QS, ZW |
| eraser | 492 | 521 | 178 | AK, HS, QS, ZW |
| fire_hood | 501 | 504 | 161 | AK, HS, QS, ZW |
| mint | 334 | 727 | 135 | QS, YW, ZW |
| mounts | 499 | 511 | 151 | AK, QS, ZW |
| pcb | 493 | 509 | 395 | HS, QS, YW, ZW |
| phone_battery | 483 | 517 | 164 | AK, HS, PS, ZW |
| plastic_nut | 502 | 500 | 90 | AK, HS, QS, ZW |
| plastic_plug | 485 | 514 | 39 | AK, HS, QS, ZW |
| porcelain_doll | 483 | 517 | 71 | CH, HS, ZW |
| regulator | 498 | 522 | 61 | AK, HS, QS, ZW |
| rolled_strip_base | 497 | 513 | 483 | AK, QS, ZW |
| sim_card_set | 498 | 508 | 348 | CH, HS, ZW |
| switch | 492 | 518 | 99 | HS, QS, ZW |
| tape | 500 | 520 | 101 | HS, PS, QS, ZW |
| terminalblock | 487 | 523 | 306 | AK, QS, ZW |
| toothbrush | 489 | 512 | 289 | CH, QS, ZW |
| toy | 499 | 506 | 318 | AK, HS, QS, ZW |
| toy_brick | 496 | 506 | 208 | AK, HS, QS, ZW |
| transistor1 | 497 | 503 | 202 | BX, QS, ZW |
| u_block | 499 | 499 | 50 | CH, HS, QS, ZW |
| usb | 492 | 518 | 228 | BX, HS, QS, ZW |
| usb_adaptor | 461 | 542 | 144 | AK, CH, HS, ZW |
| vcpill | 504 | 501 | 153 | AK, HS, QS, ZW |
| wooden_beads | 435 | 566 | 82 | AK, HS, QS, ZW |
| woodstick | 501 | 500 | 104 | AK, HS, QS, ZW |
| zipper | 501 | 500 | 370 | BX, PS, QS, ZW |
| 합계 | 14,568 | 15,642 | 5,981 | 8 |

시드 42와 A/B/C 비율 20/20/60을 적용하면 15,181개 보수적 분할 그룹에서 정상 촬영 묶음은 각각 2,910/2,922/8,736세트다. 클래스 제약과 거부율을 적용하기 전 수량은 목표 2,000/2,000/6,000을 넘는다. 과거 학습 원본을 제외한 뒤의 수량, 품목별 물리 적합성, 실제 품질 통과율은 미확인이다.

## 기존 학습·로더

- `../project/hvq_trans_report.md`에는 승인 Crop으로 30품목별 HVQ-Trans 실행이 기록돼 있다. `../project`의 Release v2는 train에서 정상 OK 50,930건을 이상 탐지 학습 적격으로 분류한다. 보고서의 개별 체크포인트가 사용한 정확한 이미지 목록은 확인하지 못했다.
- `../project/scripts/remote_training/worker.py`는 MV Release v2의 D1 검출 로더를 사용한다. Release v2 `annotations/defect_boxes.csv` train 항목에 AK·BX·CH·HS·PS·QS·YW·ZW가 모두 존재한다. 전달받을 기준 RT-DETR 체크포인트와 그 학습 manifest의 짝은 확인하지 못했다. 분할과 라벨은 준비하되 신규 유형이라고 확정하지 않는다.
- `../relearn`의 RT-DETRv2 어댑터는 원본 XYXY를 데이터 변환 이후 정규화 CXCYWH로 바꾼다. 이 저장소의 141클래스 검증 사전 예시는 비어 있다. 이번 산출물은 검증 사전이 있는 MV Release v2 D1 8종과 COCO 형식을 따른다.

## 공식 모델 및 라이선스

| 모델 | 확인한 입출력 및 CPU 조건 | 출처 |
|---|---|---|
| VGGT | RGB [S,3,H,W], [0,1] → pose encoding, 깊이 및 신뢰도. 공식 pose decoder로 내부·외부 파라미터 추출. CPU float32. 공식 원본 연구용 체크포인트와 상용 공개 체크포인트의 조항은 각각 확인이 필요하다. | [공식 구현 및 라이선스](https://github.com/facebookresearch/vggt) · [실험 가중치](https://huggingface.co/facebook/VGGT-1B) |
| MASt3R | [-1,1] 정규화 RGB 두 장 → 시점별 `desc`. 상호 최근접점에서 2D 대응을 얻는다. 공식 DUSt3R/CroCo 서브모듈은 CUDA RoPE 확장이 없으면 PyTorch 구현으로 실행한다. 코드는 CC BY-NC-SA 4.0이며 체크포인트는 별도 NOTICE를 따른다. | [공식 구현](https://github.com/naver/mast3r) · [가중치](https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth) · [체크포인트 NOTICE](https://github.com/naver/mast3r/blob/main/CHECKPOINTS_NOTICE) |
| AnomalyAny | 한 장의 정상 안내 이미지, 프롬프트, 토큰 인덱스 및 선택적 마스크 → 생성 이미지와 latent. 공식 마스크 경로의 `read_mask`에 `.to('cuda')`가 있고 가이드 이미지 latent·noise 경로에도 CUDA가 고정되어 있다. CPU 공식 경로와 다중시점 형태·검증 GT 출력은 제공되지 않는다. 확인한 커밋 루트에 코드 라이선스 파일이 없으므로 재배포 권한과 기반 SD 체크포인트의 사용 조건을 별도로 확인해야 한다. | [공식 구현](https://github.com/EPFL-IMOS/AnomalyAny) · [공식 가이드 소스](https://github.com/EPFL-IMOS/AnomalyAny/blob/585198d594582f41442a779dd2f91288066092e7/clip_pipeline_attend_and_excite.py) |
| Real-IAD | 공식 데이터 카드는 연구용, CC BY-NC-SA 4.0으로 표기한다. | [공식 데이터 카드](https://huggingface.co/datasets/Real-IAD/Real-IAD) |

## CPU 검증 기록

- Python 3.12.3, uv 0.12.8, 잠금 환경 PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu. `uv sync --locked` 성공.
- 공식 VGGT-1B에서 A 분할의 정상 audiojack 한 제품의 C1~C5 입력 224px로 CPU 추론 성공. 5개의 1024×1024 깊이와 카메라 파라미터가 유한하고 깊이가 양수임을 검증했다. 로드와 추론은 약 43초였다. 소스 `a288dd0f14786c93483e45524328726ab7b1b4ce`, 가중치 SHA-256 `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0`.
- 공식 MASt3R metric 체크포인트에서 같은 제품의 C1과 C2~C5를 각각 대응했다. 입력 장축 512px에서 유효한 상호 대응점은 1,563/175/1,486/114개였고 로드와 네 쌍의 추론에 약 89초가 들었다. 소스 `f5209afc300cec36239a7ac992263f36847bbba0`, 가중치 SHA-256 `e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2`.
- A 분할 audiojack의 실제 정합 진단에서 C1 기준 재투영 오차 중앙값은 C2 105.7px (1,563개), C3 623.6px (175개), C4 106.7px (1,486개), C5 351.8px (114개)였다. 진단 기준(16개 이상, 중앙값 8px 이하)을 통과한 쌍은 0/4였다. 실제 모델의 개별 CPU 추론 성공과 별도로, 이 값은 결함 주변의 최종 투영 품질 판정에 충분하지 않다.
- 수정 전 AnomalyAny 소스 `585198d594582f41442a779dd2f91288066092e7`의 공식 `read_mask`를 CPU PyTorch에서 호출했을 때 CUDA 오류가 발생했다. 로컬 CPU 어댑터는 공식 체크아웃을 유지하고 실행 시 장치·dtype, 실제 latent 크기에 맞는 마스크, CPU 난수와 Diffusers 호출 규약을 보정한다. 텍스처 손실을 쓰지 않는 이 경로에서 미사용 RN50의 자동 다운로드도 제거했다.
- AnomalyAny CPU 검증은 Stable Diffusion 1.5 리비전 `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`의 fp16 파일과 OpenAI CLIP ViT-L/14를 float32로 실행했다. audiojack S0384의 C1에서 내부 128×128, DDIM 8 스케줄 중 4개 가이드 단계, seed 42, 반복 1회로 실행했다. 모델 로딩과 생성은 약 122초였다. 저장 PNG를 다시 읽어 1024×1024, 가이드 밖 변경 0픽셀, 가이드 안에서 RGB 채널 변화량이 2 이상인 12,121픽셀을 확인했다. 메모리 사용을 줄이기 위해 프롬프트 인코딩 후 텍스트 인코더를 해제한다. 이 검증은 단일 시점의 실행과 픽셀 범위를 확인한 결과다.
- 실제 audiojack 원본의 A/B/C 각 1세트에서 mock 15장을 생성했다. 저장물을 다시 열어 RGB 변화와 GT가 15장 모두 일치하고 C2가 원본 방향이며 C5의 GT가 0이고 원본 그룹을 교차 사용하지 않음을 확인했다. 구조 테스트 3건도 통과했다. 실제 생성 집계는 0장이다.
