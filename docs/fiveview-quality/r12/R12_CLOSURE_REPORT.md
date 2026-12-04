# R12 연구 종료 보고서

최종 로컬 패키지는 `outputs/r12-archive-first/`에 있다. 실제 Real-IAD NG 마스크로 정상 촬영 세트에서 한 시점의 결함 생성 작업을 준비했다. 모든 작업은 C1–C5 원본 다섯 장을 참조한다. 물리적 가시성 상태는 `UNVERIFIED_SINGLE_VIEW_CANDIDATE`다.

## 기존 연구 감사

| 단계 | 실제 검증 |
| --- | --- |
| R10 | 30종, 완전 촬영 세트 30,210개, 그중 정상 14,568개. PNG 51,329개와 유효 특성 행 51,295개를 경로로 대조했다. 기록 밖 34개 PNG는 모두 빈 마스크였다. 단일 양성 관측 3,472세트와 위치 후보 107개를 재집계했다. |
| R11 배치 | 매니페스트 907행, 배치 PNG 790개, 해당 행의 파일 누락 0개, 배치 미확보 117개. 초기 배치는 경량 OpenCV 축소 검사와 색상 기반 근사 전경 검사를 사용했다. |
| R11 Diffusion | 기존 25개 중 저장 결과 22개를 재검증했다. 대상 마스크 외부 변경은 0픽셀이었고 각 결과의 네 시점 JPG는 바이트 단위로 동일했다. 추론 시간 중앙값은 33.58초였다. 기록상 실패 3개에서 실제 AnomalyAny Latent 소실을 재현했다. |
| R12-A/B | 기존 후보 3,414개 모두 해시, 형상, 전경, Crop 및 실제 AnomalyAny 사전 검사를 통과했다. 기존 탈락 410개 중 Latent 소실 298개, 전경 88개, 면적비 14개, Crop 10개였다. |
| R12-D1 | 1,142행 모두 검증했다. 21개 품목이 50개에 도달했고 9개 품목에 358개가 부족했다. |
| R12-D2 | 기존 프로세스가 종료된 뒤 1,459행, PNG 1,459개, 고유 ID 1,459개를 대조했다. D1 1,142행과 복사 PNG가 일치했고 추가 317행 모두 검증했다. Zipper 9개에서 멈춰 41개가 부족했다. |

연구 스크립트는 `outputs/gpt-surface-research/scripts/`에 보존했다. R10은 원본 마스크 특성을 기록한다. R11은 형상을 후보 위치로 옮기고 대표 작업을 추론했다. R12-A/B는 제한된 affine 증강과 실제 AnomalyAny 사전 검사를 결합했다. R12-D1은 증강 마스크와 다른 정상 촬영 세트를 조합했다. R12-D2는 실제 NG 관측 위치에서 부족량을 보완했다.

초기 통합 감사에서는 회전 검사의 패딩 때문에 OpenCV 경계 반올림이 달라져 D1 5건이 잘못 거부됐다. 변환한 픽셀 영역의 경계를 별도로 검사하고 원본 좌표에서 affine 결과를 비교하도록 수정했다. 수정 후 D1 1,142개와 A/B 3,414개가 모두 통과했다.

## 통합 작업 수량

30개 클래스 × 50개, 총 1,500개를 준비했다. PNG와 고유 작업 ID도 각각 1,500개다. D1 1,142개와 D2 추가 317개를 모두 보존했다. D2가 끝나기 전에 다른 출력 경로에서 만든 탐색 패키지에서 zipper의 부족분 41개만 가져왔다.

| 클래스 | D1 | D2 추가 | 통합 추가 | 최종 |
| --- | ---: | ---: | ---: | ---: |
| button_battery | 0 | 50 | 0 | 50 |
| rolled_strip_base | 0 | 50 | 0 | 50 |
| sim_card_set | 23 | 27 | 0 | 50 |
| switch | 24 | 26 | 0 | 50 |
| toothbrush | 0 | 50 | 0 | 50 |
| toy | 0 | 50 | 0 | 50 |
| transistor1 | 9 | 41 | 0 | 50 |
| woodstick | 36 | 14 | 0 | 50 |
| zipper | 0 | 9 | 41 | 50 |
| 나머지 21개 품목 | 각 50 | 0 | 0 | 각 50 |

나머지 품목은 audiojack, bottle_cap, end_cap, eraser, fire_hood, mint, mounts, pcb, phone_battery, plastic_nut, plastic_plug, porcelain_doll, regulator, tape, terminalblock, toy_brick, u_block, usb, usb_adaptor, vcpill, wooden_beads다.

| 분류 | 작업 수 |
| --- | --- |
| 결함 유형 | AK 233, BX 15, CH 93, HS 315, PS 52, QS 291, YW 30, ZW 471 |
| 대상 시점 | C1 87, C2 371, C3 342, C4 463, C5 237 |
| 위치 근거 | A 1,216, B 57, C 227 |
| 원본 NG 마스크 | 고유 900개. 1회 사용 534개, 2회 132개, 3회 234개 |
| 정상 촬영 세트 | 고유 1,467개. 1회 사용 1,435개, 2회 31개, 3회 1개 |
| 대상 정상 이미지 | 고유 해시 1,500개. 대상 이미지 재사용 0건 |

촬영 세트 32개가 신규 1회 상한을 넘는 것은 보존한 D1에서 발생했다. 신규 작업에는 기본 상한을 적용했다. 통합한 zipper 41개 중 37개는 관측 위치에서 반경 64픽셀 이내의 다른 위치에 전체 마스크를 배치했다. Zipper의 최종 시점은 C1 10개, C2 15개, C3 3개, C4 22개다. 전체 품목의 근거와 적용 좌표는 매니페스트와 검수 이미지 30개에 있다. 이번 실행에서 새 Diffusion 모델 호출과 생성 RGB는 각각 0건이다.

## 제외 및 분할

D2의 zipper 후보 검토 기록에는 유효 정상 배치를 못 찾은 소스 1,719개가 있다. 탐색 패키지의 zipper 재개에서는 근사 전경 내 적합한 위치를 찾지 못한 후보 배치 12,377회와 유효 배치가 없었던 소스 검토 101회를 기록했다. 최종 패키지는 정상 세트 재사용 상한과 충돌한 가져오기 후보 두 개를 제외했다. 배치 시도, 후보, 최종 매니페스트 행의 집계 단위는 각각 다르다.

팀 노트북 분할은 151,050개 이미지 중 Train 105,735, Validation 22,655, Test 22,660으로 표기돼 있다. 동일 capture ID가 여러 분할에 걸친 건수는 0이었다. 품목과 serial을 보수적으로 묶으면 3,392개가 교차했다. 해당 값은 물리 개체 식별자를 대신하지 않는다. 공식 분할의 로컬 원본은 확인되지 않았고 준비 작업 1,500개는 모두 `UNFILTERED_EXPLORATORY`다. 학습 승인 작업은 0개다.

## 실행 및 인계

Python 3.12.14 CPU 환경에서 실행했다. 최종 통합 명령은 아래와 같다. 원본 D2가 완료되기 전에 만든 탐색 패키지는 `outputs/r12-final/`에 별도 보관했다. 재개 시 사용할 기존 패키지는 CLI의 `--output`으로 선택한다.

```bash
cd ~/Uns_Anomaly/outputs/r12-integration-worktree
r12_python=~/Uns_Anomaly/.venv/bin/python
r12_common=(--dataset ~/MV/dataset --research-root ~/Uns_Anomaly/outputs/gpt-surface-research)
"$r12_python" -m fiveview.r12 audit "${r12_common[@]}" --output ~/Uns_Anomaly/outputs/r12-completed-legacy-audit
"$r12_python" -m fiveview.r12 run "${r12_common[@]}" --output ~/Uns_Anomaly/outputs/r12-archive-first \
  --carry-manifest ~/Uns_Anomaly/outputs/r12-final/job_manifest.jsonl
"$r12_python" -m fiveview.r12 validate "${r12_common[@]}" --output ~/Uns_Anomaly/outputs/r12-archive-first --resume
```

새 출력 디렉터리에서는 위 통합 또는 [일반 재현 명령](README.md)을 사용한다. 이미 사용 중인 출력 디렉터리의 후속 실행에는 `--resume`을 지정한다. [R13 CPU Worker 입력 계약](R13_CPU_WORKER_HANDOFF.md)은 입력 검증, CPU 설정, 네 시점의 바이트 보존과 모델 출력 점검을 정의한다.

| 실행 | 소요 시간 | 최대 RSS |
| --- | ---: | ---: |
| 완료된 레거시 감사 | 167.67초 | 569,356 KiB |
| 최종 통합 | 97.52초 | 568,756 KiB |
| 최종 독립 검증 | 78.32초 | 562,936 KiB |

감사와 통합 실행에서 프로세스 단위 swap은 0회로 기록됐다. 최종 독립 검증에서 유효 1,500건, 실패 0건을 기록했다.

| 품목당 목표 | 전체 누적 목표 | 추가 필요 | 재사용 상한 기준 최소 미사용 NG 마스크 | 추가 정상 촬영 세트 | Dry-run |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 3,000 | 1,500 | 217 | 1,500 | 8.17초 |
| 200 | 6,000 | 4,500 | 1,110 | 4,500 | 8.61초 |
| 300 | 9,000 | 7,500 | 2,100 | 7,500 | 8.78초 |

세 Dry-run에서 후보 수만으로 확정되는 부족 클래스는 없었다. 첫 사용 마스크를 우선하므로 다양성 목표는 추가 작업 수만큼의 서로 다른 마스크다. 표의 최소 마스크 수는 이미 쓴 마스크의 남은 슬롯과 마스크당 최대 3회 정책을 반영한다. 실제 전경, Latent 및 시점별 배치 성립 여부는 각 Tier의 추가 실행에서 검증해야 한다.

## 종료 판정

| 항목 | 판정 | 근거 |
| --- | --- | --- |
| 코드 통합 및 R13 계약 | PASS | CPU CLI와 `r12.job.v1` 매니페스트, 기존 및 신규 회귀 테스트 77개 통과 |
| 레거시 감사와 기존 작업 보존 | PASS | D2 1,459건의 ID 전부 유지, D1 복사 해시 1,142건 일치 |
| 30개 품목 × 50건 | PASS | PNG와 고유 ID 각 1,500건, 모든 품목 부족 0건 |
| 경로·해시·중복·Crop·Latent 검증 | PASS | 독립 검증 유효 1,500건, 제외 0건 |
| 재개 | PASS | 72.51초. 재개 전후 SHA-256 `bd139ad2d4c87450fd7be0a9868cd1059a99141028f00e8fa6ddfc890b1052b4` 일치 |
| 100/200/300 확장 계획 | PASS | 후보 재고 기반의 실제 Dry-run 세 건 완료 |
| 상위 Tier 실배치 및 신규 Diffusion | NOT_RUN | 50건 패키지와 R13 작업 계약까지 검증 |
| 학습 데이터 승인 | BLOCKED | 공식 분할 미확인, 승인 산출물 0건 |

`compileall`, `tabnanny`, `git diff --check`와 스테이징된 diff 검사를 통과했다. 최종 로컬 패키지의 `contact_sheets/index.html`, `legacy_and_final_class_counts.csv`, `validate_50_receipt.json` 및 `carry_import_exclusions.csv`에서 결과를 다시 확인할 수 있다.
