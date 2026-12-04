# 실제 NG 위치로부터 국소 가시성 ROI 찾기

## 결과

7품목에서 14개 기본 후보를 선정하고, mint·end_cap·woodstick·usb_adaptor의 8개 슬롯에서 같은 hotspot의 내부 표면 예시를 다시 찾았다. 기본 및 대체 실행을 합해 22회 후보를 검사했으며, 다른 실제 NG 촬영 세트로 교체할 수 있었던 슬롯은 4개였다. 수치상 정상 표면 이전은 기본 후보 3개, 대체 후보 0개다. 다섯 시점을 모두 해소한 실제 Exclusive ROI와 Shared ROI는 각각 0개다. end_cap의 기존 Partial Shared Evidence 1건과 나머지 시점의 미확인을 회귀 기준으로 유지했다.

이번에 신규 AnomalyAny 호출 0회, 신규 실제 생성 이미지 0장, 승인 데이터셋 패키지 0개다. 비가시 시점 원본 보존을 새 실제 패키지로 측정할 전제도 확보되지 않았다. 기존 end_cap의 합성에서 마스크·ROI 외 변경 0은 재현했다. 이 값은 비가시 시점 전체를 검증했다는 뜻으로 사용하지 않는다.

## A. 위치 후보 선택

전체 Real-IAD 대조 결과를 재사용했다. 촬영 rig와 캐시 쌍이 같은 C2를 기준으로 eraser, mint, end_cap, audiojack, woodstick, usb_adaptor, mounts를 선택했다. 마지막 두 품목은 이전 다섯 품목 외의 비교군이다. 품목×코드별로 원본 영상에서 양성 중심을 정규화해 32×32 histogram에 넣고 Gaussian σ 1.3으로 완화했다. 각 peak의 정규화 반경 0.075 내 관측 수를 계산하고 반경 0.11에 속하는 다음 후보를 억제했다. 원래 양성 PNG에서 중심 반경 52px 안쪽의 형상만 연구 패치로 사용했다. 경계까지 거리는 당시에 계산한 NG 전경 제안 기준이며 실제 제품 ROI의 검수값과 구분했다.

점수 = **0.65 × min(지지 수 / 30, 1) + 0.35 × (국소 지지 수 / 동일 품목·코드·C2의 양성 수)**. 후보 순위에는 승인된 가시성 값을 넣지 않았다. 검증된 split이 없는 서술 통계를 생성 정책으로 사용하지 않았다. [주석 의미](annotation_semantics_report.md) · [기본 순위](evidence/candidate_roi_ranking.csv) · [대체 순위](evidence/interior_replica_ranking.csv)

## B. 정상 제품 표면 이전

제품 bbox 정규화, 외곽선 최근접 반복 정렬, OpenCV SIFT affine, bbox 초기화 ECC, 국소 homography, MASt3R homography를 비교했다. NG 결함 마스크와 6px 팽창 영역을 대응점 탐색의 평가 대상에서 제외했다. SIFT는 원본 영상의 32px 타일로 fit와 holdout을 분리했다. 대상 ROI 침범 0, 면적비 0.4–2.5, 전체 P90 ≤12px, 후보를 둘러싼 국소 대응 4개 이상, 국소 P90 ≤8px를 수치 스크린으로 사용했다. 경계·ROI 후보에서 떨어진 국소 대응이 부족하면 이전의 수치 승인도 보류했다. 원본 NG RGB는 정렬 참조 및 검수용으로만 사용했다. 대상 영상에 변환한 데이터는 이진 마스크다.

첫 비교에서 마스크 14개 중 8개는 전경 제안 지원 부족으로 초기 차단됐다. 남은 6개에서 SIFT 평가만 썼을 때 6개 방법 모두 0/6이었다. 두 번째 비교에서는 외곽선으로만 추정한 bbox·윤곽 변환의 독립 평가에 내부 MASt3R를 추가했다. 외곽선에서 8px 이상 떨어진 내부 점만 평가했고, SIFT가 충분한 경우에는 이 평가로 실패를 덮지 않았다. 수치 기준은 그대로 유지했다.

| 방법 | 기본 후보 재평가 | 내부 대체 예시 |
| --- | ---: | ---: |
| Bbox | 2/6 | 0/4 |
| 윤곽 | 3/6 | 0/4 |
| SIFT affine | 0/6 | 0/4 |
| ECC | 0/6 | 0/4 |
| 국소 homography | 0/6 | 0/4 |
| MASt3R homography | 0/6 | 0/4 |

후속 대체 시도는 같은 분포 peak의 다른 양성 원본을 살폈다. 후보 전체의 전경 여유가 8px 이상인 원본을 먼저 선택했다. mint·usb_adaptor에서 각 두 번 다른 원본을 골라 수치 평가까지 갔지만 승인 기준을 통과하지 못했다. end_cap·woodstick은 조사한 인접 예시에서 해당 여유를 갖춘 대안이 없었다. 이 결과는 진짜 제품 표면이 없다는 증명이 아니며 전경 제안과 후보 선택의 한계다. [기본 정렬 수치](evidence/alignment_methods.csv) · [대체 정렬 수치](evidence/interior_alignment_methods.csv)

| 후보 | 같은 코드·시점의 국소 지지 수 | 선택 방법 | 국소 P90 | 대상 마스크, ROI 침범 |
| --- | ---: | --- | ---: | ---: |
| eraser-01 | 29 | 윤곽 | 5.77px | 1,345px, 0px |
| audiojack-02 | 27 | 윤곽 | 5.74px | 620px, 0px |
| mounts-01 | 43 | 윤곽 | 1.97px | 864px, 0px |

C단계에서 eraser HS는 이전한 위치에 기존 E13 calibration의 가이드와 정규 마스크를 다시 만들었다. 따라서 이전된 NG 마스크 1,345px와 검증에 사용한 E13 마스크 3,054px는 다르다. 코드의 기존 생성 설정은 변경하지 않았다.

## C–E. 국소 기하와 독립 검수

의미 있는 이전을 얻은 세 후보의 깊이에서 국소 평면을 평가했다. VGGT 깊이·카메라의 위치·깊이 일관성, MASt3R 대응, 별도 SIFT 기반 등록 게이트를 유지했다. 동일 후보의 12개 대상 뷰에서 국소 homography도 별도로 적합하고 별도 holdout의 ROI·오차·지지 점 수를 평가했다. **0/12**가 숫자 검사를 통과했다. 곡면이거나 거친 국소 표면은 3D 깊이의 정·역투영을 사용한다. end_cap의 다섯 카메라 캐시에서는 국소 평면 조건이 충족되지 않아 dense depth로 평가했다. 별도 보정된 기존 C2/C4의 승인 pair 좌표계를 다른 세 카메라에 합쳐 사용하지 않았다. 국소 삼각 mesh는 이번 연구에 사용하지 않았다.

| 후보 | C1 | C2 | C3 | C4 | C5 | 기준 마스크 미확인 픽셀 |
| --- | --- | --- | --- | --- | --- | ---: |
| eraser-01 | U | V | U | U | U | 3,054 |
| audiojack-02 | U | V | U | U | U | 620 |
| mounts-01 | U | V | U | U | U | 864 |
| 기존 end_cap pair | U | V | U | V | U | 다른 3뷰 미확인 |

V는 확인된 기준 영상 또는 기존 검수 pair의 가시 지지다. U는 미확인이다. 원시 투영에서 화면 밖 또는 전방 깊이가 보이는 수치가 있어도 해당 카메라의 독립 동일 면 및 시야 근거가 부족하면 U로 남긴다. 모든 대상 상태는 별도로 등록 상태와 함께 저장한다.

- **eraser** C1의 수치상 투영은 화면 밖이고, C4의 깊이는 지지가 없다. 독립 카메라·표면 근거가 없어 전체 화면 밖 판정에 쓰지 않았다.
- **audiojack** C4는 전역 자세가 통과했지만 패치 주변의 독립 대응이 부족했다. 같은 제품의 다른 부분에 대한 좋은 전역 적합을 이 옆면의 가시성으로 전환하지 않았다.
- **mounts** C3·C4·C5에서 864픽셀의 예상 깊이보다 가까운 표면 표본이 나왔지만 등록이 실패했다. 검수 우선순위가 높은 Exclusive **후보**이고 가림 판정은 아니다.
- **mint·end_cap·woodstick**에서는 실제 NG 패치의 전경 지원과 형태 차이가 주요 B단계 제약이었다. 윤곽에 가까운 결함의 경우 단순 전경 제안이 문제일 수 있으므로 실제 가려짐 또는 물리적 표면 부재로 판정하지 않았다.
- **end_cap 회귀**는 기존 수동 기준점에 대해 C2→C4 오차 0.414px, 양쪽의 부분 공유 지지 748픽셀, C4 직접 잔차 전달 676픽셀, 마스크와 ROI 밖 변경 0을 재현했다. 표면 패치의 다섯 카메라 재실험은 C1·C3·C5의 독립 증거를 확보하지 못했다. [기하 수치](evidence/geometry_metrics.csv) · [기존 수동 기준점](evidence/historical_end_cap.json) · [실제 5뷰 부분 공유 오버레이](evidence/endcap-partial-shared.jpg)

로컬 `review.html`은 C1–C5 실제 원본 및 overlay와 상태를 동시에 표시한다. 파랑 Exclusive, 노랑 Shared, 주황 부분 공유, 회색 Unknown, 빨강 실패를 사용한다. 실제 승인 Exclusive/Shared가 없어 파랑과 노랑은 범례에만 나타난다. 모든 수동 표시가 실제 픽셀 좌표로 저장된다. 각 랜드마크 ID는 fit 또는 evaluation 한 가지 역할만 갖고, 같은 위치를 양쪽 역할에 제출하면 거부한다. 사람이 직접 검수한 신규 점은 0개다. worksheet에 추가한 evaluation 점은 기존 카메라의 reprojection만 측정한다. 수동 제출 또는 사진만으로 가림을 승인할 수 없다.

검수 우선순위는 **audiojack C2/C4의 후보 주변 동일 특징점**, **mounts C3/C4/C5의 독립 카메라와 가림 경계**, **기존 end_cap C1/C3/C5의 다른 각도 관측 증거**다. 실제 이미지를 열어 `Reviewer`, 식별 가능한 랜드마크 ID와 역할을 선택하고 시점을 클릭한 뒤 JSON을 내려받는다. 가림이나 화면 밖을 적으려면 독립 근거 참조를 요구한다.

```bash
python -m scripts.candidate_landmark_review "$OUT"
python -m scripts.candidate_landmark_review "$OUT" --review "$USER_JSON" \
  --data "$DATA" --camera-cache "$CACHE"
```

## F–G. 생성과 템플릿 차단

실제 ROI와 5뷰 검수가 확정된 후보가 없어서 모델·데이터셋 게이트를 실행하지 않았다. 빈 실제 제출 목록으로 데이터셋 검사기를 실행해 승인 0개를 별도로 확인했다. 템플릿 생성 및 일반화 시험은 승인된 ROI와 복수 정상 개체 확보 이후의 작업이다. 과거 부분 공유를 재사용한 새 이미지 추론이나 템플릿 승인은 없다.

## 재현과 자원

```bash
python -m scripts.visibility_candidate_research --data "$DATA" \
  --manifest "$PREVIOUS_AUDIT/product_view_manifest.csv" --cache "$CACHE" \
  --baseline "$RECOVERY" --models "$MODEL_ROOT" \
  --calibration docs/fiveview-quality/hs-issue1/calibration.json --output "$OUT"
python -m scripts.visibility_candidate_research --data "$DATA" \
  --manifest "$PREVIOUS_AUDIT/product_view_manifest.csv" --cache "$CACHE" \
  --baseline "$RECOVERY" --models "$MODEL_ROOT" \
  --calibration docs/fiveview-quality/hs-issue1/calibration.json \
  --items mint end_cap woodstick usb_adaptor --interior-replica --output "$OUT/interior-replicas"
```

CPU 최초 MASt3R 비교는 2분 11초, 최대 RSS 5,788,428 KiB였다. 저장 대응을 사용한 기본 후보 재평가는 1분 13초, 최대 RSS 828,788 KiB였다. 내부 대체 시도는 1분 9초, 최대 RSS 5,764,460 KiB였다. 새 NG→정상 MASt3R 쌍은 최초 6개와 대체 4개다. 모든 모델 결과와 최종 승인 상태는 구분했다. 최초 검증 58개와 새 회귀 4개를 포함해 전체 62개가 통과했다.

이 작업은 [PR #16](https://github.com/wjy-5420/Uns_Anomaly/pull/16)의 동일 브랜치에 반영한다. #3·#4·#12·#13·#14의 기존 기록을 보존했고 실제 완료 기준은 미충족이다. #1·#2의 종료 상태 및 #11의 범위는 그대로다.
