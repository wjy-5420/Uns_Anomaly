# 최신 main의 가시성 기반 결함 생성 감사

감사 기준은 팀 원격 `main`의 `9263b316ca92b4a2d437aa58391c4f8ca05d61cf`다. 시작 당시 로컬 `main`은 `aca7fbc`로, 팀 `main`보다 30개 커밋 뒤에 있었다. PR #15의 첫 부모 `6c63c65`와 병합 결과를 Git에서 비교한 변경 파일은 131개다. 별도 `research/visibility-main-audit` 작업 트리에서 개발했고 사용자 작업 트리와 번들은 보존했다. [PR #15](https://github.com/wjy-5420/Uns_Anomaly/pull/15)

[25개 구현 감사표](visibility_implementation_matrix.csv)에는 baseline 상태와 이번 후속검증 상태, 소스와 함수, 커밋, 테스트 이름, 실제 증거, 관련 이슈, 미충족 조건과 후속 작업을 기록했다. `VERIFIED`는 해당 항목의 실제 근거 범위에서만 사용했다. `BLOCKED`는 승인 물리 관측 또는 데이터가 없는 실행을 뜻한다.

## A. PR #15 전

- 팀 main에는 원본 픽셀 카메라 진단, ROI 레지스트리, 독립 랜드마크 및 holdout 재투영 검증, end_cap C2→C4 기준 결과, mint 독립 주석이 있었다. 근거 커밋은 `926a90d`, `a39ef9e`, `cb68547`, `42f30e7`, `57e3570`, `c6d004d`다.
- `fiveview.preview`는 독립 시점 이미지 편집에 쓰인다. 기존 `surface`·`landmark` 경로의 모델 호출은 시점마다 별도다. PR #15 이전 기능 브랜치의 E13 `98d81b0`은 PR #15로 팀 main에 반영됐다. 해당 구현과 #1 검증은 이번에 변경하지 않았다.

## B. PR #15에서 main에 반영

- `scripts.realiad_visibility_audit`와 `scripts.visibility_report`가 실제 NG의 촬영 세트, 양성·미확인 패턴, 위치 히트맵을 만들었다.
- `scripts.viewpoint_models`로 VGGT 카메라·깊이와 MASt3R 대응을 저장하고, `scripts.viewpoint_validation.run_case`가 별도 SIFT 및 PnP 평가, 화면 밖과 가림, 전체 패치 투영을 진단한다. 과거 30개체 150뷰·120쌍에서 전 시점 해소 사례는 0개였다.
- `scripts.viewpoint_transfer.generate`는 하나의 기준 추론을 표면 맵으로 전달하는 별도 진입점이다. `fiveview generate`의 기존 실데이터 내보내기 경로는 차단 상태다. `visibility_template`은 승인 개체 기반 템플릿 후보를 처리하는 별도 도구이고 이를 실제 생성에 자동 적용한 경로는 없다.
- baseline 테스트 54개는 인벤토리/경로, ROI 보호, 카메라 좌표·정합 게이트, 모델 어댑터 및 독립 프리뷰, E13, 통제 가시성과 OR·분할을 다룬다. 일부 추론 테스트는 대역 모델을 쓰며 실제 물리 검수나 신규 AnomalyAny 결과로 집계하지 않았다. 같은 파일 트리에서 54개를 다시 실행했다.

## C. 이번 구현 및 실제 진단

- **P0.** `scripts.recheck_visibility_observations.recheck`가 현 미러의 모든 이미지·마스크 경로와 촬영 ID를 기존 전수 manifest에 대조하고 통계·차트를 재계산한다. 30품목, 30,210세트, JPG 151,050장·PNG 51,329장을 확인했다. 양성 뷰는 51,295장, 주석 미확인 뷰는 26,915장, 정상 확인 뷰는 72,840장이다. NG 15,642세트 중 확정 패턴은 `11111` 5,976세트다. 양성 주석이 1개와 2개인 3,472세트와 2,699세트에는 미확인 시점이 남아 있다. 이 숫자는 실제 가시 시점 수로 사용하지 않는다. 마스크 픽셀 통계와 697개 공간 히트맵은 기존 전체 디코딩을 재사용했다. 현재 재실행은 경로, 원본 파일명의 정체성, 마스크 연결과 집계를 검증했으며 PNG 바이트 전체를 다시 디코딩하거나 같은 경로 내 변경을 해시로 확인하지 않았다. 승인 생성 분할은 없으므로 서술용 분포를 생성 정책에 적용하지 않았다. [재대조](evidence/recheck.json) · [품목·불량 코드별 조합](evidence/category_defect_view_patterns.csv) · [기존 공간 분포](../visibility-aware-generation/REAL_IAD_VIEW_DISTRIBUTION_REPORT.md)
- **P1.** `project_patch`가 기준 마스크의 각 픽셀에 카메라별 상태를 기록한다. 정합 실패는 가림으로 변환하지 않는다. 가시라고 판정된 기준 픽셀마다 대상 역매핑이 필요하다. `verified_inputs`는 이 벡터와 승인 geometry·검수 해시를 확인하며, 픽셀 하나라도 미확인이거나 대상 맵이 승인된 가시 지지를 누락하면 모델을 로드하기 전에 차단한다. 검수된 벡터는 `visibility_rois.reviewed_patch_vectors`의 ROI 내보내기에도 연결했다. 캐시된 실제 eraser·mint·end_cap의 카메라와 대응점을 재평가한 결과, 기준 마스크 미확인 픽셀은 각각 3,064·201·201이었다. 12개 대상 뷰는 정합 실패 4, 가시성 미확인 8이었다. E13 guide와 calibration을 eraser 후보에 적용했으며 렌더링은 차단됐다. [기하 수치](evidence/geometry_metrics.csv)
- **P1 실제 비교.** end_cap C2→C4의 독립 기준점 오차 0.414px를 재현했다. 저장된 C2 실제 출력에서 직접 합성한 C4는 676픽셀이 변경됐고 ROI·마스크 밖 변경은 각각 0이었다. 양쪽에 748픽셀씩 공유 증거가 있으며, C1·C3·C5는 미확인이다. 오버레이의 주황은 Unknown, 분홍은 미확인이 남은 부분 공유다. Exclusive, 완전한 Shared, Global Shared의 실제 승인 영역은 각각 0이다. [eraser](evidence/eraser-roi.jpg) · [mint](evidence/mint-roi.jpg) · [end_cap 공유 확대](evidence/end_cap-roi.jpg) · [직접 합성](evidence/defect_transfer_comparison.jpg)
- **P4.** `visibility_dataset.verify_package`가 패키지 자체의 상태 문자열만 신뢰하던 경로를 교체했다. 별도로 입력한 원본·geometry·물리 검수와 C1–C5 출력, 승인된 마스크 지지, 시점 라벨과 제품 OR을 재대조한다. 명시적인 승인 분할과 검수자가 있어야 split 자격을 부여한다. 합성 대역 모델을 실제 함수 경로에 넣어 승인 마스크·지도·검수 누락과 위변조를 검사했다. 파일 검수의 일치성을 확인하며 실제 독립 물리 관측을 대신하지 않는다.
- 리소스는 별도 출력 디렉터리의 `p0.time`, `geometry.time`, `followup-regression.time`, `roi.time`, `tests.time`에 저장했다. 기존 모델 캐시를 재사용했고 이번 검증은 신규 VGGT·MASt3R·AnomalyAny 체크포인트 추론을 실행하지 않았다.

## D. 구현됐으나 실제 검증되지 않음

- 템플릿 후보 합의와 신규 개체 평가 코드가 있지만 승인된 복수 정상 개체가 없다. 템플릿 총 0개, 독립 개체 승인 0개다.
- 통제 테스트에서 1~5뷰 전달·비가시 원본 픽셀·시점 라벨·제품 OR·미검증 차단을 검증했다. 실제 생성된 완전한 5장 패키지가 없어 시점 라벨과 제품 OR의 실제 학습 데이터셋 검증은 미완료다.

## E. 미구현 또는 차단

- 통계 후보 선정 helper와 템플릿 도구는 공통 실제 생성 후보 선택에 연결되지 않았다. 승인된 개발 분할의 분포와 검수된 표면을 확보하기 전까지 서술 통계·표면 제안과 물리 생성 가능성을 분리한다.
- 승인된 실제 단일·부분·전체 가시성 생성은 각각 0개, 신규 모델 호출 0회, 신규 실제 추론 이미지 0장이다. end_cap 직접 합성 1장은 과거 추론 재사용으로 별도 집계했다. 검증된 비가시 근거와 독립 랜드마크가 필요하다. 실제 NG 제품 ROI 정규화 위치와 공식 학습 분할도 미확인이다.

## 이슈 및 연결

현재 #1·#2·#5는 종료됐다. #1은 E13, #2는 실제 mint C1 ROI 생성, #5는 독립 경계 검증이 기준이다. #6은 eraser 평정, #7은 end_cap 독립 랜드마크, #8은 실제 배치 추론, #11은 프롬프트·품질 최적화이며 이번에는 범위를 바꾸지 않았다. 기존 #12가 관측 분포, #13이 템플릿 일반화, #14가 라벨 및 데이터셋 검증을 맡고 있어 신규 이슈가 필요하지 않았다. #3은 #7의 독립 근거를 사용하며, #4는 #3의 승인 표면, #13은 #3의 승인 개체, #14는 #4의 실제 패키지와 승인 분할에 의존한다. 기존 실패 기록을 유지하고 #3·#4·#12·#13·#14 결과를 추가했다. [#3](https://github.com/wjy-5420/Uns_Anomaly/issues/3) · [#4](https://github.com/wjy-5420/Uns_Anomaly/issues/4) · [#12](https://github.com/wjy-5420/Uns_Anomaly/issues/12) · [#13](https://github.com/wjy-5420/Uns_Anomaly/issues/13) · [#14](https://github.com/wjy-5420/Uns_Anomaly/issues/14)

## 재현 경로

```bash
python -m scripts.recheck_visibility_observations --data "$DATA" \
  --manifest "$PREVIOUS_AUDIT/product_view_manifest.csv" --output "$OUT/p0"
python -m scripts.viewpoint_validation --data "$DATA" --output "$OUT/geometry" \
  --baseline "$RECOVERY" --model-cache "$CACHE" --items eraser mint end_cap \
  --eraser-hs-calibration docs/fiveview-quality/hs-issue1/calibration.json
python -m scripts.viewpoint_transfer --baseline "$RECOVERY" --output "$OUT/geometry"
python -m scripts.visibility_rois --data "$DATA" --geometry "$OUT/geometry" --output "$OUT/roi"
python -m unittest discover -s tests -v
git diff --check
```

승인 패키지를 검증할 때는 `scripts.visibility_dataset --packages ... --evidence-manifest ... --split-manifest ...`를 사용한다. evidence manifest의 `reviews` 배열에는 `geometry` 디렉터리와 `review` JSON 경로가 필요하다. split manifest에는 `approved: true`, `reviewer`, `assignments`가 필요하다. 벡터 아티팩트가 없는 이전 geometry는 진단 자료로 유지하며 모델 호출이나 학습 승인 전에 원본·캐시로 다시 평가한다.

## 검증 수치와 추가 품목

감사 결과는 BLOCKED 8개, IMPLEMENTED_UNVERIFIED 4개, PARTIAL 7개, VERIFIED 6개다. baseline 54개와 후속 58개 테스트를 각각 통과했다. [baseline 테스트 목록](evidence/main_54_tests.txt)

| 품목 | 양성 1뷰 | 2뷰 | 3뷰 | 4뷰 | 5뷰 |
| --- | ---: | ---: | ---: | ---: | ---: |
| eraser | 188 | 92 | 29 | 34 | 178 |
| mint | 168 | 150 | 141 | 134 | 134 |
| end_cap | 76 | 16 | 15 | 35 | 378 |
| audiojack | 237 | 71 | 30 | 68 | 111 |
| woodstick | 265 | 113 | 9 | 8 | 104 |

표는 주석이 확인된 양성 뷰 수다. woodstick은 양성 1뷰가 265세트로 가장 많고, audiojack은 237세트이며 과거 C2→C4가 독립 전역 자세 기준을 통과해 추가 진단에 선택했다. 두 품목 모두 기준 마스크 201픽셀의 가시성이 미해소였다. audiojack C4는 전역 자세를 통과했지만 국소 같은 면 대응 기준에서 실패했다. 모델 호출은 0회다. [추가 기하 수치](evidence/extra_geometry_metrics.csv)

| 단계 | 경과 시간 | 최대 RSS (KiB) |
| --- | ---: | ---: |
| 전수 경로 대조·재집계 | 0:11.27 | 320,908 |
| 대표 3품목 캐시 기하 | 0:14.67 | 882,732 |
| 추가 2품목 캐시 기하 | 0:12.76 | 859,936 |
| end_cap 회귀 재구성 | 0:02.54 | 396,176 |
| ROI 출력 | 0:06.27 | 449,148 |
| 전체 회귀 | 0:23.02 | 310,312 |
