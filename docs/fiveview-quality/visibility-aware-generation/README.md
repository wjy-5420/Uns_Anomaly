# 가시성 기반 1~5시점 결함 생성

5개 원본 시점을 한 제품 세트로 유지한다. 실제 관측이 확인된 모든 뷰의 마스크에만 기준 결함을 전달하고, 확인된 가림 또는 화면 밖 뷰는 원본을 보존한다. 제품 OR 라벨과 학습 대상 포함 자격은 독립적으로 판정한다. 미확인 시점을 정상으로 전환하거나 부분 생성 패키지를 학습에 넣지 않는다.

## 이슈

- [#3 제품 표면 정합 및 시점별 가시성 ROI 구축](https://github.com/wjy-5420/Uns_Anomaly/issues/3)과 [#4 표면 가시성 기반 동일 물리 결함의 1~5시점 생성](https://github.com/wjy-5420/Uns_Anomaly/issues/4)에 새 기준을 추가했다. 기존 본문과 댓글을 보존했다.
- [#12 전수 시점 분포](https://github.com/wjy-5420/Uns_Anomaly/issues/12)는 실제 관측·주석과 개발/평가 분할 관리의 독립 과제다. [#13 템플릿](https://github.com/wjy-5420/Uns_Anomaly/issues/13)은 #3에, [#14 데이터셋 라벨 검증](https://github.com/wjy-5420/Uns_Anomaly/issues/14)은 #4에 의존한다.
- [#1](https://github.com/wjy-5420/Uns_Anomaly/issues/1), [#2](https://github.com/wjy-5420/Uns_Anomaly/issues/2)의 종료 상태 및 검증을 보존했다. [#11](https://github.com/wjy-5420/Uns_Anomaly/issues/11) 최적화 실험은 실행하지 않았다.

## 실제 검증과 한계

- [카메라/표면 전체 실험](../viewpoint-validation/README.md)의 VGGT 30개체·150뷰와 MASt3R 120쌍을 사용했다. 정합과 가시성 미확인을 분리한다.
- eraser, mint, end_cap 각각 한 정상 개체의 15뷰에서 Product ROI 후보와 원본 해상도 visibility/confidence 지도, Exclusive/Shared/Global/Unknown 래스터를 출력했다. 이 가운데 모든 시점으로 해소된 Exclusive/Shared/Global 패턴은 0개다. end_cap의 검증된 C2–C4 대응에서는 양쪽 각각 748픽셀의 부분 공유 양성 근거를 기록했다. C1/C3/C5는 미확인이다.
- end_cap 회귀에서 보정 후 독립 기준점 오차 0.414px를 재현했다. 저장된 C2 실제 추론의 잔차를 C4에 직접 투영한 새 합성은 변경 676픽셀, ROI 및 마스크 밖 0이다. 과거 C4 모델 추론과 과거 affine refinement를 별도 비교 이미지로 보존했다.
- eraser HS의 공유 표면 후보에는 기존 E13 calibration SHA와 기준 guide를 묶었다. 이 후보는 5뷰 정합·가시성 게이트를 통과하지 못했다. 기존 CLI legacy와 E13의 구현과 #1 결과는 보존했다.
- 실제로 승인된 단일·부분·전체 시점 패키지 및 승인 템플릿이 없었다. 신규 AnomalyAny 호출 0회, 신규 실제 추론 이미지 0장이다. 템플릿 승인에는 서로 다른 훈련 개체와 독립 평가 개체를 요구한다. 임의의 가시성을 주거나 기존 독립 프리뷰를 공유 결함으로 집계하지 않는다.
- 시점별 라벨·마스크·PNG 해시·제품 OR을 확인하며, 승인 분할과 검증을 통과한 제품만 데이터셋 후보로 다룬다. 현재 실제 제출 패키지가 없어 학습 데이터 승인도 0개다. 0~5뷰 OR, 합성된 1~2뷰의 비가시 원본 보존, 제품 분할 누출 차단을 테스트했다.

## 실행

```bash
OUT="$PROJECT/outputs/visibility-aware-generation"
GEOMETRY="$PROJECT/outputs/viewpoint-validation"
PY="$PROJECT/.venv/bin/python"

"$PY" -m scripts.realiad_visibility_audit --data "$DATA" \
  --metadata "$MV_METADATA" --contract "$MV_ANNOTATION_CONTRACT" --output "$OUT"
"$PY" -m scripts.visibility_rois --data "$DATA" --geometry "$GEOMETRY" --output "$OUT"
"$PY" -m scripts.visibility_dataset --data "$DATA" --output "$OUT"
"$PY" -m scripts.visibility_report --output "$OUT" --viewpoint "$GEOMETRY"
"$PY" -m unittest discover -s tests -v
git diff --check
```

실제 생성 전에 `scripts.viewpoint_validation`으로 결함 패치 전체와 모든 뷰의 카메라 게이트를 평가한다. `--anchor`는 MASt3R 캐시와 감사에 동일하게 지정한다. E13 eraser HS에는 기하 감사 및 생성 양쪽의 `--eraser-hs-calibration`이 필요하다. 모델은 geometry manifest 및 물리/ROI 검수 해시가 검증된 경우에만 호출한다. 실제 생성 결과를 다시 확인하려면 `scripts.visibility_dataset --packages ... --split-manifest ...`를 사용한다. 프로파일은 fixtures, 저장된 추론을 재사용한 합성, 새 모델 추론을 구분한다.

개체별 가시성 증거가 충분하면 `scripts.visibility_template`으로 등록된 패턴의 합의를 도출한다. 입력 plan은 품목·기준 뷰·버전과 각 정상 개체의 원본에 묶인 독립 검수, 그 검수가 참조하는 pattern/ROI 래스터와 train/validation/test 배정이 필요하다. 정렬 또는 독립 검수에 실패하면 개체별 기하를 확인하거나 생성을 차단한다.

## 전수 감사 결과

현재 미러는 JPG 151,050장, PNG 51,329장, 정상 촬영 세트 14,568개, 불량 촬영 세트 15,642개였다. 확정 NG 패턴 5,976개는 모두 11111이었다. 나머지 9,666개에는 주석 미확인 시점이 포함됐다. 원본·패턴·히트맵의 전체 결과는 로컬 출력 경로에 있다. [분포와 품목별 표](REAL_IAD_VIEW_DISTRIBUTION_REPORT.md) · [ROI 보고서](VISIBILITY_ROI_REPORT.md) · [라벨 검증](DATASET_LABEL_VALIDATION_REPORT.md)
