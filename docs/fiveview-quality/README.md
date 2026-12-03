# 5시점 불량 생성 개선

기준 구현은 `926a90d53fad02a48d2f74dcec5f643197f3a57b`다. 근거 이미지는 공유된 `ten-products-severe.zip`의 품목별 C1–C5 비교 이미지다. ZIP의 검증 기록은 10품목, 50장, 가이드 마스크 밖 변경 0픽셀을 기록한다.

| 작업 | 근거 및 완료 기준 |
| --- | --- |
| 제품별 프롬프트 최적화 | [eraser 사례](01-eraser-prompt.md) |
| 대표 표면 ROI 적용 | [mint 사례](02-mint-roi.md) |
| 공간정합과 마스크 투영 | [end_cap 사례](03-end-cap-registration.md) |
| 5시점 생성 검증 | [생성 실험](04-fiveview-generation.md) |

ROI와 정합·투영을 먼저 검증하고, 두 작업이 통과한 입력으로 5시점 생성을 검증한다. 프롬프트 비교는 병렬로 진행할 수 있다.
