# 실행 자원

WSL CPU에서 이미지는 헤더 단위로 읽고 PNG는 한 번에 한 장만 분석했다.
제품별 VGGT·MASt3R 아티팩트, 모델·입력 해시를 저장하고 모델을 순차 로드했다.
대표 ROI 검증에서는 저장된 기하와 기준 추론을 재사용했다. 새 AnomalyAny 호출은 0회다.

- Elapsed (wall clock) time (h:mm:ss or m:ss): 23:37.68
- Maximum resident set size (kbytes): 1144884
- Swaps: 0
- Exit status: 0
