# 가시성 기반 결함 생성 검증

기준 1회 생성과 3D 표면 잔차 전달 경로를 연결했다. eraser HS가 승인되면 E13 guide와 calibration 해시를 확인하도록 구성했다.
가시성이 검증된 모든 대상 뷰를 포함하고, 확인된 비가시 뷰는 원본을 유지한다.
실제 승인된 단일·부분·전체 시점 패키지는 각각 0개, 신규 AnomalyAny 호출 0회, 신규 실제 추론 이미지 0장이다.
end_cap 회귀에 저장된 C2 실제 잔차를 C4에 직접 전달했다. 독립 기준점 오차 0.414px, 변경 676px, 마스크·ROI 밖 0px이다.
과거 별도 C4 refinement와 현재 직접 3D 합성을 구분한다. 다른 세 시점은 미확인이다.
독립 프리뷰와 물리 경로의 실제 분포 비교는 승인된 물리 생성 제품이 없어 산출하지 않았다.

[C2→C4 직접 전달](../viewpoint-validation/evidence/defect_transfer_comparison.jpg)
