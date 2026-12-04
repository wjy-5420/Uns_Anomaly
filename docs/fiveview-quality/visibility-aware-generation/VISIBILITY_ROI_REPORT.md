# 가시성 ROI 검증

eraser·mint·end_cap의 실제 정상 C1–C5 입력을 사용했다. 원본 해상도 Product ROI 및 5개 상태 벡터를 저장했다.
정렬 또는 물리 가시성이 부족한 픽셀은 Unknown이다. 보조 confidence 맵은 증거 존재 여부(0/1)를 뜻한다.
30개 클래스의 정합·가시성 검사에서 전체 조건을 승인한 개체는 0개다.
end_cap C2–C4의 3D 대응에서 부분 공유 근거는 [('C2', 748), ('C4', 748)]이다.
해당 부분 공유 픽셀은 나머지 3뷰가 미확인이라 전 시점 패턴 승인을 받지 않았다.
검증된 Exclusive ROI, 완전한 Shared 패턴, Global Shared ROI는 0개다.

[시점별 ROI 수치](evidence/visibility_roi_metrics.csv) · [기하 수치](../viewpoint-validation/evidence/geometry_metrics.csv) · [eraser](evidence/eraser-roi.jpg) · [mint](evidence/mint-roi.jpg) · [end_cap](evidence/end_cap-roi.jpg)
