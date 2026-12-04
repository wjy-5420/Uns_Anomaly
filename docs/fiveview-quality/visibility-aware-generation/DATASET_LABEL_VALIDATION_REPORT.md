# 데이터셋 라벨 검증

한 뷰라도 NG면 제품 NG다. 다섯 뷰가 검증된 OK일 때 제품 OK다.
NG와 UNKNOWN이 함께 있는 제품도 OR 판정은 NG이며 학습 데이터 삽입은 차단한다.
비가시 OK는 빈 마스크와 원본 RGB 픽셀 일치가 필요하다. 검증한 다섯 뷰와 physical product split을 요구한다.
실제 생성 제출 0개, 실제 패키지 통과 0개다.
정상 및 1~5 NG의 OR 정책, 미확인 제외와 제품간 분할 누출 차단을 합성 시험에서 확인했다.

[라벨 검증 결과](evidence/dataset_label_validation.json)
