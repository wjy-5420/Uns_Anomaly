# Real-IAD 주석의 실제 관측 의미

Real-IAD 논문은 다섯 카메라의 동시 촬영과 정상 영상의 수동 검사, 결함 영상의 영역 마스킹을 설명한다. 하나의 제품을 촬영한 다섯 영상이 동일한 결함 표면을 모두 관측한다는 조건이나, PNG가 없는 NG 시점의 개별 정상 인증을 제공하는 근거는 확인하지 못했다. [CVPR 논문](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_Detection_CVPR_2024_paper.pdf#page=4)

공식 실험 저장소는 1024 해상도 및 원본 해상도 이미지 아카이브와 별도 JSON 배포를 설명한다. 다중 시점, 단일 시점, FUIAD 설정을 구분한다. 현재 미러의 `category/NG/code/serial` 및 `category/OK/serial` 영상·마스크와 팀 재구성 manifest는 사용 가능하지만, 조사한 로컬 디렉터리에서 공식 `realiad_jsons`를 찾지 못했다. 팀 split의 `windows-executed-notebook-cell28-seed42` 출처는 공식 split으로 승인하거나 후보를 생성 정책에 학습시키는 데 사용하지 않았다. [공식 실험 자료 구성](https://github.com/Tencent/AnomalyDetection_Real-IAD/blob/main/README.md#1-data-preparation)

| 상태 | 이 작업에서 사용한 의미 |
| --- | --- |
| OK_VERIFIED | 정상 촬영 소스의 검사·라벨 근거가 있는 영상 |
| NG_ANNOTATED | 같은 원본과 연결된 유효 양성 마스크의 관측 |
| UNKNOWN_ANNOTATION | NG 세트의 PNG 부재 26,881뷰, 빈 PNG 34뷰. 물리적 정상·가려짐·화면 밖·주석 누락의 원인을 구분할 수 없음 |
| MISSING_VIEW | 촬영 세트에 해당 시점 JPG 자체가 없음. 현재 대조한 30,210세트에서는 0 |
| INVALID_SAMPLE | 손상, 해상도 또는 경로/정체성 불일치. 이미지 누락과 구분 |

현 미러에서 JPG 151,050장, PNG 51,329장, 30품목, 30,210개 촬영 세트를 이전에 전수 대조했다. 1뷰 양성 3,472세트와 2뷰 양성 2,699세트에는 미확인 뷰가 남는다. 전체 판정된 NG 5,976세트는 양성 주석 다섯 장을 갖는다. 같은 결함의 3D 연결성은 이 숫자에서 도출할 수 없다. 이번 후보 순위는 **양성 주석 위치의 탐색용 집계**이며 물리 가시성, split 최적화 또는 모델 성능 근거로 사용하지 않았다. [현 미러 대조](../main-visibility-audit/evidence/recheck.json)
