# 카메라 관측 방향과 공통 표면 검증

Issue #3은 표면 대응, 가시성, 카메라와 마스크 투영의 유효성을 다룬다. Issue #4는 그 검증을 통과한 표면에서 기준 AnomalyAny 호출 1회, 잔차 전달, 조명·재질 보존과 선택적 refinement를 비교한다. 동일한 2D 패치를 여러 카메라에 복제하지 않는다. 1–2개 시점에만 보이는 결함도 유효할 수 있다. 나머지 시점에는 확인된 가림 또는 화면 밖 판정이 필요하다.

## 기존 호출 경로

| 경로 | 실제 생성에서 활용하는 정보 | 저장 또는 제어에 쓰이는 정보 |
| --- | --- | --- |
| `preview.run_preview → _run_preview → AnomalyAnyCPU.edit` | 각 원본의 RGB·2D 가이드·마스크와 시점별 seed | VGGT·MASt3R·3D 공유 표면 경로 없음. eraser E13은 각 시점 내 후처리 |
| `fiveview register → VGGTGeometry.infer + MASt3RMatching.match → save_diagnostic` | 생성 호출 없음 | VGGT K·[R∣t]·깊이·confidence, 원본 픽셀 좌표로 복원된 MASt3R 쌍, 깊이 역투영 월드 좌표. 저장된 world raster는 downstream 필수 입력이 아님 |
| `surface._run_surface → pair_diagnostics → projection_for_view → geometry.project` | K·[R∣t]·기준 깊이에서 마스크 3D점을 계산. 대상 깊이로 가시 픽셀을 제한하고 ROI 교차 및 생성 게이트 적용 | MASt3R 쌍은 미조정/보정 카메라 검증과 2D 국소 지지 검사에 쓰임. `Projection.anchor_xy`는 이 경로에서 appearance 전달로 연결되지 않음 |
| `surface.generate_surface_views → AnomalyAnyCPU.edit` | 같은 결함 ID의 투영 2D 마스크·RGB, 각 뷰의 가시 상태 | 각 가시 대상에 별도 모델 호출. 원래 3D 표면 및 기준 뷰 residual은 편집기에 전달되지 않음 |
| `landmark.run_landmark → pair_models → check_local → finish_landmark` | C2–C4 pair VGGT, MASt3R와 별도 기준점, 깊이·위치 검증, 국소 affine 근사 마스크 | `generate_surface_views`를 사용해 C2와 C4를 각각 호출. 다른 세 뷰는 가시 미확인. 이 기준을 그대로 보존 |
| `scripts.residual_quality → shared_patch` | 기준 실제 RGB 잔차를 affine으로 전달, 이웃 휘도·대비 보정. V4-C에서 전달 이미지를 AnomalyAny guide로 사용 | 카메라·깊이는 이전 pair 검증에서 소비됨. V4는 원본 픽셀의 affine warp로 렌더링 |
| `pipeline.run(mode="real")` | 실데이터 내보내기 차단 | mock 카메라와 mock appearance 경로는 이 검증에서 제외 |

## 새 경로와 판정

- `scripts.viewpoint_models`로 품목별 정상품 1개, C1–C5 영상을 고른다. VGGT 224의 K·[R∣t]·깊이와 MASt3R 256의 C2→나머지 네 쌍을 저장한다. 기존 end_cap C2→C4 pair에서는 PnP 보정이 포함된 별도 보관 카메라를 사용한다. 이 pair와 5시점 계산은 좌표계와 검증 범위를 구분한다.
- P0는 표면의 RGB point cloud, 카메라 위치와 광축을 출력한다. 좌표는 VGGT 상대 스케일이다. P1은 MASt3R 관측점을 원본 위에 표시한다. 다른 특징 추출기(SIFT) 대응의 순·역 P90을 검증에 사용한다. 자동 특징은 사람이 주석한 독립 랜드마크와 구분한다.
- P2·P3에서는 기준점과 곡선 표본을 기준 카메라 깊이에서 역투영한 후 다른 카메라로 투영한다. P4는 한 기준 마스크 전체의 표면점과 픽셀 대응을 계산한다. 국소 두께를 경간으로 나눈 P90이 0.025 이하이면 3D 평면과 카메라 ray의 교차를 사용한다. 그 밖에는 조밀한 깊이 좌표를 쓴다. 대상 픽셀을 역샘플하여 원래 마스크로 되돌아오는지 검사한다. 결함 면적비·중심·주축 길이와 폭·방향·카메라 관측각을 기록한다.
- P5에서는 양의 깊이, confidence 1.1 이상, 상대 깊이 차이 5% 기준으로 가시 또는 가림을 후보 판정한다. 전방·역방향 독립 대응 P90 12px 이하(최소 16개), 국소 MASt3R P90 8px 이하(최소 12개)와 국소 독립 P90 6px 이하(최소 3개)를 적용한다. visible인 투영은 깊이 cycle P90 6px 이하, 원래 마스크 지지 복원 75% 이상, ROI 침범 0을 요구한다. 정합 근거가 없으면 깊이가 가림처럼 보여도 가림 확정에 사용하지 않는다. ROI 전경 자동 제안은 생성 전 독립 검수 대상이다.
- 중앙 외에 경계에 가까운 최대 네 개의 공통 패치를 검사하여 1–2시점 후보를 찾는다. 화면 밖·가림 근거가 부족하면 확정 사례로 집계하지 않는다. 실제 NG의 1–2시점 주석 검색은 별도 관측이며, 빈 마스크 또는 주석 누락만으로 가림을 확정하지 않는다.
- `scripts.viewpoint_transfer`는 5개 모두의 등록·가림·화면 밖 판정이 해소되고, 해당 geometry manifest SHA-256에 묶인 독립 물리/ROI 검수가 있을 때 모델을 호출한다. 기준 뷰에서 RGB 잔차를 한 번 얻고, 마스크·alpha·luma·chroma·고주파 성분을 같은 3D 대응으로 다른 가시 시점에 전달한다. 대상 조명과 고주파 대비는 주변 정상 픽셀에서 추정한다. 확인된 비가시 시점에는 원본을 저장한다. 선택적 refinement는 투영 결과를 초기 가이드로 받으며, ROI/마스크 및 역투영한 강한 잔차의 일치도 검사를 실패하면 직접 전달 결과를 사용한다.

각 산출물은 `outputs/viewpoint-validation/<class>/`에 원본 좌표 기준으로 기록된다. 루트의 P0–P5 그림은 end_cap 대표다. 모델 캐시와 전체 해상도 PNG는 로컬 출력 경로에 보존한다.

## 재현

```bash
PY="$PROJECT/.venv/bin/python"
OUT="$PROJECT/outputs/viewpoint-validation"
"$PY" -m scripts.viewpoint_models geometry --data "$DATA" --models "$PROJECT" --output "$OUT"
"$PY" -m scripts.viewpoint_models match --data "$DATA" --models "$PROJECT" --output "$OUT"
"$PY" -m scripts.viewpoint_validation --data "$DATA" --output "$OUT" --baseline "$RECOVERY"
"$PY" -m scripts.viewpoint_transfer --baseline "$RECOVERY" --output "$OUT"
"$PY" -m scripts.viewpoint_visibility_references --data "$DATA" --output "$OUT/ng-visibility-references"
"$PY" -m unittest discover -s tests -v
git diff --check
```

수치 후보를 실제 생성할 때는 `scripts.viewpoint_transfer --data "$DATA" --models "$PROJECT" --geometry "$OUT/<class>" --review "$REVIEW" --output "$OUT/<class>/generated"`를 사용한다. 검수 JSON에는 `geometry_sha256`, `reviewer`, `views`가 필요하며 각 C1–C5에는 `state`, `roi_approved`, 실제 원본으로 확인한 `evidence`가 필요하다. `--refine`은 직접 전달과 비교하는 선택 경로다. 불량 문구는 기존 프리뷰의 고정 문구를 사용하며, 해당 고정 문구가 없는 불량 코드는 생성하지 않는다.

## 실제 검증 결과

정상 제품 **30개 클래스, 150장**에서 VGGT 카메라·깊이를 추정했고 MASt3R C2 기준 **120쌍**을 실행했다. 초기 분류는 평면 16개, 깊이 좌표 사용 14개였다. 원본 전체 해상도의 측정 단위는 픽셀이다. [전체 150뷰 수치](evidence/geometry_metrics.csv) · [클래스별 판정](evidence/manifest.json)

| 대상 뷰 판정 | C2 제외 120뷰 |
| --- | ---: |
| 투영 깊이상 보일 가능성이 있으나 정합 실패 | 54 |
| 가시성 미확정 | 66 |
| 정합된 가시 뷰 | 0 |
| 확인된 가림 또는 화면 밖 | 0 |

실패의 주된 원인은 전역 자세·깊이와 독립 대응점의 불일치였다. 독립 대응의 전방 P90 중앙값은 440.82px(수치가 있는 109개 쌍), 역방향은 350.65px(110개 쌍)였다. 국소 결함 영역을 제외한 MASt3R로 PnP 자세 보정을 시도했다. 61쌍은 PnP 실패, 25쌍은 MASt3R held-out 기준 실패, 12쌍은 pose fit 표본 부족이었다. 21쌍은 MASt3R 기준을 통과한 자세 후보가 있었으나 독립 SIFT의 순·역 기준을 통과하지 못했다. audiojack C2→C4는 검증된 PnP 보정 자세로 독립 순·역 P90 6.65/7.43px를 기록했으나 해당 결함 주변의 독립 대응점이 없어 국소 표면 등록을 보류했다. SIFT 후보에 오정합이 섞일 수 있으므로 이 결과는 현 설정에서 승인할 근거 부족으로 해석한다. 카메라 내·외부 파라미터의 실제 리그 보정과 인스턴스별 독립 ROI는 확보하지 못했다. end_cap 5뷰 투영에서 C1·C3·C4 후보가 제품 바깥에 놓이는 현상을 영상으로 확인했다. 이 결과로 모델을 실행하지 않았다. [카메라 광축](evidence/camera_poses.png) · [표면 점군](evidence/surface_pointcloud.ply) · [대응점](evidence/correspondence_pairs.jpg) · [점](evidence/point_projection.jpg) · [곡선](evidence/line_projection.jpg) · [마스크](evidence/mask_projection.jpg) · [가시성](evidence/visibility_review.jpg)

### 1–2시점 결함

정상 원본의 중심 외 후보 중 **55개**는 깊이 관측만 읽으면 1시점(22개) 또는 2시점(33개)에서 보일 수 있었다. 남은 시점의 정합 및 가시성 독립 확인을 충족한 사례는 **0개**였다. 별도로 실제 NG에서 마스크가 C1–C5 모두 있는 5,981개체를 검사해 1–2시점만 비어 있지 않은 명시 사례 0개를 확인했다. 9,661개체에는 하나 이상의 주석 파일이 없었으며 물리적 가림 여부는 미확인이다. [실제 NG 주석 검사](evidence/ng-visibility-references.json)

통제된 카메라·깊이 테스트는 1시점과 2시점에서 각각 대역 편집기를 기준 뷰에 한 번 호출했다. 등록된 두 번째 시점이 있으면 공유 잔차만 전달했고, 확인된 비가시 뷰는 원본과 픽셀 단위로 일치했다. 미정합 카메라, 화면 밖/가림 혼합 상태, 곡면 깊이, 카메라 회전, 사선 관측의 길이·면적 감소 및 ROI 교차도 테스트했다. **30개 클래스 중 승인된 신규 실제 5시점 패키지는 0개, 신규 AnomalyAny 호출도 0회**다.

### end_cap C2→C4 기준 회귀 및 직접 투영

보관된 S0001 C2·C4 실제 AnomalyAny PNG 해시와 ROI·마스크 해시를 확인했다. 변경 픽셀 796·781과 ROI/마스크 밖 0을 재현했다. 보관된 pair NPZ에는 보정 **전** 자세가 들어 있으므로 직접 투영을 위해 승인된 PnP 자세를 복원했다. 독립 C4 기준점 (781, 508)에 대한 예측 (780.588, 508.036)과 오차 0.414px를 재현했다. 다음 수치는 해당 pair의 공유 결함 표면에 한정된다.

| C4 직접 깊이 전달 | 결과 |
| --- | ---: |
| 기준 대비 투영 마스크 면적 | 748 / 797px (0.939) |
| 기존 기준점 근사 마스크와 IoU | 0.938 |
| 깊이 cycle P90 | 0.218px |
| 상대 깊이 차이 P90 | 0.482% |
| 마스크 역투영 지지 복원 | 100% |
| RGB가 바뀐 픽셀 | 676 |
| ROI 및 최종 마스크 밖 변경 | 각각 0 |
| 공통 좌표 강한 잔차 IoU (RGB 차이 8) | 0.733 |

직접 전달은 저장된 C2 실제 출력의 잔차를 사용했다. 새 C4 그림에서 원래 걸쇠 옆의 밝은 핵과 어두운 주변 변화가 보인다. 과거 V4-C는 affine 조명 보정 결과를 입력한 실제 모델 refinement다. 과거 V4-C 강한 고주파 IoU 0.391은 다른 위치 보정과 기준으로 계산했으므로 위 RGB IoU 0.733과 직접 비교할 수 없다. 새 깊이 경로에 대한 실제 refinement는 실행하지 않았다. C1/C3/C5의 가시성은 미확정이다. [직접 전달과 기존 실제 결과](evidence/defect_transfer_comparison.jpg) · [공통 좌표 비교](evidence/canonical_surface_comparison.jpg) · [과거 affine refinement 비교](evidence/historical_affine_refinement_comparison.jpg) · [원본 수치](evidence/pair-transfer-manifest.json)

기존 41개를 포함한 전체 테스트 49개와 `git diff --check`를 통과했다. #3과 #4는 열린 상태다.
