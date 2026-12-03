# 중단된 5시점 실험 복구

WSL 재시작 이후 `/tmp/uns-anomaly-fiveview-quality-20261203`가 사라졌다. 마지막 원격 작업 커밋은 `55b7c18`였고 팀원의 mint C1 결과 `43886db`와 main `9f9b9bb`가 들어 있었다. 원래 사용자 worktree와 별개로 저장소의 `outputs/recovery-worktree`에 branch를 복구했다. 원본 데이터는 읽기 전용이며 실행 데이터는 `$HOME/Uns_Anomaly/outputs/fiveview-recovery`에 저장한다.

Git에 보존된 [end_cap 기준 결과](../landmark/README.md)와 [팀원 mint C1 결과](../validation-20261203/mint-c1-yw/README.md)의 파일을 커밋의 바이트와 대조하고 대표 이미지를 열었다. [복구 감사 기록](recovery-audit.json)에 SHA256이 있다. 기존 `/tmp`에만 있던 원본 해상도 생성 PNG, 매칭·카메라 파일, eraser 초기 탐색·확인 manifest, 미커밋 문서는 찾지 못했다. 보고된 과거 수치는 비교 기준으로 유지한다. PNG를 확인하지 못한 과거 실행을 재검증 성공이나 이번 추론에 포함하지 않는다.

## mint와 독립 주석

세 정상 개체 S0002, S0003, S0004에서 모형을 호출하지 않고 ROI 분석만 다시 실행했다. 기존 M0가 계산한 마스크는 M2에서 추출한 구멍과 206,154픽셀 겹쳤다. M2는 15뷰 구멍과 배경 겹침 0, 최소 1,000픽셀의 최종 편집 영역을 확인했다. M1 결과도 15뷰 보호 검사 통과다. M3는 검수한 대표 또는 정렬 ROI가 있는 10뷰에만 적용했다. 기준은 추출된 구멍이며 독립 주석 기준의 IoU는 [#5](https://github.com/wjy-5420/Uns_Anomaly/issues/5)에 남긴다.

![mint 3개체 15뷰 허용 영역](evidence/mint-topology.jpg)

이미 닫힌 [#2](https://github.com/wjy-5420/Uns_Anomaly/issues/2)의 팀원 C1 추론 증거를 보존했다. 이전 세션의 C1 가이드 출력 3장(변경 1,024/1,037/1,025px, 구멍·ROI·마스크 외 0)은 새 추론 수에서 제외했다.

## 지속 저장과 직렬 실행

`scripts/serial_quality.sh OUT RUN command args...`는 사용자 작업에 신호를 보내지 않고 이 실험들의 모델 실행을 한 개로 제한한다. 잠금 후 MemAvailable이 4GiB 이상, MemAvailable과 SwapFree의 합이 8GiB 이상일 때 시작한다. 실행별 stdout/stderr, exit 코드, `time -v`의 elapsed/peak RSS, 시스템 메모리 관측을 보관한다. 초기 eraser 실행은 시작/종료 메모리와 이미지별 RSS를 기록한다. tmux는 도구 세션 단절과 독립적이며 WSL 자체 재시작 뒤에는 같은 명령을 지속 경로로 다시 실행한다.

```bash
ROOT="$HOME/Uns_Anomaly"
OUT="$ROOT/outputs/fiveview-recovery"
PY="$ROOT/.venv/bin/python"
cd "$ROOT/outputs/recovery-worktree"
export HF_HOME="$OUT/hf"

bash scripts/serial_quality.sh "$OUT" eraser "$PY" -m scripts.eraser_quality \
  --data "$HOME/MV/dataset" --models "$ROOT" --output "$OUT/eraser-confirmation" \
  --experiments E6 E7 E0 E2 --seeds 11 42 73 \
  --cases eraser/OK/S0020/20231004154631 eraser/OK/S0021/20231004154659 eraser/OK/S0022/20231004154717

"$PY" -m scripts.rate_eraser --data "$HOME/MV/dataset" \
  --run "$OUT/eraser-confirmation" --output "$OUT/eraser-rating"

"$PY" -m scripts.mint_quality --roi-only --data "$HOME/MV/dataset" --models "$ROOT" \
  --roi configs/roi/representatives.toml --output "$OUT/mint-roi" \
  mint/OK/S0002/20230908131600 mint/OK/S0003/20230908131935 mint/OK/S0004/20230908132012

for phase in match geometry; do
  bash scripts/serial_quality.sh "$OUT" "registration-$phase" "$PY" -m scripts.recover_registration "$phase" \
    --data "$HOME/MV/dataset" --models "$ROOT" --output "$OUT/endcap-s0001" \
    --source-id end_cap/OK/S0001/20231009173002
done
```

기준점 실증 재현은 [기존 명령](../landmark/README.md)을 사용한다. geometry 단계에서 `--generate`를 생략해 후보 마스크와 manifest를 저장하고 후속 작업에서 `--resume-landmark --generate`로 복구한다. 완료된 각 뷰의 PNG, 기준 원본, ROI·마스크, 모델 가중치와 실행 설정 해시를 검증한다. 유효한 기존 생성 뷰를 다시 호출하지 않는다. `scripts.endcap_pairs`는 `--phase match`, `geometry`, `audit`를 별도 프로세스로 실행해 대형 모델 동시 상주를 피한다.

```bash
bash scripts/serial_quality.sh "$OUT" anomalyany-residual "$PY" -m scripts.residual_quality \
  --models "$ROOT" --landmark "$OUT/endcap-restored" --output "$OUT/endcap-residual"
"$PY" -m unittest discover -s tests -v
git diff --check
```

V4-A와 V4-B는 기준 실제 출력의 상대 잔차를 다른 시점에 투영한 합성이다. V4-C는 조명 적응 V4-B를 공식 RGB 초기 이미지 입력에 넣어 한 denoising step을 실행한다. 실제 변경·강한 변화 영역을 고정 cutoff 여러 값에서 비교하되 보정되지 않은 표면 방향과 자연스러움은 독립 검수 사항이다. 실제 이미지/마스크 tensor batch 2·5는 현재 어댑터에서 UNSUPPORTED이고 단일 호출 batch=1 순차 실행은 실제 결과를 내는 기본 모드다.

## 팀원 독립 주석과 C2 보호 수정

팀이 `a6b0a3a`에서 제공한 S0002 C1/C2 LabelMe 외곽·구멍을 원본 좌표에 래스터화했다. M2와 독립 표면 마스크 IoU는 0.980/0.914였고, 구멍 IoU는 0.958/0.447이었다. C2의 자동 구멍 P95 경계 차이는 64.07px였다. M2가 밝은 내부 벽을 구멍에서 빠뜨려 같은 요청의 C2 최종 후보 1,043픽셀 전부가 독립 보호 영역 안에 있었다. 직전의 자동 마스크 자체에 대한 0과 구분한다.

독립 외곽과 자동 외곽을 교차하고, 독립 구멍과 검출 구멍을 합쳐 보호 여백을 적용했다. 새 보호 경계 기준으로 제안 위치를 골라 C1/C2에서 각각 1,026/1,081픽셀을 남겼다. 독립 구멍과 배경의 겹침은 두 뷰 모두 0이다. 독립 주석이 있는 뷰만 이 측면 실험의 생성 대상으로 쓴다. C3–C5에는 이 결과로 검증 완료 표시를 하지 않는다.

![독립 주석, 자동 제안과 보호 수정 비교](evidence/mint-annotation-audit.jpg)

[주석별 IoU, 경계 P95, 동일 요청의 M0–M3 면적과 변경 후보](mint-annotation-audit.json)

## 실제 다중 시점 PS 참조

별도 NG 제품 S0001/S0003/S0004에서 원본과 PS 주석 15뷰를 읽었다. 동일 제품의 얇은 가장자리 결함은 여러 뷰에서 반대편처럼 보이는 경계에 나타난다. 예를 들어 NG S0001의 C2 마스크 중심은 원본 (665, 208), C4는 (640, 707)이다. 이 리그의 촬영은 위쪽 카메라와 주변 4대로 구성된다. 예측으로 맞춘 ROI의 낮은 잔차나 비슷한 외곽 위치만으로 다른 뷰의 동일 표면을 승인할 수 없다. NG의 가장자리 마스크는 정상 샘플의 내부 걸쇠 위치와 다른 표면이므로, 이 사례로 기존 국소 매칭을 직접 기각하거나 승인하지 않는다. [Real-IAD 논문](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_Real-IAD_A_Real-World_Multi-View_Dataset_for_Benchmarking_Versatile_Industrial_Anomaly_Detection_CVPR_2024_paper.pdf)

![실제 end_cap PS 주석이 보이는 다중 시점 비교](evidence/endcap-real-ps.jpg)

[각 NG 뷰의 면적, 중심, 주석 해시](endcap-real-ps.json)

## eraser HS 신규 확인 결과

S0020/S0021/S0022의 C1을 고정하고 seed 11/42/73과 E0 기존 가이드, E2 가이드 없음, E6 비정형 가이드, E7 HS 통계 가이드를 교차했다. **36장**을 실제 AnomalyAny로 생성했다. 원본·모델 출력·마스크를 해시 확인하고 PNG를 열어 마스크 외부 변경량을 다시 측정했다. 모두 0픽셀이다. 실제 HS 26개 라벨 사례의 가이드용과 별도 평가용 제품을 분리했다. 아래 지표는 고정된 high-pass residual에서 측정한 조건별 중앙값이다.

| 조건 | 컷 | FFT 피크 | 반복 자기상관 | 방향 집중 | 강한 변화 픽셀 | 주변 표면 고주파 상관 |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 9 | 0.0349 | 0.7339 | 0.5881 | 11,967 | 0.0459 |
| E2 | 9 | 0.0017 | 0.0681 | 0.1108 | 1,103 | 0.0599 |
| E6 | 9 | 0.0037 | 0.1766 | 0.2283 | 1,862 | 0.0540 |
| E7 | 9 | 0.0067 | 0.2983 | 0.3489 | 1,150 | 0.0570 |

실제 별도 HS 13컷의 중앙값은 FFT 피크 0.0033, 자기상관 0.2565다. 실제 영상에는 대응 정상 원본이 없으므로 실제 표는 결함 영역의 고주파 신호를 사용했고 생성 영상 표는 원본 대비 고주파 residual을 사용했다. 수치가 비슷하다는 이유만으로 결함 형태를 승인하지 않는다. 실제 라벨의 주축 길이 p10/50/90은 198.6/273.2/319.3px이고 EDT 폭 대리치의 중앙값은 9.0px다. 출력의 우세 relief 연결 성분 폭, 방향 및 곡률 대리치도 수치 파일에 포함했다.

확대 검수에서 E0는 굵은 평행선이 반복됐다. E2는 여러 시드에서 알아보기 쉬운 스크래치 대신 넓은 얼룩을 만들었다. E6는 긴 곡선의 후보가 남기도 했지만 S0022의 seed 42·73에서 심한 색·텍스처 손상이 발생했다. E7은 반복 평행선 대신 옅은 단일 흠집을 남긴 경우가 많았으나, S0021 seed 42에서 넓은 패치 손상이 뚜렷했고 다른 시드에서도 주변 질감이 원본만큼 보존되지 않았다. E7을 품질 개선 후보로 남기며, 기본 정책은 보류한다. [#1](https://github.com/wjy-5420/Uns_Anomaly/issues/1) · [#6](https://github.com/wjy-5420/Uns_Anomaly/issues/6)

![9개 원본·seed 조합의 실제 eraser HS 비교](evidence/eraser-confirmation.jpg)

![독립 실제 HS 확대 컷과 라벨](evidence/eraser-real-hs.jpg)

[36장 데이터와 독립 HS 통계](eraser-confirmation.json)

## 좁은 스크래치 마스크와 재로딩 대조

E9는 E7의 가이드·crop·프롬프트·강도를 유지하고 가이드 흔적 주변에만 편집을 허용했다. 세 원본 seed 42에서 실제 추론해 변경 영역을 약 26,500픽셀에서 약 3,885픽셀로 줄였다. E7이 바꿨던 좁은 영역 밖 22,641–22,678픽셀을 E9는 모두 보존했다. S0021에서 큰 덩어리 형태가 줄었으나 일부 컷에는 복합 자국이 남았고 E9는 한 seed만 검증했다. 기본 정책은 보류한다.

![같은 시드의 기존 E7과 좁은 E9 마스크 실제 결과](evidence/eraser-narrow.jpg)

두 E9 컷의 B1 순차 재사용과 B0 재로딩 결과는 PNG SHA256이 각각 일치했다. 두 컷의 모델 로드+생성 합산은 B1 52.4초, B0 53.9초다. 전체 프로세스 B1은 세 장 83.33초, B0는 두 장 58.90초였다. 관측 피크 RSS는 각각 5,482,292KiB와 6,406,552KiB였다. CPU 기본 경로는 B1이다.

## mint C2 실제 측면 검증

독립 구멍 경계에 걸친 요청 마스크 52픽셀을 제거한 뒤 S0002 C2의 실제 AnomalyAny YW를 실행했다. 최종 마스크 1,081픽셀에서 RGB 변경이 있었고, 저장 PNG 기준 독립 구멍·독립 배경·허용 ROI 밖·최종 마스크 밖 변경은 각각 **0픽셀**이다. 확대 원본에서 구멍 바깥 제품 표면에 어두운 입자가 보였다. 팀원이 완료한 C1의 별도 실험과 구분한다.

![독립 보호 영역을 사용한 mint C2 실제 YW](evidence/mint-c2-yw.jpg)

C3–C5에서는 밝은 내부 벽을 포함하는 독립 윤곽의 승인 근거를 확보하지 않아 생성하지 않았다. [독립 픽셀 재검사](mint-c2-independent-pixel-check.json)

## end_cap 복구와 자동 후보 실제 추론

S0001의 원본 해상도 출력이 유실돼 두 뷰만 복원했다. 새 MASt3R 대응점과 VGGT 카메라를 독립 프로세스로 저장하고 pairwise VGGT 및 64px 밖 자세 보정으로 C2→C4를 재현했다. 이전과 같은 중심 오차 0.414px, 국소 P90 1.619px, 변경 C2 796 / C4 781픽셀, 외부 0이었다. affine 대비 마스크 IoU는 homography 0.973, 깊이 투영 0.923으로 재현됐다.

새 S0002 C2→C4는 양방향 SIFT 자동 후보에 대해 원본의 오른쪽 걸쇠와 아래 홈, 인접 벽을 대조했다. 기준점 C2 (835.26, 457.67), 독립 대응점 C4 (803.15, 505.10), VGGT 투영 C4 (802.62, 501.39)다. 국소 대응 39개, 순·역방향 P90 2.24/3.31px, 중심 상대 깊이 차이 1.57%, 전체 마스크 affine 대비 깊이 투영 IoU 0.965다. 실제 PS는 C2 **806**, C4 **770**픽셀을 변경했고 두 뷰 모두 ROI 및 마스크 밖 0이었다. 모델 상대 깊이에 실제 물리 단위를 부여하지 않았다.

![S0002 자동 후보의 원본 확대](evidence/endcap-auto-s0002-review.jpg)

![다른 개체 S0002의 자동 C2→C4 실제 PS 결과](evidence/endcap-auto-s0002.jpg)

네 개체 40쌍을 이미지 특징 수준에서 탐색했다. 자동 후보가 새 실제 생성까지 통과한 쌍은 1/40이고, S0001 수동 기준은 별도 재현이다. 새 모델로 검사한 S0002/S0003/S0004 C2→C4의 후보 수는 6/7/2, 양방향 수치 통과는 1/0/0이었다. S0001의 다른 위치인 짧은 돌기는 수치를 통과했지만 반복 구조에 대한 식별 근거가 부족해 제외했다. 두 부분 제품의 C1/C3/C5는 이 결함의 VISIBILITY_UNKNOWN 상태다. [#3](https://github.com/wjy-5420/Uns_Anomaly/issues/3) · [#7](https://github.com/wjy-5420/Uns_Anomaly/issues/7)

## 기준 생성 잔차 전파

S0001 C2의 실제 생성 차이를 지지 영역, alpha, 밝기, 색상, 고주파 성분으로 분리했다. V4-B는 주변 밝기·대비의 제한된 보정과 경계 blending을 적용했다. 외부 보정된 표면 법선은 확보하지 못했다. V4-C는 V4-B를 실제 공식 RGB 초기 이미지 입력으로 전달해 단일 denoising step을 적용했다.

| C4 방식 | 종류 | 강한 변화 IoU, threshold 12 | 고주파 상관 | 중심 차이 px |
|---|---|---:|---:|---:|
| V2 | 실제 공통 마스크 생성 | 0.280 | 0.447 | 3.106 |
| V3 | 이전 가이드 실험 보고값 | 0.316 | 0.621 | — |
| V4-A | 잔차 투영 합성 | 0.863 | 0.992 | 0.757 |
| V4-B | 조명 적응 합성 | 0.777 | 0.984 | 1.189 |
| V4-C | 실제 AnomalyAny 제한 보정 | 0.391 | 0.741 | 1.583 |

V4-A/B/C 모두 ROI·마스크 밖 변경 0픽셀이다. V4-C의 cutoff 6/12/18/24 IoU는 0.435/0.391/0.407/0.422다. 합성 방식은 동일 잔차를 옮기므로 수치만으로 자연스러움을 승인하지 않는다. V4-C는 확대에서 V2의 파란 반점보다 기준 생성의 어두운 흠집에 가까웠다. 품질 비교는 한 개체의 한 쌍이고 실제 5뷰 물리 일관성을 승인하지 않았다.

![V2, 합성 V4-A/B, 실제 보정 V4-C](evidence/endcap-v4.jpg)

## 최종 확인 범위

해시가 검증된 신규 실제 모델 출력 **47회**다. eraser 확인 36, 좁은 마스크 3, 재로딩 벤치마크 2, mint C2 1, S0001 복원 2, S0002 자동 후보 2, V4-C 1회다. 재로딩 두 장은 재사용 조건과 동일한 바이트이므로 고유 출력은 45장이다. V4-A/B 합성은 집계에서 제외했다. 완전한 5뷰 승인 **0**, 부분 성공 **end_cap 2개체**다.

모델별 최대 peak RSS는 MASt3R 5,704,876KiB, VGGT 5,480,360KiB, AnomalyAny 6,406,552KiB였다. RAM 9.71GiB, swap 8.86GiB WSL에서 기록한 최소 MemAvailable은 3,521,268KiB, 최소 SwapFree는 8,614,744KiB였다. GPU는 사용하지 못했다. [전체 수치·뷰별 판정·자원 계측](experiment-results.json)

unittest 38개와 git diff --check를 통과했다. #2는 CLOSED 상태 유지, #1·#3·#4는 부분 해결 상태로 OPEN이다. #5~#8은 기존 후속 범위를 유지한다.

### 재현 명령 추가

정규화 점 및 조건을 바꿔가며 원본 결함이 없는 뷰에 편집을 억지로 배치하지 않는다. S0002의 실제 실행은 저장된 자동 수치와 원본 검수 이미지 해시를 연결한다.

```bash
ARGS=(--data "$HOME/MV/dataset" --models "$ROOT" --output "$OUT/extra-pairs"
  --cases end_cap/OK/S0002/20231009173048 end_cap/OK/S0003/20231009173100 end_cap/OK/S0004/20231009173417)
for phase in match geometry; do
  bash scripts/serial_quality.sh "$OUT" "extra-$phase" "$PY" -m scripts.endcap_pairs --phase "$phase" "${ARGS[@]}"
done
"$PY" -m scripts.endcap_pairs --phase audit "${ARGS[@]}"
"$PY" -m scripts.endcap_candidate_sheet --data "$HOME/MV/dataset" --output "$OUT/candidates" \
  "$OUT/graph-screen.json" "$OUT/extra-pairs/manifest.json"
bash scripts/serial_quality.sh "$OUT" auto-pair "$PY" -m scripts.auto_pair_edit \
  --data "$HOME/MV/dataset" --models "$ROOT" --geometry "$OUT/extra-pairs/0002" \
  --candidates "$OUT/candidates" --review docs/fiveview-quality/recovery/s0002-auto-review.json \
  --output "$OUT/endcap-auto-s0002"

bash scripts/serial_quality.sh "$OUT" mint-c2 "$PY" -m scripts.mint_quality \
  --data "$HOME/MV/dataset" --models "$ROOT" --output "$OUT/mint-reviewed-c2" \
  --roi configs/roi/representatives.toml --guide --view C2 \
  --annotations docs/fiveview-quality/validation-20261203/mint-roi-annotations/S0002 \
  mint/OK/S0002/20230908131600
"$PY" -m scripts.summarize_recovery "$OUT" "$OUT/summary.json"
```

graph-screen.json은 scripts.endcap_graph에서 S0001 등록 경로를 --registration으로 전달하고, 실제 두 시점 추정 카메라를 --pair-geometry로 전달해 만든다. 입력 제품은 위 세 제품과 baseline S0001이다. 후보 번호와 이미지 해시는 이 선택 순서를 기준으로 한다. 렌더링 파일 해시가 달라지면 새 비교를 열어 실제 표면을 독립적으로 검수한다. Git에 기록된 재현 이력에서 복원한 S0001 C2/C4의 실제 PNG 해시는 이전 기준과 각각 완전히 일치했다.
