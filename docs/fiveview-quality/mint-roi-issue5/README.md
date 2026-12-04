# Mint 독립 주석 기반 ROI 경계 검증

S0002·S0003·S0004·S0006의 C1~C5 원본 20장과 추가 스트레스 사례 3개를 평가했다.
사례별로 M0~M3에 같은 후보 마스크를 사용했다.

- 판정표 92행: 편집 가능 후보 10건, 빈 마스크 3건, 검수 필요 65건, 평가 불가 14건.
- 원본 검토에서 그림자·절단 의심 사례를 찾지 못해 팀 합의에 따라 인공 스트레스 테스트를 사용했다.
- M3는 원본 10뷰에 검수 완료된 정렬 ROI가 없어 평가 불가로 기록했다. 팀 합의에 따라 추가 검수는 이 이슈의 범위에서 제외했다.

[판정표](review-table.csv) · [전체 수치](metrics.json) · [대표 누락 오버레이](evidence/)

## 재현

프로젝트 루트에서 설치된 `.venv`와 로컬 Real-IAD 원본을 사용한다.
평가에 사용한 팀 코드와 ROI 설정은 커밋 `5479874`로 고정한다.

```bash
git fetch origin fix/fiveview-defect-quality
review_code=$(mktemp -d /tmp/mint-issue5-code.XXXXXX)
git archive 5479874 | tar -xf - -C "$review_code"
dest="$PWD/docs/fiveview-quality/mint-roi-issue5"

PYTHONPATH="$review_code" .venv/bin/python -P "$dest/evaluate.py" \
  "$HOME/MV/dataset/raw" \
  "$review_code/configs/roi/representatives.toml" \
  "$dest/annotations" \
  "outputs/issue5-mint-full-audit-$(date +%Y%m%d-%H%M%S)"
```

Refs #5
