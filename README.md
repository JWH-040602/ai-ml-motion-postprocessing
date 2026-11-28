# Assignment 02 – 3D Motion Data Post-Processing

YouTube 댄스 영상에서 MediaPipe BlazePose로 3D 모션(33관절)을 추출하고,
데이터 문제를 확인한 뒤 제공된 후처리와 추가 후처리(Bonus)를 적용·비교한다.

- 영상: https://www.youtube.com/shorts/80QbXsJ1Yis (원본 영상은 저장소에 포함하지 않음)

## 환경
```
conda env create -f environment.yml
conda activate ai_ml_final
```

## 실행 순서 (final_project 폴더에서)
| 단계 | 명령 | 결과 |
|---|---|---|
| 1. 3D 모션 추출 | `python scripts/p1_create_raw_keypoints.py` | `data/raw_keypoints/*.npz` |
| 2. 제공 후처리 | `python scripts/p1_2_post_processing.py` | `data/processed/*_raw.npy, *_target.npy, *_target.csv` |
| 3. 분석·비교 + Bonus | `python scripts/p1_3_analyze_motion.py --unity` | `results/assignment02/` (그림 3장, metrics.csv), `data/processed/*_bonus.npy`, `data/unity_csv/` |
| 4. 3D 재생 (선택) | `python scripts/p1_3_analyze_motion.py --play` / `--play bonus` | 브라우저에서 두 모션 비교 재생 |

## 후처리
- 제공: `create_height_corrected_target` – 프레임마다 낮은 발을 y=0(지면)에 맞춤
- Bonus: 가려진 관절 보정(visibility<0.5 → 31프레임 중앙값) → 튐 제거(>0.3m/frame 보간)
  → 뼈 길이 고정(중앙값) → Savitzky-Golay 스무딩 → 높이 보정

## 주요 결과 (`results/assignment02/metrics.csv`)
| 지표 | raw | 제공 후처리 | Bonus |
|---|---|---|---|
| 떨림 (가속도 평균) | 0.0516 | 0.0541 | 0.0145 |
| 튐 (>0.3 m/frame) | 471 | 477 | 0 |
| 뼈 길이 변동계수 (%) | 13.1 | 13.1 | 3.8 |
| 가려진 관절 떨림 | 0.0801 | 0.0805 | 0.0069 |
