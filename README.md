# Stat Trainer: 운동 동작의 종류와 수행 품질 분류 (AI·머신러닝 기말 프로젝트)

운동을 하면 캐릭터의 능력치가 오르는 육성 게임을 가정한다. 대충 한 동작까지 횟수로 인정하면 능력치가 부풀려지므로,
**어떤 운동을 했는지**와 **제대로 했는지**를 함께 판정해야 한다. 이 프로젝트는 직접 촬영한 영상에서 MediaPipe 3D 키포인트
(관절 33개 × 좌표 3개)를 뽑아, 30프레임 길이의 키포인트 시퀀스를 아래 6개 클래스로 분류한다.

| 클래스 | 동작 | 기준 (키포인트에서 잰 값) | 능력치 |
|---|---|---|---|
| `squat_ok` | 스쿼트, 허벅지가 바닥과 평행할 때까지 | 무릎 굽힘 90° 이상 | HP, 방어 |
| `squat_half` | 스쿼트, 절반만 앉기 | 무릎 굽힘 80° 이하 | 인정 안 함 |
| `lunge_ok` | 제자리 런지, 뒷무릎이 바닥 가까이 | 무릎 굽힘 90° 이상 | 공격, 특수공격 |
| `lunge_half` | 제자리 런지, 살짝만 굽히기 | 무릎 굽힘 80° 이하 | 인정 안 함 |
| `jack_ok` | 팔 벌려 뛰기, 손이 머리 위에서 만남 | 손목 높이 0.65 이상 | 스피드, 특수방어 |
| `jack_half` | 팔 벌려 뛰기, 팔을 어깨 높이까지만 | 손목 높이 0.5 이하 | 인정 안 함 |

같은 운동의 `_ok` 와 `_half` 는 움직임의 크기만 다르다. 운동 종류는 자세가 크게 달라 구분하기 쉽고, 수행 품질은 어렵다.
무릎 굽힘은 골반-무릎-발목 각을 180°에서 뺀 값이고, 손목 높이는 (손목 높이 − 어깨 높이) / 몸통 길이다.
영상마다 이 값의 상위 5% 경계값(95 백분위수)을 기준과 비교하며, 기준 밖 영상은 제외했다 (`data/excluded.csv`).
촬영 방법과 라벨 기준의 자세한 내용은 [`data/README.md`](data/README.md) 에 있다.

클래스는 `data/raw_keypoints/` 아래의 폴더 이름에서 읽는다.
이 레포에는 원본 영상이 없고 키포인트 파일만 있다. 아래 명령은 키포인트에서 시작해 같은 결과를 다시 만든다.

## 바로 실행

레포를 내려받아 설치하면 영상 없이 아래 명령이 그대로 실행된다 (Python 3.10).

```bash
git clone https://github.com/seonizz/AIML_final.git
cd AIML_final
pip install -r requirements.txt

# 1) 올려 둔 최종 모델을 테스트 영상 7개로 평가 (학습 없이 바로. 윈도우 정확도 0.990, 영상 정확도 1.000 이 나온다)
python scripts/p4_evaluate.py --ckpt checkpoints/final_v3.pth

# 2) 데모 화면 만들기 (키포인트만으로 뼈대와 예측을 그린 영상이 results/demo/ 에 저장된다)
python scripts/p5_demo_overlay.py --keypoints data/test_keypoints/squat_ok/s1_mix_d1_01.npz --ckpt checkpoints/final_v3.pth

# 3) 키포인트에서 처음부터 다시: 후처리 → 분할 → 베이스라인 학습 → 테스트 (p1_2 → p2 → p3 → p4)
python scripts/run_baseline.py
```

위 명령은 push 할 때마다 Windows 와 Linux 의 새 환경에서 자동으로 실행해 확인한다:
[![README 명령 실행 확인](https://github.com/seonizz/AIML_final/actions/workflows/readme-check.yml/badge.svg)](https://github.com/seonizz/AIML_final/actions/workflows/readme-check.yml)

## 1. 환경과 설치

Python 3.10 (예: `conda create -n aiml python=3.10` 뒤 `conda activate aiml`)

```bash
pip install -r requirements.txt
```

## 2. 학습

```bash
python scripts/run_baseline.py
```

이 명령 하나가 아래 단계를 차례로 실행한다 (재실행 순서: p1_2 → p2 → p3 → p4). 단계별로 따로 실행해도 된다.

```bash
python scripts/p1_2_post_process.py    # 키포인트 후처리, 영상별 품질 표
python scripts/check_labels.py         # 라벨 기준 확인 (학습 결과에는 영향 없음)
python scripts/p2_build_dataset.py     # 영상 단위 train/val 분할, (N, 30, 99) 데이터셋
python scripts/p3_train.py             # 제공 베이스라인 MLP 학습 -> checkpoints/baseline_mlp.pth
python scripts/p4_evaluate.py          # 학습에 쓰지 않은 테스트 영상 평가

# 최종 모델 (실험 E6~E12 의 결과. 아래 "평가 이후 변경 사항" 참고)
python scripts/p3_train.py --name final_v3 --model cnn1d_max --features leg+arm --frame-step 3 --stride 5 --standardize --augment mirror --class-weight --windows rep
python scripts/p4_evaluate.py --ckpt checkpoints/final_v3.pth

# 실험 E9 시점의 모델과, 같은 기준(반복이 담긴 윈도우)으로 다시 채점한 결과
python scripts/p3_train.py --name final_v2 --model cnn1d_max --features leg+arm --frame-step 3 --stride 5 --standardize --augment mirror --class-weight
python scripts/p4_evaluate.py --ckpt checkpoints/final_v2.pth
python scripts/p4_evaluate.py --ckpt checkpoints/final_v2.pth --rep-only
python scripts/eval_extra_test.py      # 학습에 없는 사람(s2)의 영상으로 모델 비교
python scripts/eval_extra_test.py --dir data/extra_test_d4 --out results/test_extra_d4.md   # 얕게만 더 찍은 영상(12/20)

# 서술형 평가(12/17) 시점의 최종 모델 (실험 E1~E5 의 결과)
python scripts/p3_train.py --name final_cnn1d --model cnn1d --features angle+arm --frame-step 3 --stride 5 --standardize
python scripts/p4_evaluate.py --ckpt checkpoints/final_cnn1d.pth
```

원본 영상이 있으면(작성자) `data/raw_videos/<클래스>/` 와 `data/test_videos/<클래스>/` 에 넣고 같은 명령을 실행한다.
그러면 키포인트 추출(`p1_extract_keypoints.py`)부터 시작한다.

## 3. 데모

```bash
# 레포만으로 실행: 키포인트를 뼈대 애니메이션으로 그리고 그 위에 예측 라벨과 확신도를 표시
python scripts/p5_demo_overlay.py --keypoints data/test_keypoints/<클래스>/<파일>.npz

# 원본 영상이 있을 때: 영상 위에 표시
python scripts/p5_demo_overlay.py --video <영상 경로>
python scripts/p5_demo_overlay.py --video <영상 경로> --mosaic-face   # 얼굴을 모자이크로 가린다 (제출한 데모 영상에 사용)
```

결과 영상은 `results/demo/` 에 저장된다. 모델을 바꾸려면 `--ckpt checkpoints/<이름>.pth` 를 붙인다.

## 4. 결과 요약

<!-- RESULTS:START -->
자동 생성: `scripts/update_readme.py` (2026-12-20)

**데이터** (영상 수. 분할은 영상 단위)

| 클래스 | train | val | test | 전체 길이(초) |
|---|---|---|---|---|
| jack_half | 3 | 1 | 1 | 34 |
| jack_ok | 3 | 1 | 1 | 38 |
| lunge_half | 3 | 1 | 1 | 51 |
| lunge_ok | 6 | 2 | 2 | 123 |
| squat_half | 3 | 1 | 1 | 52 |
| squat_ok | 3 | 1 | 1 | 76 |
| 합계 | 21 | 7 | 7 | 374 |

**베이스라인 MLP** (입력: 후처리(S1~S3)한 좌표 99차원 × 30프레임 윈도우)

| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |
|---|---|---|---|---|---|
| 검증 (val) | 7 | 198 | 0.616 | 0.466 | 0.571 |
| 테스트 (학습에 쓰지 않은 영상) | 7 | 143 | 0.587 | 0.442 | 0.714 |

**서술형 평가(12/17) 시점의 최종 모델** `final_cnn1d` (cnn1d, 특징 angle+arm. 실험 과정은 `results/experiments.md`)

| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |
|---|---|---|---|---|---|
| 검증 (val) | 7 | 172 | 0.843 | 0.801 | 1.000 |
| 테스트 (학습에 쓰지 않은 영상) | 7 | 116 | 0.819 | 0.754 | 0.857 |
| 테스트, 반복이 담긴 윈도우만 | 7 | 100 | 0.870 | 0.824 | 1.000 |

**평가 이후 중간 모델** `final_v2` (cnn1d_max, 특징 leg+arm. 실험 과정은 `results/experiments.md`)

| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |
|---|---|---|---|---|---|
| 검증 (val) | 7 | 172 | 0.901 | 0.873 | 1.000 |
| 테스트 (학습에 쓰지 않은 영상) | 7 | 116 | 0.845 | 0.792 | 1.000 |
| 테스트, 반복이 담긴 윈도우만 | 7 | 100 | 0.920 | 0.888 | 1.000 |

**최종 모델** `final_v3` (cnn1d_max, 특징 leg+arm. 실험 과정은 `results/experiments.md`)

| 평가 | 영상 수 | 윈도우 수 | 윈도우 정확도 | 윈도우 macro-F1 | 영상 정확도 |
|---|---|---|---|---|---|
| 검증 (val) | 7 | 152 | 0.993 | 0.989 | 1.000 |
| 테스트 (학습에 쓰지 않은 영상) | 7 | 100 | 0.990 | 0.991 | 1.000 |

이 모델은 반복의 극점이 담긴 윈도우만으로 학습하고 채점했다 (실험 E11, E12). 위 모델들의 같은 기준 결과는 '테스트, 반복이 담긴 윈도우만' 줄이다.

최종 모델의 테스트 혼동 행렬

<img src="results/cm_test_final_v3.png" width="330">

**다른 사람(s2) 영상** (학습에 없는 사람·장소. 평가 이후 추가. O/X 는 영상 단위 예측, 괄호는 확신도)

| 영상 | 정답 | baseline_mlp | final_cnn1d | diag_leg_cnn1d | final_v2 | final_v3 |
|---|---|---|---|---|---|---|
| lunge_half/s2_mix_d3_01 | lunge_half | X jack_ok (0.32) | X lunge_ok (0.97) | O lunge_half (1.00) | O lunge_half (0.96) | O lunge_half (0.99) |
| lunge_ok/s2_mix_d3_01 | lunge_ok | O lunge_ok (0.84) | O lunge_ok (1.00) | O lunge_ok (0.99) | O lunge_ok (1.00) | O lunge_ok (1.00) |
| lunge_ok/s2_mix_d3_02 | lunge_ok | O lunge_ok (0.33) | O lunge_ok (1.00) | O lunge_ok (0.88) | O lunge_ok (1.00) | O lunge_ok (1.00) |
| squat_half/s2_mix_d3_01 | squat_half | X lunge_ok (0.52) | X squat_ok (1.00) | X squat_ok (1.00) | X squat_ok (1.00) | X squat_ok (0.65) |
| squat_ok/s2_mix_d3_01 | squat_ok | O squat_ok (0.51) | O squat_ok (1.00) | O squat_ok (1.00) | O squat_ok (1.00) | O squat_ok (1.00) |

s2 영상은 실패 원인을 찾는 데 썼으므로(E6) 독립된 테스트 점수가 아니다. `data/extra_test_s2/README.md`

**얕게 추가 영상(d4)** (본인, 학습과 같은 방, 다른 날. 12/20 추가. 모델은 이 영상을 보기 전에 정한 그대로)

| 영상 | 정답 | baseline_mlp | final_cnn1d | diag_leg_cnn1d | final_v2 | final_v3 |
|---|---|---|---|---|---|---|
| lunge_half/s1_front_d4_01 | lunge_half | X lunge_ok (0.94) | O lunge_half (0.77) | O lunge_half (0.86) | O lunge_half (0.84) | O lunge_half (0.99) |
| lunge_half/s1_front_d4_02 | lunge_half | X lunge_ok (0.67) | O lunge_half (0.93) | O lunge_half (1.00) | O lunge_half (0.93) | O lunge_half (0.99) |
| squat_half/s1_front_d4_01 | squat_half | O squat_half (0.45) | O squat_half (1.00) | O squat_half (1.00) | O squat_half (1.00) | O squat_half (1.00) |
| squat_half/s1_front_d4_03 | squat_half | X squat_ok (0.43) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) | 윈도우 없음 (영상이 너무 짧음) |

1~2회만 담은 짧은 구간이다. 2초보다 짧은 영상은 3초 윈도우 모델이 판정하지 못한다. `data/extra_test_d4/README.md`

베이스라인의 클래스별 지표 (테스트, 윈도우 단위)

| 클래스 | precision | recall | F1 | 윈도우 수 |
|---|---|---|---|---|
| jack_half | 1.000 | 0.167 | 0.286 | 6 |
| jack_ok | 0.500 | 0.571 | 0.533 | 7 |
| lunge_half | 0.000 | 0.000 | 0.000 | 26 |
| lunge_ok | 0.584 | 1.000 | 0.738 | 52 |
| squat_half | 0.556 | 0.435 | 0.488 | 23 |
| squat_ok | 0.630 | 0.586 | 0.607 | 29 |

학습 곡선

<img src="results/curve_baseline_mlp.png" width="640">

혼동 행렬 (행 = 정답, 열 = 예측, 숫자 = 윈도우 수)

<img src="results/cm_val_baseline_mlp.png" width="330"> <img src="results/cm_test_baseline_mlp.png" width="330">

후처리 전후 떨림 (점 하나 = 영상 하나, 대각선 아래 = 떨림 감소)

<img src="results/postprocess_quality.png" width="330">

자세한 수치: [`results/summary_val_baseline_mlp.md`](results/summary_val_baseline_mlp.md), [`results/summary_test_baseline_mlp.md`](results/summary_test_baseline_mlp.md), [`results/test_baseline_mlp.csv`](results/test_baseline_mlp.csv) (영상별 예측)

실험 기록 (진단, 바꾼 것, 결과, 해석): [`results/experiments.md`](results/experiments.md)
<!-- RESULTS:END -->

## 평가 이후 변경 사항 (12/17 서술형 평가 뒤, 12/19~12/20)

실험 E10~E12 와 최종 모델 `final_v3` 는 12/20 에 추가했다.

서술형 평가 때의 최종 모델은 `final_cnn1d` (실험 E1~E5) 이다. 그 뒤에 바꾼 것과 이유:

| 바꾼 것 | 이유 |
|---|---|
| 다른 사람(s2)의 영상 6개 구간 추가 → `data/extra_test_s2/` | 촬영한 사람이 한 명이라 다른 사람에서 확인하지 못했다는 한계를 직접 확인하려고 |
| 실험 E6: 입력에서 고관절 굽힘·몸통 기울기·골반 높이 제외 (15 → 11차원) | `final_cnn1d` 가 s2 의 런지 얕게(무릎 52°)를 확신도 0.97 로 깊게로 예측. s2 는 상체를 숙이고 런지를 해서 이 값들이 학습 데이터의 깊게보다 컸다 |
| 실험 E7: 시간축 평균 → 시간축 최댓값 | ok 와 half 는 가장 깊은 순간에만 다른데 평균은 그 순간의 반응을 약하게 한다 |
| 실험 E8: 학습 윈도우에 좌우 반전 복사본 추가 | 학습 영상이 한 사람의 28개뿐이고 몸을 돌린 방향이 한쪽으로 치우쳐 있다 |
| 실험 E9: 학습 손실에 클래스 가중치 | 클래스마다 윈도우 수가 달라 가장 많은 lunge_ok 쪽으로 학습이 기운다 |
| 실험 E10: 입력에 몸이 돌아선 방향 2개 값 추가 (12/20, 채택하지 않음) | 정면에서 무릎 굽힘이 약 21° 작게 측정되는 것이 squat_ok recall 0.73 의 원인이라고 가정했다. 88.2 → 89.3 으로 편차 수준이고 squat_ok 는 0.72 로 그대로여서 원인이 아니었다 |
| 실험 E11: 채점 대상을 반복의 극점이 담긴 윈도우로 한정 (12/20, `har/reps.py`) | E9 가 틀린 squat_ok 윈도우 82개 중 75개가 운동을 하지 않는 구간(영상 앞에서 서 있는 구간, 방향을 바꾸는 구간)이었다. 영상의 라벨이 그런 윈도우에도 붙어 있었다. 같은 모델이 88.2 → 94.8 |
| 실험 E12: 학습에서도 그 윈도우를 제외 (12/20) | 서 있는 자세가 squat_ok, lunge_ok 라벨로 학습되어 얕은 굽힘을 깊게로 예측하는 쪽으로 기울었다. 94.8 → 96.6 |
| 최종 모델을 `final_v3` (E12) 로 교체. E9 시점의 모델은 `final_v2` | 반복이 담긴 테스트 윈도우 100개에서 `final_cnn1d` 87.0%, `final_v2` 92.0%, `final_v3` 99.0%. 테스트 영상 7개 중 6개 → 7개 → 7개 |
| 윈도우 길이의 2/3 이상인 짧은 영상은 마지막 자세를 이어 붙여 윈도우 1개를 만듦 (`har/windows.py`) | 3초가 안 되는 영상(s2 의 2.8초 구간)은 예측을 낼 수 없었다 |
| 얕게 영상 5개 구간 추가 (12/20) → `data/extra_test_d4/` | 얕게 클래스의 테스트 영상이 운동마다 1개뿐이었다. 테스트에만 쓰고 학습과 모델은 그대로 두었다 |

남은 한계: 반복이 담기지 않은 구간에서도 모델은 여섯 클래스 중 하나를 출력한다 (테스트의 그런 윈도우 16개 중 `final_v3` 의 예측이 영상 라벨과 같은 것은 7개). '동작 없음' 판정은 만들지 못했다.
극점은 라벨 기준의 측정값에서 찾으므로 정답을 아는 데이터의 학습과 채점에만 쓴다. 데모 화면(`p5_demo_overlay.py`)은 모든 구간의 예측을 그대로 보여 준다.

남은 실패: s2 의 스쿼트 얕게(무릎 63°, 2.8초)는 `final_v2` 와 `final_v3` 모두 깊게로 예측한다 (확신도 1.00 → 0.65). 팔 특징을 학습 평균값으로 바꿔 넣어도 예측이 바뀌지 않아
팔 자세(s2 는 손을 가슴 앞에 모으고, 학습 데이터는 팔을 앞으로 든다)만의 문제는 아니다. 영상이 짧아 서 있는 구간이 거의 없는 점이 학습 윈도우와 다르다. 원인은 확정하지 못했다.

## 실험과 오답 분석

```bash
python scripts/analyze_errors.py                    # 헷갈린 클래스 쌍, 영상별 정확도, 틀린 구간의 시각
python scripts/run_experiments.py                   # experiments.py 의 실험을 영상 단위 5-fold × 시드 3개로 비교
python scripts/run_experiments.py --leave-out view  # 카메라 각도 하나를 빼고 학습해 처음 보는 각도로 검증
python scripts/report_figures.py                   # 보고서에 넣은 그림을 results/report/ 에 다시 만든다 (영상 캡처 제외)
```

실험은 `experiments.py` 에 적는다. 실험 하나는 앞 실험의 결과에서 찾은 문제 하나에 대해 한 가지만 바꾼 것이다.
진단, 바꾼 것, 결과, 해석을 모은 표가 `results/experiments.md` 에 만들어진다.

## 파이프라인

| 단계 | 스크립트 | 하는 일 | 제공 코드에서 대응하는 파일 |
|---|---|---|---|
| 1 | `p1_extract_keypoints.py` | 영상 → 3D 키포인트 `npz`. MediaPipe 설정과 `data` 배열 형식은 제공 코드와 같고, 후처리에 필요한 fps·전체 프레임 수·2D 좌표를 덧붙여 저장 | `p1_create_raw_keypoints.py` |
| 2 | `p1_2_post_process.py` | 후처리: S1 빈 프레임 보간, S2 튐 제거, S3 스무딩, S4 바닥 보정 (과제 3 에서 만든 방법). 영상별 품질 표 | `p1_2_post_processing.py` |
| 3 | `p2_build_dataset.py` | 영상 단위 분할, 30프레임 윈도우(15프레임 간격) | `p2_create_dataset.py` |
| 4 | `p3_train.py` | 학습. 인자 없이 실행하면 제공 베이스라인 MLP (같은 구조, 같은 하이퍼파라미터, 같은 시드) | `p3_train_mlp.py` |
| 5 | `p4_evaluate.py` | 테스트 영상 평가, 혼동 행렬, 영상별 예측 표 | `p4_predict.py` |
| 6 | `p5_demo_overlay.py` | 예측 라벨을 영상 또는 뼈대 애니메이션 위에 표시 | |

학습에 넣는 좌표는 `--keypoints` 로 고른다. 기본은 `clean` 이다.

| 값 | 내용 |
|---|---|
| `raw` | 후처리 없음. 제공 `p2_create_dataset.py` → `p3_train_mlp.py` 를 그대로 실행한 것과 같은 데이터·같은 결과 |
| `provided` | 제공 후처리 (발끝 기준 높이 보정) |
| `clean` | S1~S3. 좌표 원점은 골반 중심 그대로 |
| `target` | S1~S4. 바닥 보정까지 적용 |

어느 입력이 나은지는 `experiments.py` 에 좌표 종류만 바꾼 실험을 추가해 비교한다.

```bash
python scripts/p3_train.py --name baseline_raw --keypoints raw
```

## 폴더 구조

```
README.md, requirements.txt
config.py                  경로와 기본 하이퍼파라미터 (제공 코드와 같은 값)
experiments.py             실험 목록 (실험마다 진단, 바꾼 것, 설정, 해석)
scripts/                   위 표의 스크립트
  run_baseline.py          1~5 단계를 한 번에 실행하고 README 의 결과 요약을 갱신
  run_experiments.py       experiments.py 의 실험을 영상 단위 교차검증과 시드 반복으로 비교
  analyze_errors.py        오답 분석 (헷갈린 쌍, 조건별 정확도, 틀린 구간)
  check_labels.py          영상마다 라벨 기준에 맞게 찍혔는지 확인 (무릎 굽힘, 손목 높이)
  update_readme.py         results/ 의 수치로 README 결과 요약을 다시 씀
  freeze_requirements.py   실행 환경의 패키지 버전을 requirements.txt 에 기록
  make_upload_folder.py    깃허브 웹 업로드용 폴더 만들기 (영상 제외)
  p0_make_synthetic.py     합성 키포인트 (데이터 없이 코드 동작만 확인할 때)
har/                       공통 코드: 키포인트 읽기, 후처리, 윈도우, 특징, 모델, 학습, 그림
data/
  labels.json              클래스 이름 → 정수 라벨
  metadata.csv             영상별 클래스, 프레임 수, 분할(train / val / test)
  extract_log.csv          영상별 fps, 검출률
  postprocess_log.csv      영상별 후처리 전후 품질 지표
  raw_keypoints/<클래스>/   학습·검증용 키포인트
  test_keypoints/<클래스>/  학습에 쓰지 않는 테스트 키포인트
  dataset/                 제공 p3_train_mlp.py 가 읽는 형식의 X_train.npy 등
checkpoints/               학습된 모델
results/                   학습 곡선, 혼동 행렬, 요약
```

## 레포에 올리지 않는 것

- 원본 영상 (`data/raw_videos/`, `data/test_videos/`): 사람이 찍혀 있어 키포인트만 올린다.
- `data/processed/`, `results/demo/`: 스크립트가 다시 만든다.

## 평가 규칙

- 분할은 항상 영상 단위다. 한 영상에서 나온 윈도우들은 15프레임씩 겹치므로, 윈도우(프레임) 단위로 나누면 거의 같은 데이터가 학습과 검증 양쪽에 들어간다.
- 테스트 영상(`data/test_keypoints/`)은 모델과 설정을 고르는 데 쓰지 않는다. 실험 E0~E9 의 비교는 모두 학습용 영상 28개의 교차검증이다.
- 테스트 영상으로 평가한 횟수: `final_cnn1d` 1회(서술형 평가 전), 평가 이후에 E6 설정의 진단 모델 `diag_leg_cnn1d` 1회(윈도우 정확도 0.784), `final_v2` 1회, `final_v3` 1회. `--rep-only` 재채점은 같은 예측에서 윈도우만 골라 다시 센 것이다.
- 다른 사람(s2) 영상은 실패 원인을 찾는 데 썼다(E6). 그래서 s2 결과는 독립된 테스트 점수가 아니라 원인 확인용이다.

## 데이터 없이 코드만 확인하기

```bash
python scripts/p0_make_synthetic.py
python scripts/run_baseline.py --data-root data_synth
```

합성 데이터의 결과는 `results_data_synth/` 에 따로 저장되며 프로젝트 결과가 아니다.
