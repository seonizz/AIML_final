# 영상 기반 행동 인식 (AI·머신러닝 기말 프로젝트)

직접 촬영한 영상에서 MediaPipe 3D 키포인트(관절 33개 × 좌표 3개)를 뽑고, 30프레임 길이의 키포인트 시퀀스로 행동 클래스를 분류한다.
클래스는 `data/raw_keypoints/` 아래의 폴더 이름이다. 클래스를 바꾸거나 늘릴 때 코드는 고치지 않는다.

이 레포에는 원본 영상이 없고 키포인트 파일만 있다. 아래 명령은 키포인트에서 시작해 같은 결과를 다시 만든다.

## 1. 환경과 설치

Python 3.10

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
python scripts/p2_build_dataset.py     # 영상 단위 train/val 분할, (N, 30, 99) 데이터셋
python scripts/p3_train.py             # 제공 베이스라인 MLP 학습 -> checkpoints/baseline_mlp.pth
python scripts/p4_evaluate.py          # 학습에 쓰지 않은 테스트 영상 평가
```

원본 영상이 있으면(작성자) `data/raw_videos/<클래스>/` 와 `data/test_videos/<클래스>/` 에 넣고 같은 명령을 실행한다.
그러면 키포인트 추출(`p1_extract_keypoints.py`)부터 시작한다.

## 3. 데모

```bash
# 레포만으로 실행: 키포인트를 뼈대 애니메이션으로 그리고 그 위에 예측 라벨과 확신도를 표시
python scripts/p5_demo_overlay.py --keypoints data/test_keypoints/<클래스>/<파일>.npz

# 원본 영상이 있을 때: 영상 위에 표시
python scripts/p5_demo_overlay.py --video <영상 경로>
```

결과 영상은 `results/demo/` 에 저장된다. 모델을 바꾸려면 `--ckpt checkpoints/<이름>.pth` 를 붙인다.

## 4. 결과 요약

<!-- RESULTS:START -->
아직 결과가 없습니다. `python scripts/run_baseline.py` 를 실행하면 이 부분이 채워집니다.
<!-- RESULTS:END -->

## 실험과 오답 분석

```bash
python scripts/analyze_errors.py                    # 헷갈린 클래스 쌍, 영상별 정확도, 틀린 구간의 시각
python scripts/run_experiments.py                   # experiments.py 의 실험을 영상 단위 5-fold × 시드 3개로 비교
python scripts/run_experiments.py --leave-out view  # 카메라 각도 하나를 빼고 학습해 처음 보는 각도로 검증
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
- 테스트 영상(`data/test_keypoints/`)은 모델과 설정을 고르는 데 쓰지 않는다.

## 데이터 없이 코드만 확인하기

```bash
python scripts/p0_make_synthetic.py
python scripts/run_baseline.py --data-root data_synth
```

합성 데이터의 결과는 `results_data_synth/` 에 따로 저장되며 프로젝트 결과가 아니다.
