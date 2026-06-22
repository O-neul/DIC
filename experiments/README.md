# Experiments folder

이 폴더는 `scripts/`와 역할이 다릅니다.

- `scripts/`: 데이터 처리, 모델 학습, 결과 수집 기능을 수행하는 재사용 코드
- `experiments/`: 실제로 어떤 옵션으로 어떤 실험을 실행했는지 기록하고, 같은 실험을 다시 실행하는 wrapper 코드

원본 데이터, 전처리 이미지, 모델 weight는 Git에 올리지 않는 것을 권장합니다.
이 폴더의 파일들은 대부분 Git에 올려도 됩니다.

---

## 1. 실험 manifest

실험 목록은 아래 CSV에 기록합니다.

```text
experiments/qub_run_manifest.csv
```

각 행은 하나의 학습 실행입니다.

주요 열:

```text
enabled
stage
run_name
script
split_file
input_type
model
epochs
batch_size
use_class_weights
extra_args
notes
```

---

## 2. dry-run으로 명령 확인

아래 명령은 실제 학습을 하지 않고 실행될 명령만 출력합니다.

```powershell
python experiments/run_from_manifest.py --project-root . --stage seed42_baseline --dry-run
```

---

## 3. seed42 baseline 전체 실행

이미 끝난 run은 `metrics_summary.csv`가 있으면 자동으로 skip됩니다.

```powershell
python experiments/run_qub_seed42_baselines.py --project-root .
```

강제로 다시 돌리려면:

```powershell
python experiments/run_qub_seed42_baselines.py --project-root . --force
```

---

## 4. Lab + Samsung S7 multiseed 실행

```powershell
python experiments/run_lab_s7_multiseed.py --project-root .
```

---

## 5. 특정 run 하나만 실행

```powershell
python experiments/run_from_manifest.py `
  --project-root . `
  --run-name qub_lopo_samsung_s7_seed123_lab_resnet18_full
```

---

## 6. 현재 기록된 모든 실험 실행

```powershell
python experiments/run_all_recorded_qub_experiments.py --project-root .
```

주의: 이 명령은 시간이 오래 걸릴 수 있습니다. 이미 완료된 run은 자동 skip됩니다.

---

## 7. 결과 표와 그림 생성

아래 명령은 학습을 하지 않고, 기존 결과 CSV를 모아 표와 그림을 만듭니다.
기본값으로 `scripts/06_collect_qub_cnn_results.py`와 `scripts/07_summarize_qub_results.py`도 먼저 실행합니다.

```powershell
python experiments/make_qub_result_tables_and_figures.py --project-root .
```

생성 파일:

```text
outputs/tables/qub_paper_table_threephone_indomain.csv
outputs/tables/qub_paper_table_seed42_lopo.csv
outputs/tables/qub_paper_table_robustness_summary.csv
outputs/tables/qub_confusion_failure_modes.csv

outputs/figures/qub_seed42_lopo_macro_f1_by_input.png
outputs/figures/qub_seed42_indomain_vs_lopo_macro_f1.png
outputs/figures/qub_lab_s7_seed_variability.png

outputs/reports/qub_cnn_baseline_summary.md
```

결과 수집을 다시 하지 않고, 이미 만들어진 CSV만 사용하려면:

```powershell
python experiments/make_qub_result_tables_and_figures.py --project-root . --skip-refresh
```

---

## 8. 현재까지의 실험 해석 위치

현재 실험은 전체 연구 흐름 중 baseline/전처리 비교 단계입니다.

완료된 질문:

```text
1. raw_rgb CNN이 in-domain에서는 잘 맞는가?
2. raw_rgb CNN이 unseen phone에서는 무너지는가?
3. bg_subtracted_rgb가 phone shift를 줄이는가?
4. Lab 입력이 OOD 성능을 개선하는가?
5. Lab + S7 결과가 seed에 안정적인가?
```

아직 하지 않은 단계:

```text
1. pretrained ResNet18 비교
2. empirical color augmentation
3. feature-based baseline
4. Grad-CAM / XAI
5. Materials Cloud metadata merge 및 외부 검증
```
