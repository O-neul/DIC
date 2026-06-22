# QUB command log

이 파일은 지금까지 터미널에서 실행한 주요 명령을 기록하기 위한 문서입니다.
실제 재실행은 `experiments/qub_run_manifest.csv`와 `experiments/run_from_manifest.py`를 사용하는 것을 권장합니다.

---

## 1. Manifest / split / preprocessing

```powershell
python scripts/01_make_manifest.py --project-root .
python scripts/02_finalize_manifest.py --project-root . --auto-exclude-missing-qub-label
python scripts/03_make_qub_splits.py --project-root .
python scripts/03b_make_qub_three_smartphones_indomain_splits.py --project-root .
python scripts/04_preprocess_qub_images.py --project-root . --limit 20 --overwrite
python scripts/04_preprocess_qub_images.py --project-root . --overwrite
```

---

## 2. CUDA sanity check

```powershell
python scripts/05_train_qub_cnn_baseline.py `
  --project-root . `
  --split-file data/splits/qub_indomain_seed42.csv `
  --input-type raw_rgb `
  --model resnet18 `
  --epochs 2 `
  --batch-size 8 `
  --limit-train 40 `
  --limit-val 20 `
  --limit-test 20
```

이 run은 debug 용도이므로 최종 결과표에는 포함하지 않습니다.

---

## 3. Seed42 baseline block

이제는 아래 명령 하나로 재현할 수 있습니다.

```powershell
python experiments/run_qub_seed42_baselines.py --project-root .
```

또는 dry-run:

```powershell
python experiments/run_qub_seed42_baselines.py --project-root . --dry-run
```

---

## 4. Lab + Samsung S7 multiseed block

```powershell
python experiments/run_lab_s7_multiseed.py --project-root .
```

---

## 5. Result collection and reporting

```powershell
python scripts/06_collect_qub_cnn_results.py --project-root .
python scripts/07_summarize_qub_results.py --project-root .
python experiments/make_qub_result_tables_and_figures.py --project-root .
```
