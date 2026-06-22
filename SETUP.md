# DIC Project Setup

이 문서는 DIC pH image robustness 실험을 재현하기 위한 환경 설정 및 실행 순서입니다.

---

## 1. 권장 환경

- OS: Windows 10/11
- Python: 3.11 권장
- GPU: NVIDIA GPU 권장
- CUDA: 로컬 CUDA Toolkit 버전과 PyTorch CUDA wheel 버전이 반드시 같을 필요는 없음
- 개발환경: VS Code

---

## 2. 저장소 clone

```powershell
git clone <repo-url>
cd DIC
```

---

## 3. Python 가상환경 생성

프로젝트 폴더 안에 `.dic` 가상환경을 만듭니다.

```powershell
py -3.11 -m venv .dic
.\.dic\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

PowerShell에서 실행 정책 오류가 나면 아래 명령을 먼저 실행합니다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.dic\Scripts\Activate.ps1
```

가상환경이 활성화되면 터미널 앞에 `(.dic)`가 붙어야 합니다.

```text
(.dic) PS C:\...\DIC>
```

---

## 4. PyTorch GPU 버전 설치

먼저 CUDA 12.8 wheel을 설치합니다.

```powershell
pip install -r requirements-torch-cu128.txt --index-url https://download.pytorch.org/whl/cu128
```

만약 설치가 실패하면 CUDA 12.6 wheel을 사용합니다.

```powershell
pip install -r requirements-torch-cu126.txt --index-url https://download.pytorch.org/whl/cu126
```

---

## 5. 나머지 패키지 설치

```powershell
pip install -r requirements.txt
```

---

## 6. GPU 인식 확인

```powershell
nvidia-smi
```

그다음 PyTorch에서 GPU를 인식하는지 확인합니다.

```powershell
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
```

정상이라면 아래처럼 나옵니다.

```text
True
12.8
NVIDIA GeForce ...
```

또는 CUDA wheel에 따라 `12.6`이 나올 수 있습니다.

---

## 7. VS Code 인터프리터 설정

VS Code에서 다음 순서로 가상환경을 선택합니다.

```text
Ctrl + Shift + P
→ Python: Select Interpreter
→ .dic\Scripts\python.exe 선택
```

선택할 Python 경로 예시:

```text
C:\...\DIC\.dic\Scripts\python.exe
```

---

## 8. 데이터 폴더 구조

원본 데이터는 Git에 올리지 않습니다.  
각자 아래 구조로 데이터를 배치해야 합니다.

```text
DIC/
└── data/
    └── raw/
        ├── qub_ph/
        │   ├── benchmark/
        │   ├── three_smartphones/
        │   ├── color_subtraction_validation/
        │   └── special_ph_strip/
        │
        └── materialscloud/
            ├── all_original_figures/
            ├── calibration_images/
            ├── calibration_data/
            └── field_metadata/
```

QUB 데이터는 다음처럼 정리합니다.

```text
data/raw/qub_ph/
├── benchmark/
│   ├── benchmark_train/
│   └── benchmark_test/
│
├── three_smartphones/
│   ├── iphone6p_train/
│   ├── iphone6p_test/
│   ├── samsung_j5_train/
│   ├── samsung_j5_test/
│   ├── samsung_s7_train/
│   └── samsung_s7_test/
│
├── color_subtraction_validation/
│   ├── blue/
│   ├── red/
│   └── training_reference/
│
└── special_ph_strip/
    ├── milk/
    └── wine/
```

---

## 9. Manifest 생성

원본 데이터가 준비되면 manifest를 생성합니다.

```powershell
python scripts/01_make_manifest.py --project-root .
```

생성되는 주요 파일:

```text
data/interim/manifests/manifest_materials_base_v2.csv
data/interim/manifests/manifest_qub_base_v2.csv
data/interim/manifests/manifest_all_base_v2.csv
```

---

## 10. Manifest 확정

```powershell
python scripts/02_finalize_manifest.py --project-root . --auto-exclude-missing-qub-label
```

생성되는 주요 파일:

```text
data/processed/manifests/manifest_all.csv
data/processed/manifests/manifest_materials.csv
data/processed/manifests/manifest_qub.csv
data/processed/manifests/manifest_qub_supervised.csv
data/processed/manifests/manifest_qub_three_smartphones_supervised.csv
```

---

## 11. QUB split 생성

```powershell
python scripts/03_make_qub_splits.py --project-root .
```

생성되는 주요 split 파일:

```text
data/splits/qub_indomain_seed42.csv
data/splits/qub_lopo_holdout_iphone6p_seed42.csv
data/splits/qub_lopo_holdout_samsung_j5_seed42.csv
data/splits/qub_lopo_holdout_samsung_s7_seed42.csv
```

---

## 12. QUB 이미지 전처리

먼저 20장만 테스트합니다.

```powershell
python scripts/04_preprocess_qub_images.py --project-root . --limit 20 --overwrite
```

정상적으로 `ok 20`이 나오면 전체 데이터를 전처리합니다.

```powershell
python scripts/04_preprocess_qub_images.py --project-root . --overwrite
```

정상 출력 예시:

```text
Rows to process: 371
preprocess_status ok 371
```

생성되는 주요 파일:

```text
data/processed/qub/qub_preprocess_manifest.csv
data/processed/qub/images_raw_rgb/
data/processed/qub/images_bg_subtracted_rgb/
data/processed/qub/images_lab/
data/processed/qub/images_lab_preview/
```

---

## 13. CNN 학습 테스트

먼저 작은 데이터로 학습 코드가 돌아가는지 확인합니다.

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

정상이라면 아래와 비슷하게 출력됩니다.

```text
Device: cuda
Epoch 001/2 ...
Epoch 002/2 ...
Done.
Saved outputs to:
outputs/qub_cnn_baseline/...
```

---

## 14. 첫 전체 baseline 학습

```powershell
python scripts/05_train_qub_cnn_baseline.py `
  --project-root . `
  --split-file data/splits/qub_indomain_seed42.csv `
  --input-type raw_rgb `
  --model resnet18 `
  --epochs 25 `
  --batch-size 16 `
  --use-class-weights
```

GPU memory 부족 오류가 나면 batch size를 줄입니다.

```powershell
--batch-size 8
```

---

## 15. Leave-one-phone-out 실험

기기 일반화 성능을 보기 위해 아래 세 실험을 실행합니다.

### Holdout iPhone 6 Plus

```powershell
python scripts/05_train_qub_cnn_baseline.py `
  --project-root . `
  --split-file data/splits/qub_lopo_holdout_iphone6p_seed42.csv `
  --input-type raw_rgb `
  --model resnet18 `
  --epochs 25 `
  --batch-size 16 `
  --use-class-weights
```

### Holdout Samsung J5

```powershell
python scripts/05_train_qub_cnn_baseline.py `
  --project-root . `
  --split-file data/splits/qub_lopo_holdout_samsung_j5_seed42.csv `
  --input-type raw_rgb `
  --model resnet18 `
  --epochs 25 `
  --batch-size 16 `
  --use-class-weights
```

### Holdout Samsung S7

```powershell
python scripts/05_train_qub_cnn_baseline.py `
  --project-root . `
  --split-file data/splits/qub_lopo_holdout_samsung_s7_seed42.csv `
  --input-type raw_rgb `
  --model resnet18 `
  --epochs 25 `
  --batch-size 16 `
  --use-class-weights
```

---

## 16. 결과 확인

학습 결과는 아래 폴더에 저장됩니다.

```text
outputs/qub_cnn_baseline/
```

예시:

```text
outputs/qub_cnn_baseline/qub_indomain_seed42_raw_rgb_resnet18_seed42/
├── best_model.pt
├── train_log.csv
├── metrics_summary.csv
├── predictions_train.csv
├── predictions_val.csv
├── predictions_test.csv
├── confusion_matrix_test.csv
├── classification_report_test.csv
├── label_mapping.json
├── normalization_stats.json
└── run_config.json
```

성능 요약 확인:

```powershell
Import-Csv .\outputs\qub_cnn_baseline\qub_indomain_seed42_raw_rgb_resnet18_seed42\metrics_summary.csv |
Format-Table -AutoSize
```

Confusion matrix 확인:

```powershell
Import-Csv .\outputs\qub_cnn_baseline\qub_indomain_seed42_raw_rgb_resnet18_seed42\confusion_matrix_test.csv |
Format-Table -AutoSize
```

---

## 17. Git에 올리지 않는 파일

아래 파일과 폴더는 Git에 올리지 않습니다.

```text
.dic/
data/raw/
data/interim/
data/processed/qub/images_raw_rgb/
data/processed/qub/images_bg_subtracted_rgb/
data/processed/qub/images_lab/
data/processed/qub/images_lab_preview/
outputs/
*.pt
*.pth
*.ckpt
*.zip
```

---

## 18. Git에 올리는 파일

아래 파일은 공유합니다.

```text
scripts/
requirements.txt
requirements-torch-cu128.txt
requirements-torch-cu126.txt
requirements-lock-local.txt
.gitignore
SETUP.md
data/processed/manifests/
data/splits/
```

---

## 19. 현재 baseline 기준

현재까지 확인된 baseline 테스트 조건:

```text
Input: raw_rgb
Model: ResNet18
Split: qub_indomain_seed42
Device: CUDA
Train limit: 40
Val limit: 20
Test limit: 20
Epochs: 2
Status: success
```