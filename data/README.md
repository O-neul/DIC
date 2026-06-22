New-Item -ItemType Directory -Force -Path .\data | Out-Null

@"
# Data directory guide

이 repository에는 대용량 raw image와 processed image를 포함하지 않는다.

대용량 데이터는 공유 드라이브를 통해 전달한다.

## Required directory structure

프로젝트 루트 기준으로 아래 구조를 맞춘다.

```text
data/
├── raw/
│   ├── qub_ph/
│   └── materialscloud/
│
├── processed/
│   ├── manifests/
│   └── qub/
│       ├── qub_preprocess_manifest.csv
│       ├── images_raw_rgb/
│       ├── images_bg_subtracted_rgb/
│       ├── images_lab/
│       └── images_lab_preview/
│
└── splits/