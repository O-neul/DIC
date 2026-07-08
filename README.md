# QUB Three-Smartphone Color Feature EDA

## 1. 분석 목적

본 분석은 QUB pH 이미지 데이터 중 three-smartphones subset을 대상으로, 같은 pH class라도 스마트폰 기기가 달라지면 색상 feature 분포가 달라지는지 확인하기 위해 수행하였다.

이전 CNN baseline 실험에서는 raw RGB 기반 모델이 three-smartphones in-domain split에서는 비교적 높은 성능을 보였지만, leave-one-phone-out 평가에서는 성능이 크게 하락하였다. 따라서 본 분석에서는 그 성능 저하가 스마트폰별 색상 분포 차이와 관련되는지 feature 수준에서 확인하고자 하였다.

핵심 질문은 다음과 같다.

- 같은 acidic, neutral, alkaline class라도 phone_id에 따라 색상 분포가 달라지는가?
- raw RGB feature에는 스마트폰 기기별 색감 차이가 나타나는가?
- background-subtracted RGB에서는 phone별 분리가 줄어드는가?
- 이러한 색상 분포 차이가 LOPO 성능 저하를 설명하는 근거가 될 수 있는가?

## 2. 사용 데이터

사용한 manifest 파일은 다음과 같다.

C:\Users\hyj32\2026_과기대학술제\manifest_qub_three_smartphones_supervised.csv

분석 조건은 다음과 같다.

- dataset == qub_ph
- subset == three_smartphones
- exclude == 0
- label_class in acidic, neutral, alkaline
- phone_id in iphone6p, samsung_j5, samsung_s7

분석에 사용한 전체 샘플 수는 170장이다.

스마트폰별 샘플 수는 다음과 같다.

{'iphone6p': 57, 'samsung_s7': 57, 'samsung_j5': 56}

pH class별 샘플 수는 다음과 같다.

{'acidic': 63, 'neutral': 56, 'alkaline': 51}

## 3. 추출한 feature

각 이미지에서 ROI 영역을 기준으로 색상 feature를 추출하였다.

raw RGB 이미지에서는 다음 feature를 추출하였다.

- mean_R
- mean_G
- mean_B
- std_R
- std_G
- std_B

background-subtracted RGB 이미지에서는 다음 feature를 추출하였다.

- bg_mean_R
- bg_mean_G
- bg_mean_B
- bg_std_R
- bg_std_G
- bg_std_B

Lab 색공간에서는 다음 feature를 추출하였다.

- mean_L
- mean_a
- mean_b
- std_L
- std_a
- std_b

생성된 feature 파일은 다음 위치에 저장하였다.

C:\Users\hyj32\2026_과기대학술제\outputs\tables\qub_threephone_color_features.csv

## 4. 주요 그림

### Figure 1. Phone별 Lab a-b scatter plot

파일명:

figure1_lab_ab_scatter_by_phone.png

이 그림은 Lab 색공간에서 mean_a와 mean_b를 이용해 pH class별 색상 분포를 스마트폰별로 나타낸 것이다.

그림을 보면 같은 label_class라도 phone별로 점들의 위치가 다르게 나타난다. 특히 acidic class는 iPhone6p에서는 mean_b가 낮은 영역에 위치하지만, Samsung J5와 Samsung S7에서는 mean_b가 높은 영역에 위치한다.

### Figure 2. pH class별 phone 색 분포

파일명:

figure2_lab_boxplots_by_phone_label.png

이 그림은 mean_L, mean_a, mean_b가 phone_id와 label_class에 따라 어떻게 달라지는지 boxplot으로 나타낸 것이다.

mean_L은 밝기 정보를 나타내며, mean_a와 mean_b는 색상 축을 나타낸다. 같은 pH class 안에서도 스마트폰별 boxplot의 위치가 다르게 나타나므로, 스마트폰 기기에 따라 색상 feature 분포가 달라진다는 것을 확인할 수 있다.

### Figure 3. raw RGB와 background-subtracted RGB의 phone separation 비교

파일명:

figure3_raw_vs_bgsub_pca_phone_separation.png

이 그림은 raw RGB feature와 background-subtracted RGB feature를 각각 PCA로 2차원 축소하여 phone별 분리를 비교한 것이다.

raw RGB feature PCA에서는 PC1과 PC2가 각각 약 0.51, 0.27의 설명분산비를 보였고, phone별 점들이 비교적 뚜렷하게 나뉘었다. 이는 원본 RGB feature 안에 스마트폰 기기별 색감 차이가 포함되어 있음을 의미한다.

background-subtracted RGB feature PCA에서는 PC1과 PC2가 각각 약 0.48, 0.34의 설명분산비를 보였다. background subtraction 이후에도 phone별 분리가 완전히 사라지지는 않았으므로, 배경 제거만으로 phone-specific color shift가 완전히 해결되지는 않는 것으로 보인다.

## 5. 관찰 결과

첫째, 같은 pH class 안에서도 phone별 Lab 색상값 차이가 나타났다.

예를 들어 acidic class의 mean_b 평균은 다음과 같았다.

- iPhone6p: 1.64
- Samsung J5: 36.62
- Samsung S7: 32.19

acidic class에서 mean_b의 phone별 평균 범위는 약 34.98로 나타났다. 이는 같은 산성 class라도 iPhone6p와 Samsung 계열 스마트폰에서 Lab b축 색상 분포가 크게 다르다는 것을 의미한다.

둘째, neutral class에서도 phone별 색상 차이가 나타났다.

neutral class의 mean_b 평균은 다음과 같았다.

- iPhone6p: -1.86
- Samsung J5: 24.22
- Samsung S7: 18.59

neutral class의 mean_b phone별 평균 범위는 약 26.08였고, mean_a phone별 평균 범위도 약 15.09로 나타났다. 따라서 중성 class에서도 스마트폰별 색상 분포 차이가 존재한다.

셋째, alkaline class는 acidic이나 neutral에 비해 mean_b의 phone별 차이가 상대적으로 작았다.

alkaline class의 mean_b phone별 평균 범위는 약 5.72로 나타났다. 다만 mean_a와 밝기 축에서는 여전히 phone별 차이가 존재하므로, alkaline class에서도 완전히 phone-invariant한 분포라고 보기는 어렵다.

넷째, raw RGB feature PCA에서는 phone별 분리가 뚜렷하게 나타났다. 특히 iPhone6p는 Samsung J5 및 Samsung S7과 다른 영역에 위치하는 경향을 보였다. 이는 raw RGB feature가 pH class뿐만 아니라 phone_id 정보도 함께 포함하고 있음을 시사한다.

다섯째, background-subtracted RGB feature에서도 phone별 분리가 완전히 제거되지는 않았다. 따라서 background subtraction은 일부 색상 차이를 줄일 수는 있지만, 모든 smartphone domain shift를 해결하는 충분한 방법은 아닌 것으로 보인다.

## 6. LOPO 성능 저하와의 연결 가능성

이전 CNN 실험에서 raw RGB 기반 모델은 three-smartphones in-domain split에서는 높은 성능을 보였지만, leave-one-phone-out 조건에서는 성능이 크게 하락하였다.

본 feature-level EDA 결과는 그 이유를 설명하는 근거가 될 수 있다. 같은 acidic, neutral, alkaline class라도 smartphone에 따라 Lab 및 RGB 색상 분포가 다르게 나타났기 때문이다.

즉, CNN이 in-domain 조건에서는 같은 phone 분포를 train/test에서 모두 접하기 때문에 높은 성능을 낼 수 있다. 그러나 LOPO 조건에서는 특정 phone을 학습에서 완전히 제외하고 테스트하기 때문에, 모델이 학습하지 못한 색상 분포가 들어오게 된다. 이 경우 모델은 pH class 자체보다 phone-specific color distribution에 영향을 받아 성능이 무너질 수 있다.

특히 raw RGB PCA에서 phone별 분리가 나타난 점과, acidic/neutral class에서 phone별 Lab mean_b 차이가 크게 나타난 점은 LOPO 성능 저하가 phone-specific color shift와 관련될 가능성을 뒷받침한다.

따라서 본 분석은 LOPO 성능 저하가 단순히 모델 구조의 문제라기보다, 스마트폰별 색감 차이와 관련된 domain shift 문제일 수 있음을 보여준다.

## 7. 한계

본 분석에는 다음과 같은 한계가 있다.

첫째, 본 분석은 ROI 영역의 평균과 표준편차 기반 feature만 사용하였다. 따라서 CNN이 실제로 사용하는 공간적 패턴이나 국소적 질감 정보까지 설명하지는 못한다.

둘째, background-subtracted RGB feature는 raw 이미지와 background 이미지의 차이를 이용해 계산하였다. 따라서 기존 CNN 실험에서 사용된 background-subtracted 이미지 생성 방식과 완전히 동일하지 않을 수 있다.

셋째, 본 분석은 three-smartphones subset에 포함된 iPhone6p, Samsung J5, Samsung S7만 대상으로 하였다. 따라서 더 많은 스마트폰 기기나 다른 촬영 조건까지 일반화하기에는 제한이 있다.

넷째, 색상 분포 차이가 LOPO 성능 저하와 관련될 가능성은 확인했지만, 이것만으로 인과관계를 완전히 증명한 것은 아니다. 모델의 성능 저하에는 데이터 수, class 불균형, ROI 품질, 학습 seed, 모델 초기화, validation 방식 등 다른 요인도 영향을 줄 수 있다.

다섯째, PCA는 6차원 RGB feature를 2차원으로 축소한 시각화이므로, 전체 feature 구조를 완전히 보여주지는 않는다.

따라서 본 분석은 CNN의 LOPO 성능 저하를 설명하기 위한 보조적 EDA로 해석해야 하며, 이후에는 domain-aware validation, color augmentation, Lab 색공간, pretrained model, XAI 분석 등을 함께 검토할 필요가 있다.
