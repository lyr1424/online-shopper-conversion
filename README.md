# 온라인 쇼핑 구매 예측

온라인 쇼핑 방문 기록으로 구매 여부를 예측해 본 프로젝트입니다. 공유 자전거나 교통량 주제와 겹치지 않는 자료를 찾다가 UCI의 온라인 쇼핑 데이터를 골랐습니다. CatBoost를 사용했고, 구매하지 않았다고만 예측하는 경우와 정확도를 비교했습니다.

## 데이터

- 세션 12,330개, 입력 변수 17개, 정답 열은 `Revenue`입니다.
- 구매 세션은 1,908개(15.5%), 미구매는 10,422개(84.5%)입니다.
- `PageValues`는 구매 결과와 가까운 값일 수 있어 입력에서 제외했습니다.
- CSV는 `data/online_shoppers_intention.csv`에 있습니다. 크기는 약 1.07MB입니다.
- 출처는 [UCI Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q)입니다. 데이터는 CC BY 4.0으로 제공됩니다.

## Colab에서 실행

1. `notebooks/Colab_실행.ipynb`를 Colab에 올려 엽니다.
2. 왼쪽 **파일** 메뉴에서 `data` 폴더를 만들고, 저장소의 CSV를 그 안에 올립니다. 파일 경로는 `/content/data/online_shoppers_intention.csv`여야 합니다.
3. **런타임 → 모두 실행**을 누릅니다. 첫 셀에서 CatBoost를 설치합니다.
4. 마지막에 검증 정확도, 테스트 정확도, 기준선 정확도와 중요 변수 5개를 확인합니다.

## GitHub에서 실행

Colab 셀에서 아래 명령을 순서대로 실행하면 저장소를 받아 모델을 실행할 수 있습니다.

```python
!git clone https://github.com/lyr1424/online-shopper-conversion.git
%cd online-shopper-conversion
%pip install -r requirements.txt
!python src/train_model.py
```

저장소를 내려받았을 때는 CSV도 함께 들어 있어 따로 올리지 않아도 됩니다.

## 내 코드에서 한 일

- `Revenue`를 정답으로 두고 `PageValues`를 뺀 나머지 변수를 사용했습니다.
- 데이터를 학습 60%, 검증 20%, 테스트 20%로 나눴습니다.
- `Month`, `VisitorType`, `Weekend`는 CatBoost의 범주형 변수로 지정했습니다.
- 학습 후에는 `.score()`로 정확도를 확인하고 CatBoost 특성 중요도 상위 5개를 출력합니다.

## 결과

- 검증 정확도: 84.51%
- 테스트 정확도: 85.00%
- 미구매만 예측하는 기준선: 84.51%

테스트 정확도는 기준선보다 약 0.49%p 높았습니다. 차이가 작아서 이 결과만으로 구매 예측이 잘 된다고 보기는 어렵습니다. 특성 중요도 상위 변수는 `ProductRelated_Duration`, `ExitRates`, `Month`, `ProductRelated`, `BounceRates`였습니다. 중요도가 높다고 해서 그 변수가 구매의 원인이라는 뜻은 아닙니다.

## 파일

```text
data/online_shoppers_intention.csv
notebooks/Colab_실행.ipynb
src/train_model.py
README.md
requirements.txt
```
