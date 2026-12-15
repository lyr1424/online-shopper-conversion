# %% 1. 라이브러리
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split

# %% 2. 데이터 불러오기
# CSV는 data 폴더에서 불러오기
data = pd.read_csv('data/online_shoppers_intention.csv')

# %% 3. 입력 변수와 정답 나누기
# 정답은 Revenue, PageValues는 제외
train_x = data.drop(columns=['Revenue', 'PageValues'])
train_y = data['Revenue'].astype(int)

# %% 4. 학습, 검증, 테스트로 나누기
# 테스트 데이터는 마지막 확인용으로 먼저 분리
# 데이터별 구매 비율을 맞추기 위해 stratify 사용
train_x, test_x, train_y, test_y = train_test_split(
    train_x,
    train_y,
    test_size=0.2,
    stratify=train_y,
    random_state=42,
)

# 남은 데이터 1/4을 검증용으로 분리해 전체를 60:20:20으로 구성
train_x, valid_x, train_y, valid_y = train_test_split(
    train_x,
    train_y,
    test_size=0.25,
    stratify=train_y,
    random_state=42,
)

# %% 5. 범주형 변수 표시
# Month, VisitorType, Weekend는 범주형 변수
categorical_feature = ['Month', 'VisitorType', 'Weekend']
for feature in categorical_feature:
    # 세 열은 문자열로 변환해 CatBoost에 전달
    train_x[feature] = train_x[feature].astype(str)
    valid_x[feature] = valid_x[feature].astype(str)
    test_x[feature] = test_x[feature].astype(str)

# %% 6. CatBoost 학습
# 우선 사용한 학습 설정
model = CatBoostClassifier(
    iterations=300,
    depth=6,
    learning_rate=0.05,
    random_seed=42,
    # 학습 로그 출력 생략
    verbose=False,
)

# train 데이터만 학습에 사용
model.fit(train_x, train_y, cat_features=categorical_feature)

# %% 7. 검증 자료 확인
# 검증 데이터 정확도 확인
validation_accuracy = model.score(valid_x, valid_y)
print('검증 정확도:', round(validation_accuracy, 4))

# %% 8. 테스트 결과와 변수 중요도
# 테스트 데이터는 마지막 평가에 사용
test_accuracy = model.score(test_x, test_y)

# 전부 미구매로 예측한 기준선과 비교
baseline_accuracy = (test_y == 0).mean()
print('테스트 정확도:', round(test_accuracy, 4))
print('미구매 기준선 정확도:', round(baseline_accuracy, 4))

# 변수 중요도 상위 5개 확인
importance = pd.Series(model.get_feature_importance(), index=train_x.columns)
importance = importance.sort_values(ascending=False)
print('중요 변수 상위 5개:')
print(importance.head(5))
