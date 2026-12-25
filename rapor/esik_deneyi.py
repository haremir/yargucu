"""Bildiri 6.1: 50 eşik sınırı kalkınca Yargucu ile scikit-learn tahminleri aynı mı?

Proje kökünden: uv run python rapor/esik_deneyi.py
"""

from yargucu.baselines.sklearn_dt import get_sklearn_model
from yargucu.data.loader import load_raw_data, load_test_data
from yargucu.data.preprocess import clean_and_encode
from yargucu.tree.decision_tree import DecisionTreeClassifier

train = clean_and_encode(load_raw_data(None), is_train=True)
test = clean_and_encode(load_test_data(None), is_train=False, train_columns=list(train.columns))
X, y = train.drop(columns="income").values, train["income"].values
X_test = test.drop(columns="income").values

reference = get_sklearn_model().fit(X, y).predict(X_test)
for label, limit in [("50 eşik sınırı", 50), ("sınırsız", 10**6)]:
    model = DecisionTreeClassifier(max_depth=5, class_weight="balanced", max_thresholds=limit)
    different = int((model.fit(X, y).predict(X_test) != reference).sum())
    print(f"{label:15s}: {len(reference):,} test örneğinin {different} tanesinde farklı tahmin")
