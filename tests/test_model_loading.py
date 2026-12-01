import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def test_models_can_be_loaded():
    rf_path = os.path.join('models', 'random_forest_model.pkl')
    gb_path = os.path.join('models', 'gradient_boost_model.pkl')

    assert os.path.exists(rf_path), 'Random forest model is missing'
    assert os.path.exists(gb_path), 'Gradient boosting model is missing'

    rf_model = joblib.load(rf_path)
    gb_model = joblib.load(gb_path)

    assert isinstance(rf_model, RandomForestClassifier)
    assert isinstance(gb_model, GradientBoostingClassifier)

    df = pd.read_csv('Crop_recommendation.csv')
    X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    sample = X.iloc[[0]].to_numpy()

    assert rf_model.predict(sample).shape[0] == 1
    assert gb_model.predict(sample).shape[0] == 1
