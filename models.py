import catboost
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import BayesianRidge, LogisticRegression
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, confusion_matrix
import warnings
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import optuna
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings('ignore')

# Load and prepare data (KEEP YOUR ORIGINAL CODE)
train_path = "D:\datasets\playground-series-s5e7/train.csv"
test_path = "D:\datasets\playground-series-s5e7/test.csv"
sub_path = "D:\datasets\playground-series-s5e7/sample_submission.csv"
path = "D:\datasets\playground-series-s5e7/archive\personality_dataset.csv"

df = pd.read_csv(path)
print(f'Additional dataset shape before dropping NaNs: {df.shape}')
df = df.dropna(axis=0)
print(f'Additional dataset shape after dropping NaNs: {df.shape}')

train = pd.read_csv(train_path).drop('id', axis=1)
print(f'Train shape before dropping NaNs: {train.shape}')
train = train.dropna(axis=0)
print(f'Train shape after dropping NaNs: {train.shape}')

# Check distributions
print("\nOriginal train Personality distribution:")
print(train['Personality'].value_counts(normalize=True))
print("\nAdditional dataset Personality distribution:")
print(df['Personality'].value_counts(normalize=True))

# Combine datasets
dff = pd.concat([df, train], axis=0).reset_index(drop=True)
print(f"\nCombined dataset shape: {dff.shape}")
print("Combined Personality distribution:")
print(dff['Personality'].value_counts(normalize=True))

test = pd.read_csv(test_path).drop('id', axis=1)
sub_df = pd.read_csv(sub_path)


# Data Preprocessing (KEEP YOUR ORIGINAL CODE)
def preprocess_data(train_df, test_df):
    """Preprocess the data for modeling"""
    # Separate features and target
    X = train_df.drop('Personality', axis=1)
    y = train_df['Personality']

    # Encode categorical variables
    categorical_cols = ['Stage_fear', 'Drained_after_socializing']
    label_encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        # Combine train and test for consistent encoding
        combined = pd.concat([X[col], test_df[col]], axis=0)
        le.fit(combined)
        label_encoders[col] = le

        X[col] = le.transform(X[col])
        test_df[col] = le.transform(test_df[col])

    # Convert target to binary (Introvert: 1, Extrovert: 0)
    y = (y == 'Introvert').astype(int)

    return X, y, test_df, label_encoders


# Feature Engineering (ENHANCED BUT SAFE)
def create_features(df):
    """Create new features from existing ones"""
    df = df.copy()

    # Social interaction ratio
    if 'Social_event_attendance' in df.columns and 'Time_spent_Alone' in df.columns:
        df['social_alone_ratio'] = df['Social_event_attendance'] / (df['Time_spent_Alone'] + 1)
        df['social_alone_diff'] = df['Social_event_attendance'] - df['Time_spent_Alone']

    # Social battery (combination of social activities and draining effect)
    if 'Social_event_attendance' in df.columns and 'Drained_after_socializing' in df.columns:
        df['social_battery'] = df['Social_event_attendance'] * df['Drained_after_socializing']

    # Friend circle impact
    if 'Friends_circle_size' in df.columns and 'Social_event_attendance' in df.columns:
        df['friend_social_interaction'] = df['Friends_circle_size'] * df['Social_event_attendance']

    # Outdoor activity score
    if 'Going_outside' in df.columns and 'Post_frequency' in df.columns:
        df['outdoor_digital_balance'] = df['Going_outside'] - df['Post_frequency']

    # Create interaction terms (SAFE - only if columns exist)
    numerical_cols = ['Time_spent_Alone', 'Social_event_attendance', 'Going_outside',
                      'Friends_circle_size', 'Post_frequency']

    for i, col1 in enumerate(numerical_cols):
        for col2 in numerical_cols[i + 1:]:
            if col1 in df.columns and col2 in df.columns:
                df[f'{col1}_{col2}_interaction'] = df[col1] * df[col2]

    return df


# Preprocess the data (KEEP YOUR ORIGINAL CODE)
print("Preprocessing data...")
X, y, test_processed, label_encoders = preprocess_data(dff, test.copy())

# Apply feature engineering
print("Creating features...")
X = create_features(X)
test_processed = create_features(test_processed)

print(f"Final feature shape - Train: {X.shape}, Test: {test_processed.shape}")

# Check for NaN values and handle them
print(f"NaN values in X: {X.isna().sum().sum()}")
print(f"NaN values in test_processed: {test_processed.isna().sum().sum()}")

# Fill any remaining NaN values with median (safe approach)
if X.isna().sum().sum() > 0:
    print("Filling NaN values in training data...")
    X = X.fillna(X.median())
if test_processed.isna().sum().sum() > 0:
    print("Filling NaN values in test data...")
    test_processed = test_processed.fillna(test_processed.median())

# Split data (KEEP YOUR ORIGINAL CODE)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training set: {X_train.shape}, Validation set: {X_val.shape}")


# Enhanced Cross-Validation Strategy
def advanced_cross_validation(X, y, n_splits=10):
    """Advanced CV with multiple models"""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    models = {
        'catboost': CatBoostClassifier(verbose=False, random_state=42),
        'lightgbm': lgb.LGBMClassifier(random_state=42),
        'random_forest': RandomForestClassifier(random_state=42)
    }

    cv_results = {}

    for name, model in models.items():
        print(f"Performing {n_splits}-fold CV for {name}...")

        # Get cross-validation scores
        cv_scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy', n_jobs=-1)

        # Get out-of-fold predictions
        oof_predictions = cross_val_predict(
            model, X, y, cv=skf, method='predict_proba', n_jobs=-1
        )[:, 1]

        oof_pred_binary = (oof_predictions > 0.5).astype(int)
        oof_accuracy = accuracy_score(y, oof_pred_binary)

        cv_results[name] = {
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'oof_accuracy': oof_accuracy,
            'oof_predictions': oof_predictions
        }

        print(f"{name} - CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"{name} - OOF Accuracy: {oof_accuracy:.4f}")

    return cv_results


# Hyperparameter Optimization with Optuna (IMPROVED)
def optimize_catboost_advanced(X_train, y_train, X_val, y_val, n_trials=50):
    """Advanced CatBoost optimization"""
    print("Optimizing CatBoost Hyperparameters...")

    def objective(trial):
        param = {
            'iterations': trial.suggest_int('iterations', 1000, 5000),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'depth': trial.suggest_int('depth', 6, 12),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
            'random_strength': trial.suggest_float('random_strength', 0.1, 10),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'leaf_estimation_iterations': trial.suggest_int('leaf_estimation_iterations', 1, 15),
            'random_state': 42,
            'verbose': False
        }

        model = CatBoostClassifier(**param)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=100,
            verbose=False
        )

        y_pred = model.predict(X_val)
        accuracy = accuracy_score(y_val, y_pred)
        return accuracy

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=n_trials)

    print(f"Best CV accuracy: {study.best_trial.value:.4f}")
    return study.best_params


# Create Simple Ensemble (SAFER APPROACH)
def create_simple_ensemble(X_train, y_train, X_val, y_val):
    """Create a simple weighted ensemble"""
    print("Creating Simple Ensemble...")

    models = {}

    # 1. CatBoost
    print("Training CatBoost...")
    cat_model = CatBoostClassifier(
        iterations=2000,
        learning_rate=0.05,
        depth=8,
        l2_leaf_reg=3,
        random_strength=1,
        verbose=False,
        random_state=42
    )
    cat_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=100, verbose=False)
    models['catboost'] = cat_model

    # 2. LightGBM
    print("Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=7,
        random_state=42,
        n_jobs=-1
    )
    lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
    models['lightgbm'] = lgb_model

    # 3. Random Forest
    print("Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    models['random_forest'] = rf_model

    return models


# Weighted Ensemble Prediction
def weighted_ensemble_predict(models, X, weights=None):
    """Weighted ensemble prediction"""
    if weights is None:
        # Default weights (can be adjusted based on CV performance)
        weights = {'catboost': 0.5, 'lightgbm': 0.3, 'random_forest': 0.2}

    ensemble_proba = np.zeros(X.shape[0])

    for name, model in models.items():
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)[:, 1]
        else:
            proba = model.predict(X).astype(float)

        ensemble_proba += weights.get(name, 0.3) * proba

    # Normalize probabilities
    total_weight = sum(weights.values())
    ensemble_proba = ensemble_proba / total_weight

    ensemble_pred = (ensemble_proba > 0.5).astype(int)

    return ensemble_pred, ensemble_proba


# Feature Importance Analysis (YOUR ORIGINAL CODE)
def analyze_feature_importance(model, feature_names, top_n=15):
    """Analyze and plot feature importance"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'get_feature_importance'):
        importances = model.get_feature_importance()
    else:
        print("Model doesn't have feature importance method")
        return

    feature_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=feature_imp.head(top_n), x='importance', y='feature')
    plt.title(f'Top {top_n} Most Important Features')
    plt.tight_layout()
    plt.show()

    return feature_imp


# Model Evaluation (YOUR ORIGINAL CODE)
def evaluate_model(model, X_val, y_val, model_name=""):
    """Comprehensive model evaluation"""
    y_pred = model.predict(X_val)
    y_pred_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else None

    accuracy = accuracy_score(y_val, y_pred)
    print(f"{model_name} Validation Accuracy: {accuracy:.4f}")

    # Classification report
    print(f"\n{classification_report(y_val, y_pred, target_names=['Extrovert', 'Introvert'])}")

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Extrovert', 'Introvert'],
                yticklabels=['Extrovert', 'Introvert'])
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    return accuracy, y_pred, y_pred_proba


# Main Training Pipeline
def main():
    print("Starting Enhanced Training Pipeline...")

    # Perform advanced cross-validation
    print("\n=== CROSS-VALIDATION RESULTS ===")
    cv_results = advanced_cross_validation(X, y, n_splits=10)

    # Train ensemble models
    print("\n=== TRAINING ENSEMBLE MODELS ===")
    ensemble_models = create_simple_ensemble(X_train, y_train, X_val, y_val)

    # Evaluate individual models
    print("\n=== INDIVIDUAL MODEL PERFORMANCE ===")
    individual_accuracies = {}
    for name, model in ensemble_models.items():
        accuracy, _, _ = evaluate_model(model, X_val, y_val, f"{name.upper()} Model")
        individual_accuracies[name] = accuracy

    # Evaluate weighted ensemble
    print("\n=== WEIGHTED ENSEMBLE PERFORMANCE ===")
    ensemble_pred, ensemble_proba = weighted_ensemble_predict(ensemble_models, X_val)
    ensemble_accuracy = accuracy_score(y_val, ensemble_pred)
    print(f"Weighted Ensemble Accuracy: {ensemble_accuracy:.4f}")

    # Feature importance from best model
    print("\n=== FEATURE IMPORTANCE ===")
    if 'catboost' in ensemble_models:
        feature_imp = analyze_feature_importance(ensemble_models['catboost'], X.columns)

    # Make final predictions on test set
    print("\n=== MAKING TEST PREDICTIONS ===")
    test_pred, test_proba = weighted_ensemble_predict(ensemble_models, test_processed)

    # Create submission file
    submission = sub_df.copy()
    submission['Personality'] = test_proba
    submission['Personality'] = submission['Personality'].apply(
        lambda x: 'Introvert' if x > 0.5 else 'Extrovert'
    )

    # Save submission
    submission.to_csv('D:/datasets/playground-series-s5e7/submission_enhanced.csv', index=False)
    print("Enhanced submission file saved as 'submission_enhanced.csv'")

    # Check submission distribution
    print("\nSubmission distribution:")
    print(submission['Personality'].value_counts(normalize=True))

    return ensemble_models, submission, ensemble_accuracy


# Run the enhanced pipeline
if __name__ == "__main__":
    best_models, submission, final_accuracy = main()

    print(f"\n{'=' * 50}")
    print(f"ENHANCED ENSEMBLE ACCURACY: {final_accuracy:.4f}")
    print(f"{'=' * 50}")
