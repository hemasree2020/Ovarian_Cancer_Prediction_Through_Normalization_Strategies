import pandas as pd
import numpy as np
import joblib
import warnings

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.feature_selection import SelectFromModel

warnings.filterwarnings('ignore')

def load_and_encode_data(filepath):
    """Loads the dataset and encodes the target variable."""
    print(f"Loading data from {filepath}...")
    try:
        # Data 1 is likely the primary raw data
        df = pd.read_excel(filepath)
    except Exception as e:
        print(f"Error: {e}")
        return None, None
    
    # Paper logic: Cancer = 1, Benign = 0
    # In Supplementary Data 1: 0 = OC (Cancer), 1 = BOT (Benign)
    if 'TYPE' in df.columns:
        df['TYPE'] = df['TYPE'].map({0: 1, 1: 0})
        y = df['TYPE']
        X = df.drop(columns=['TYPE'])
    else:
        print("Target column 'TYPE' not found.")
        return None, None
        
    return X, y

def preprocess_data(X):
    """Refined preprocessing with better outlier handling and imputation."""
    print("Starting refined preprocessing...")
    
    # 1. Eliminate non-numeric
    X = X.select_dtypes(include=[np.number])
    X = X.loc[:, X.nunique() > 1]
    
    # 2. Imputation (Using Median for robust results)
    for col in X.columns:
        X[col].fillna(X[col].median(), inplace=True)
            
    # 3. Collinearity Reduction (>0.95 for more feature retention)
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]
    X = X.drop(columns=to_drop)
    
    # 4. Outlier Capping (IQR)
    Q1 = X.quantile(0.05) # Wider range for better generalization
    Q3 = X.quantile(0.95)
    IQR = Q3 - Q1
    X = X.clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR, axis=1)
    
    return X

def perform_feature_selection(X, y):
    """Improved Feature Selection using a more complex Random Forest."""
    rf = RandomForestClassifier(n_estimators=250, max_depth=10, random_state=42)
    rf.fit(X, y)
    
    # Select features based on importance threshold (mean)
    selector = SelectFromModel(rf, threshold="median", prefit=True)
    selected_features = X.columns[(selector.get_support())]
    return X[selected_features], selected_features

def main():
    filepath = 'Supplementary data 1.xlsx' 
    X_raw, y = load_and_encode_data(filepath)
    if X_raw is None: return
    
    X_processed = preprocess_data(X_raw)
    
    # Min-Max Scaling (Best as per paper)
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_processed), columns=X_processed.columns)
    
    # Feature Selection
    X_selected, selected_cols = perform_feature_selection(X_scaled, y)
    print(f"Selected {len(selected_cols)} features for model training.")
    
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42, stratify=y)
    
    # INCREASED COMPLEXITY MODELS
    # Stacking with tuned meta-learner
    stack_model = StackingClassifier(
        estimators=[
            ('knn', KNeighborsClassifier(n_neighbors=3, weights='distance')),
            ('svm', SVC(C=50, gamma='scale', probability=True)),
            ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
        ],
        final_estimator=LogisticRegression(C=1.0),
        cv=StratifiedKFold(5)
    )

    # Bagged SVM with higher estimators
    bagged_svm = BaggingClassifier(
        estimator=SVC(C=10, kernel='rbf', probability=True),
        n_estimators=25,
        random_state=42
    )

    # Training and Saving
    print("Training Enhanced Stacking Model...")
    stack_model.fit(X_train, y_train)
    print("Training Enhanced Bagged SVM...")
    bagged_svm.fit(X_train, y_train)
    
    # Check Accuracy on Split
    print(f"Stacking Train Acc: {stack_model.score(X_train, y_train):.4f}")
    print(f"Stacking Test Acc: {stack_model.score(X_test, y_test):.4f}")
    
    # Save Artifacts
    joblib.dump(stack_model, 'best_stacking_model_d1.pkl')
    joblib.dump(bagged_svm, 'best_bagged_svm_d1.pkl')
    joblib.dump(scaler, 'minmax_scaler.pkl')
    joblib.dump(selected_cols, 'selected_features_d1.pkl')
    print("\nModels and artifacts updated for higher accuracy.")

if __name__ == "__main__":
    main()