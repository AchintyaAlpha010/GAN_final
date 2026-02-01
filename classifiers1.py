import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint, uniform
import warnings

warnings.filterwarnings("ignore")
csv_path = r"C:\Users\achin\Documents\Project-Btech\GAN_final\mineral_color_features_balanced.csv"

def run_all_classifiers(csv_path):
    """Load feature CSV and evaluate classifiers with aggressive tuning"""
    print(f"Loading CSV from: {csv_path}")

    # Load dataset
    df = pd.read_csv(csv_path)
    print(f"Loaded DataFrame with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    if 'label' not in df.columns:
        print("Warning: 'label' column not found. Checking for 'class' column...")
        if 'class' in df.columns:
            print("Found 'class' column, renaming to 'label'")
            df.rename(columns={'class': 'label'}, inplace=True)
        else:
            raise ValueError("The CSV must contain a 'label' or 'class' column as the target variable.")

    # Split features and labels
    X = df.drop(columns=['label'])
    y = df['label']
    print(f"Features shape: {X.shape}, Labels shape: {y.shape}")
    print(f"Unique labels: {y.unique()}")

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Standardization
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Aggressive hyperparameter search - focused on high accuracy
    classifiers = {
        "Logistic Regression": {
            "model": LogisticRegression(max_iter=1000, n_jobs=-1),
            "params": {
                'C': [0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'saga', 'newton-cg'],
                'class_weight': [None, 'balanced']
            },
            "search_type": "grid"
        },
        "SVM": {
            "model": SVC(kernel='rbf', probability=True),
            "params": {
                'C': [0.1, 0.5, 1, 5, 10, 50, 100, 200],
                'gamma': ['scale', 'auto', 0.001, 0.005, 0.01, 0.05, 0.1],
                'kernel': ['rbf', 'poly', 'sigmoid'],
                'class_weight': [None, 'balanced']
            },
            "search_type": "random",
            "n_iter": 50
        },
        "Random Forest": {
            "model": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "params": {
                'n_estimators': [150, 200, 250, 300, 400, 500, 600],
                'max_depth': [25, 30, 40, 50, None],
                'min_samples_split': [2, 3, 4, 5],
                'min_samples_leaf': [1, 2, 3],
                'max_features': ['sqrt', 'log2', None],
                'bootstrap': [True],
                'criterion': ['gini', 'entropy'],
                'class_weight': [None, 'balanced', 'balanced_subsample']
            },
            "search_type": "random",
            "n_iter": 150
        },
        "Extra Trees": {
            "model": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            "params": {
                'n_estimators': [150, 200, 300, 400, 500],
                'max_depth': [25, 30, 40, 50, None],
                'min_samples_split': [2, 3, 4, 5],
                'min_samples_leaf': [1, 2, 3],
                'max_features': ['sqrt', 'log2', None],
                'bootstrap': [True, False],
                'criterion': ['gini', 'entropy'],
                'class_weight': [None, 'balanced', 'balanced_subsample']
            },
            "search_type": "random",
            "n_iter": 150
        },
        "Gradient Boosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                'n_estimators': [100, 150, 200, 250, 300],
                'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                'max_depth': [3, 4, 5, 6, 7, 8],
                'min_samples_split': [2, 3, 4, 5],
                'min_samples_leaf': [1, 2, 3],
                'subsample': [0.7, 0.8, 0.9, 1.0],
                'max_features': ['sqrt', 'log2', None]
            },
            "search_type": "random",
            "n_iter": 100
        },
        "KNN": {
            "model": KNeighborsClassifier(n_neighbors=5),
            "params": {
                'n_neighbors': [3, 5, 7, 9, 11, 13, 15, 17],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan', 'minkowski', 'chebyshev'],
                'p': [1, 2, 3],
                'algorithm': ['auto', 'ball_tree', 'kd_tree']
            },
            "search_type": "random",
            "n_iter": 60
        },
        "Decision Tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "params": {
                'max_depth': [10, 15, 20, 25, 30, 40, 50, None],
                'min_samples_split': [2, 3, 4, 5, 8, 10],
                'min_samples_leaf': [1, 2, 3, 4, 5],
                'criterion': ['gini', 'entropy'],
                'splitter': ['best', 'random'],
                'max_features': ['sqrt', 'log2', None],
                'class_weight': [None, 'balanced']
            },
            "search_type": "random",
            "n_iter": 80
        }
    }

    print("\n==================== CLASSIFIER PERFORMANCE ====================\n")
    print(f"Starting evaluation of {len(classifiers)} classifiers...")

    best_model = None
    best_acc = 0.0
    best_params = None

    for name, config in classifiers.items():
        print(f"\n{'='*70}")
        print(f"Training {name}...")
        print(f"{'='*70}")
        
        model = config["model"]
        param_grid = config["params"]
        
        # Train baseline model first
        print(f"\n[BASELINE] Training with default parameters...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        err = 1 - acc

        print(f"\n===== {name} (BASELINE) =====")
        print(f"Accuracy:   {acc:.4f}")
        print(f"Precision:  {prec:.4f}")
        print(f"Recall:     {rec:.4f}")
        print(f"F1 Score:   {f1:.4f}")
        print(f"Error Rate: {err:.4f}")
        
        baseline_acc = acc
        baseline_f1 = f1
        
        # Hyperparameter tuning
        search_type = config["search_type"]
        
        if search_type == "random":
            n_iter = config["n_iter"]
            print(f"\n[TUNING] Performing RandomizedSearchCV with {n_iter} iterations...")
            
            search = RandomizedSearchCV(
                estimator=config["model"],
                param_distributions=param_grid,
                n_iter=n_iter,
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                verbose=0,
                random_state=42
            )
        else:  # grid search
            print(f"\n[TUNING] Performing GridSearchCV...")
            from sklearn.model_selection import GridSearchCV
            search = GridSearchCV(
                estimator=config["model"],
                param_grid=param_grid,
                cv=5,
                scoring='accuracy',
                n_jobs=-1,
                verbose=0
            )
        
        search.fit(X_train, y_train)
        best_estimator = search.best_estimator_
        y_pred_tuned = best_estimator.predict(X_test)
        
        acc_tuned = accuracy_score(y_test, y_pred_tuned)
        prec_tuned = precision_score(y_test, y_pred_tuned, average='weighted', zero_division=0)
        rec_tuned = recall_score(y_test, y_pred_tuned, average='weighted', zero_division=0)
        f1_tuned = f1_score(y_test, y_pred_tuned, average='weighted', zero_division=0)
        err_tuned = 1 - acc_tuned
        
        print(f"\n===== {name} (TUNED) =====")
        print(f"Accuracy:   {acc_tuned:.4f}")
        print(f"Precision:  {prec_tuned:.4f}")
        print(f"Recall:     {rec_tuned:.4f}")
        print(f"F1 Score:   {f1_tuned:.4f}")
        print(f"Error Rate: {err_tuned:.4f}")
        
        print(f"\n--- Best Hyperparameters ---")
        for param, value in search.best_params_.items():
            print(f"  {param}: {value}")
        
        # Calculate improvements
        acc_improvement = acc_tuned - baseline_acc
        f1_improvement = f1_tuned - baseline_f1
        acc_improvement_pct = (acc_improvement / baseline_acc) * 100 if baseline_acc > 0 else 0
        f1_improvement_pct = (f1_improvement / baseline_f1) * 100 if baseline_f1 > 0 else 0
        
        print(f"\n--- Improvement Summary ---")
        if acc_improvement > 0:
            print(f"✓ Accuracy Improvement:   {acc_improvement:+.4f} ({acc_improvement_pct:+.2f}%) ✓")
        else:
            print(f"✗ Accuracy Improvement:   {acc_improvement:+.4f} ({acc_improvement_pct:+.2f}%) ✗")
        
        if f1_improvement > 0:
            print(f"✓ F1 Score Improvement:   {f1_improvement:+.4f} ({f1_improvement_pct:+.2f}%) ✓")
        else:
            print(f"✗ F1 Score Improvement:   {f1_improvement:+.4f} ({f1_improvement_pct:+.2f}%) ✗")

        # Track best overall
        if acc_tuned > best_acc:
            best_acc = acc_tuned
            best_model = name
            best_params = search.best_params_

    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    print(f"\nBest Model: {best_model}")
    print(f"Best Accuracy: {best_acc:.4f}")
    print(f"\nOptimal Hyperparameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print("="*70 + "\n")

if __name__ == "__main__":
    run_all_classifiers(csv_path)