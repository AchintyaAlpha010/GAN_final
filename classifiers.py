import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import warnings

warnings.filterwarnings("ignore")
csv_path = r"C:\Users\achin\Documents\Project-Btech\GAN_final\mineral_color_features_imbalanced.csv"

def run_all_classifiers(csv_path):
    """Load feature CSV and evaluate classifiers"""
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

    # Define classifiers
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
        "SVM": SVC(kernel='rbf', probability=True),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    print("\n==================== CLASSIFIER PERFORMANCE ====================\n")
    print(f"Starting evaluation of {len(classifiers)} classifiers...")

    best_model = None
    best_acc = 0.0

    for name, model in classifiers.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        err = 1 - acc

        print(f"\n===== {name} =====")
        print(f"Accuracy:   {acc:.4f}")
        print(f"Precision:  {prec:.4f}")
        print(f"Recall:     {rec:.4f}")
        print(f"F1 Score:   {f1:.4f}")
        print(f"Error Rate: {err:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_model = name

    print("\n===============================================================")
    print(f"\nBest Model: {best_model} (Accuracy = {best_acc:.4f})")
    print("===============================================================\n")

if __name__ == "__main__":
    run_all_classifiers(csv_path)
