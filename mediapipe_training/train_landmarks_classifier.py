# mediapipe_training/train_landmarks_classifier.py

"""
Train a lightweight classifier on MediaPipe hand landmarks.

This script trains either a Random Forest or MLP classifier on the extracted landmarks.
Training is very fast (minutes) compared to CNN training (hours).

Usage:
    # Train with Random Forest (recommended - fastest, no GPU needed)
    python mediapipe_training/train_landmarks_classifier.py --model rf
    
    # Train with MLP (neural network - slightly better accuracy)
    python mediapipe_training/train_landmarks_classifier.py --model mlp

Output:
    - mediapipe_training/models/landmarks_classifier.pkl (Random Forest)
    - mediapipe_training/models/landmarks_mlp.pkl (MLP)
"""

import os
import sys
import json
import argparse
import time
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = "mediapipe_training/data"
MODEL_DIR = "mediapipe_training/models"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    """Load landmarks and labels from disk"""
    print("📂 Loading landmarks data...")
    
    train_data = np.load(os.path.join(DATA_DIR, "landmarks_train.npz"))
    val_data = np.load(os.path.join(DATA_DIR, "landmarks_val.npz"))
    test_data = np.load(os.path.join(DATA_DIR, "landmarks_test.npz"))
    
    X_train = train_data["landmarks"]
    y_train = train_data["labels"]
    
    X_val = val_data["landmarks"]
    y_val = val_data["labels"]
    
    X_test = test_data["landmarks"]
    y_test = test_data["labels"]
    
    print(f"✅ Train: {X_train.shape[0]} samples")
    print(f"✅ Val:   {X_val.shape[0]} samples")
    print(f"✅ Test:  {X_test.shape[0]} samples\n")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_class_names():
    """Load class names mapping"""
    mapping_path = os.path.join(DATA_DIR, "class_mapping.json")
    with open(mapping_path, "r") as f:
        mapping = json.load(f)
    return mapping["class_names"]


def train_random_forest(X_train, y_train, X_val, y_val):
    """Train Random Forest classifier"""
    print("🌲 Training Random Forest...")
    print("   n_estimators=200, max_depth=20")
    print("   criterion=gini (optimized for weighted F1)")
    
    start_time = time.time()
    
    # clf = RandomForestClassifier(
    #     n_estimators=400,
    #     max_depth=30,
    #     min_samples_split=5,
    #     min_samples_leaf=2,
    #     max_features='sqrt',
    #     criterion='gini',  # Uses Gini impurity (correlates well with F1)
    #     class_weight='balanced',  # Weight classes to handle imbalance
    #     random_state=42,
    #     n_jobs=-1,
    #     verbose=1
    # )

    clf = RandomForestClassifier(
        n_estimators=400,              # Reduced from 500 to save RAM
        max_depth=30,                  # Reduced from 40 to save RAM
        min_samples_split=4,           # Increased to reduce tree complexity
        min_samples_leaf=2,            # Prevents overly deep trees
        max_features='sqrt',           # KEY: reduces memory & overfitting
        # max_leaf_nodes=1000,           # LIMIT tree size (saves RAM!)
        criterion='gini',
        class_weight='balanced',
        bootstrap=True,
        oob_score=False,               # Disable to save memory
        random_state=42,
        n_jobs=-1,                      # Reduce from -1 to limit parallel overhead
        verbose=1
    )
    
    clf.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    # Validation metrics
    y_val_pred = clf.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    val_f1_weighted = f1_score(y_val, y_val_pred, average='weighted')
    val_f1_macro = f1_score(y_val, y_val_pred, average='macro')
    
    print(f"\n✅ Training complete!")
    print(f"   Time: {train_time:.2f} seconds")
    print(f"   Val Accuracy: {val_acc:.4f}")
    print(f"   Val F1 (weighted): {val_f1_weighted:.4f}")
    print(f"   Val F1 (macro): {val_f1_macro:.4f}")
    
    return clf


def train_mlp(X_train, y_train, X_val, y_val):
    """Train MLP classifier"""
    print("🧠 Training MLP (Neural Network)...")
    print("   Architecture: 63 → 128 → 64 → classes")
    print("   Optimizer: Adam")
    
    # Normalize features (important for MLP)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    start_time = time.time()
    
    # clf = MLPClassifier(
    #     hidden_layer_sizes=(128, 64),
    #     activation='relu',
    #     solver='adam',
    #     learning_rate='adaptive',
    #     learning_rate_init=0.001,
    #     max_iter=500,
    #     early_stopping=True,
    #     validation_fraction=0.15,
    #     random_state=42,
    #     verbose=True
    # )

    clf = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128, 64),  # ← Muito profunda
    alpha=0.0005,                            # ← Menos regularização
    learning_rate_init=0.003,                # ← LR moderado
    max_iter=1000,                           # ← Muitas iterações
    batch_size=64,                           # ← Batch menor (mais atualizações)
    validation_fraction=0.2,                 # ← Validação forte
    n_iter_no_change=30,                     # ← Muita paciência
    activation='relu',
    solver='adam',
    learning_rate='adaptive',
    early_stopping=True,
    random_state=42,
    verbose=True
)
    
    clf.fit(X_train_scaled, y_train)
    
    train_time = time.time() - start_time
    
    # Validation accuracy
    val_acc = clf.score(X_val_scaled, y_val)
    
    print(f"\n✅ Training complete!")
    print(f"   Time: {train_time:.2f} seconds")
    print(f"   Val Accuracy: {val_acc:.4f}")
    
    return clf, scaler


def evaluate_model(model, X_test, y_test, class_names, scaler=None):
    """Evaluate model on test set"""
    print("\n🧪 Evaluating on test set...")
    
    if scaler is not None:
        X_test = scaler.transform(X_test)
    
    # Predictions
    y_pred = model.predict(X_test)
    
    # Metrics
    test_acc = accuracy_score(y_test, y_pred)
    test_f1_weighted = f1_score(y_test, y_pred, average='weighted')
    test_f1_macro = f1_score(y_test, y_pred, average='macro')
    
    print(f"\n📊 Test Metrics:")
    print(f"   Accuracy:        {test_acc:.4f}")
    print(f"   F1 (weighted):   {test_f1_weighted:.4f}  ← Accounts for class imbalance")
    print(f"   F1 (macro):      {test_f1_macro:.4f}  ← All classes treated equally")
    
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("\n🔢 Confusion Matrix:")
    print(cm)
    
    return test_acc, test_f1_weighted, test_f1_macro


def save_model(model, model_type, scaler=None):
    """Save trained model to disk"""
    if model_type == "rf":
        model_path = os.path.join(MODEL_DIR, "landmarks_rf.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
    else:  # mlp
        model_path = os.path.join(MODEL_DIR, "landmarks_mlp.pkl")
        scaler_path = os.path.join(MODEL_DIR, "landmarks_scaler.pkl")
        
        with open(model_path, "wb") as f:
            pickle.dump(model, f)
        
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
    
    print(f"\n💾 Model saved to: {model_path}")
    
    # Save model info
    info_path = os.path.join(MODEL_DIR, "model_info.json")
    with open(info_path, "w") as f:
        json.dump({
            "model_type": model_type,
            "input_features": 63,
            "output_classes": len(load_class_names())
        }, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train landmarks classifier")
    parser.add_argument(
        "--model",
        type=str,
        default="rf",
        choices=["rf", "mlp"],
        help="Model type: rf (Random Forest) or mlp (Neural Network)"
    )
    args = parser.parse_args()
    
    print("🚀 Training Landmarks Classifier")   
    print("=" * 60)
    print(f"Model: {args.model.upper()}\n")
    
    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    class_names = load_class_names()
    
    print(f"📚 Classes: {len(class_names)}")
    print(f"   {', '.join(class_names)}\n")
    
    # Train model
    scaler = None
    if args.model == "rf":
        model = train_random_forest(X_train, y_train, X_val, y_val)
    else:
        model, scaler = train_mlp(X_train, y_train, X_val, y_val)
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, class_names, scaler)
    test_acc, test_f1_weighted, test_f1_macro = results
    
    # Save
    save_model(model, args.model, scaler)
    
    print("\n🎉 Training complete!")
    print(f"🎯 Final Test Metrics:")
    print(f"   Accuracy:      {test_acc:.4f}")
    print(f"   F1 (weighted): {test_f1_weighted:.4f}")
    print(f"   F1 (macro):    {test_f1_macro:.4f}")
    print("\n🚀 Next step: python mediapipe_training/realtime_landmarks.py")


if __name__ == "__main__":
    main()