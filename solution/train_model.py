"""Model training script for Container Placement ML Strategy.
Uses the generated training_data.csv to train a RandomForestRegressor.
The model predicts exactly how many reshuffles a placement configuration will cause.
"""

import os
import csv
import pickle
import math

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error
except ImportError:
    print("scikit-learn is not installed. Please install it using: pip install scikit-learn")
    import sys
    sys.exit(1)

def train():
    data_path = os.path.join(os.path.dirname(__file__), "training_data.csv")
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")

    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found. Run generate_training_data.py first.")
        return

    X = []
    y = []

    print("Loading data...")
    with open(data_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [
                float(row["stack_height"]),
                float(row["block_util"]),
                float(row["top_time_diff"]),
                float(row["top_weight_diff"]),
                float(row["same_vessel"]),
                float(row["same_port"])
            ]
            
            # Target is the number of reshuffles
            target = float(row["reshuffles"])
            
            X.append(features)
            y.append(target)

    print(f"Loaded {len(X)} samples.")
    
    # Train test split (80/20) for local validation
    split_idx = int(len(X) * 0.8)
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]

    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    
    train_rmse = math.sqrt(mean_squared_error(y_train, train_preds))
    val_rmse = math.sqrt(mean_squared_error(y_val, val_preds))
    
    print(f"Train RMSE: {train_rmse:.4f}")
    print(f"Val RMSE:   {val_rmse:.4f}")

    print(f"Saving model to {model_path}...")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
        
    print("Done! Ready to use in my_strategy.py.")

if __name__ == "__main__":
    train()
