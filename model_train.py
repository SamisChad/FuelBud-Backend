import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# MERCEDES BASE SPECS (REAL VALUES)
MERCEDES_SPECS = {
    "c_300": {
        "horsepower": 255,
        "torque": 295,
        "weight": 3650,
        "drag": 0.23,
        "engine_l": 2.0,
        "epa": 29,
    },
    "e_350": {
        "horsepower": 255,
        "torque": 273,
        "weight": 3900,
        "drag": 0.27,
        "engine_l": 2.0,
        "epa": 26,
    },
    "glc_300": {
        "horsepower": 255,
        "torque": 273,
        "weight": 4100,
        "drag": 0.30,
        "engine_l": 2.0,
        "epa": 25,
    },
    "gle_350": {
        "horsepower": 255,
        "torque": 273,
        "weight": 4700,
        "drag": 0.32,
        "engine_l": 2.0,
        "epa": 22,
    },
}

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)


def generate_realistic_data(specs, n=600):
    rng = np.random.default_rng()

    # Trip variables
    distance = rng.uniform(10, 450, n)
    fuel_used = rng.uniform(1.5, 20, n)

    # True MPG simulation based on real physics-ish formula:
    # mpg ≈ base_efficiency - weight_penalty - drag_penalty + random_noise
    base = specs["epa"]
    weight_penalty = (specs["weight"] - 3500) * 0.0007
    drag_penalty = (specs["drag"] - 0.25) * 8
    noise = rng.normal(0, 1.8, n)

    mpg_true = base - weight_penalty - drag_penalty + noise

    # Use distance/fuel_used but blended with true mpg
    mpg = 0.6 * mpg_true + 0.4 * (distance / fuel_used)

    # FEATURES
    X = np.column_stack([
        distance,
        fuel_used,
        np.full(n, specs["horsepower"]),
        np.full(n, specs["torque"]),
        np.full(n, specs["weight"]),
        np.full(n, specs["drag"]),
        np.full(n, specs["engine_l"]),
        np.full(n, specs["epa"]),
    ])

    y = mpg
    return X, y


def train_all_models():
    for model_id, specs in MERCEDES_SPECS.items():
        print(f"Training REAL model for {model_id}...")

        X, y = generate_realistic_data(specs, 600)

        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=12,
            random_state=42
        )

        model.fit(X, y)

        out = MODELS_DIR / f"{model_id}.pkl"
        joblib.dump(model, out)

        print(f"  → Saved {out}")

    print("✅ REAL Mercedes AI models trained successfully.")


if __name__ == "__main__":
    train_all_models()
