import csv
import os
import pickle

from sklearn.tree import DecisionTreeClassifier

from src.sorting_trainer import SortingTrainer, extract_features


HISTORY_FILE = "data/learning_history_v3.csv"
MODEL_FILE = "data/alpha_model_v2.pkl"

FEATURE_COLUMNS = [
    "size",
    "ascending_ratio",
    "descending_ratio",
    "unique_ratio",
    "unique_count",
    "inversion_ratio",
    "longest_run_ratio",
    "mean_value",
    "std_value",
    "min_value",
    "max_value",
]


class PersistentTrainer:

    def __init__(self):
        self.model = None

    def load_history(self):
        features = []
        labels = []

        if not os.path.exists(HISTORY_FILE):
            return features, labels

        with open(
            HISTORY_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            required_columns = FEATURE_COLUMNS + ["actual_best"]

            if not reader.fieldnames:
                return features, labels

            if not all(
                column in reader.fieldnames
                for column in required_columns
            ):
                print("History file has an incompatible format.")
                return features, labels

            for row in reader:
                try:
                    sample = [
                        float(row[column])
                        for column in FEATURE_COLUMNS
                    ]

                    label = row["actual_best"].strip()

                    if len(sample) == 11 and label:
                        features.append(sample)
                        labels.append(label)

                except (ValueError, TypeError, KeyError):
                    continue

        return features, labels

    def train(self):
        print("\nPROJECT ALPHA - PERSISTENT TRAINING")
        print("=" * 55)

        # Generate a fresh base dataset.
        base_trainer = SortingTrainer()
        base_trainer.train(samples_per_type=8)

        features = list(base_trainer.X_train)
        labels = list(base_trainer.y_train)

        # Add compatible historical records.
        history_X, history_y = self.load_history()

        features.extend(history_X)
        labels.extend(history_y)

        self.model = DecisionTreeClassifier(
            max_depth=6,
            random_state=42
        )

        self.model.fit(features, labels)

        print("\nTraining completed.")
        print(f"Fresh training samples: {len(base_trainer.X_train)}")
        print(f"Historical samples: {len(history_X)}")
        print(f"Total training samples: {len(features)}")
        print(f"Features per sample: {len(features[0])}")

    def save_model(self):
        if self.model is None:
            raise RuntimeError("Train the model before saving.")

        os.makedirs("data", exist_ok=True)

        saved_data = {
            "version": 2,
            "feature_count": 11,
            "model": self.model,
        }

        with open(MODEL_FILE, "wb") as file:
            pickle.dump(saved_data, file)

        print(f"Model saved: {MODEL_FILE}")

    def load_model(self):
        if not os.path.exists(MODEL_FILE):
            return False

        try:
            with open(MODEL_FILE, "rb") as file:
                saved_data = pickle.load(file)

            if not isinstance(saved_data, dict):
                return False

            if saved_data.get("version") != 2:
                return False

            if saved_data.get("feature_count") != 11:
                return False

            model = saved_data.get("model")

            if getattr(model, "n_features_in_", None) != 11:
                return False

            self.model = model
            return True

        except (OSError, EOFError, pickle.UnpicklingError,
                AttributeError, ValueError, TypeError):
            return False

    def predict(self, data):
        if self.model is None:
            raise RuntimeError(
                "No trained model loaded. Train or load the model first."
            )

        features = extract_features(data)

        return self.model.predict([features])[0]


if __name__ == "__main__":
    trainer = PersistentTrainer()

    trainer.train()
    trainer.save_model()

    print("\nPROJECT ALPHA MODEL READY")