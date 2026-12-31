
import joblib
import pandas as pd
import numbers
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Model path
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"

# Load trained pipeline
model = joblib.load(MODEL_PATH)


def predict_final_marks(student_data):

    expected_features = model.feature_names_in_.tolist()

    # 1. Check input format
    if not isinstance(student_data, dict):
        raise TypeError(
            "Student details must be provided as a dictionary."
        )

    # 2. Check missing features
    missing_features = [
        feature for feature in expected_features
        if feature not in student_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # 3. Check unexpected features
    extra_features = [
        feature for feature in student_data
        if feature not in expected_features
    ]

    if extra_features:
        raise ValueError(
            f"Unexpected features provided: {extra_features}"
        )

    # 4. Create DataFrame
    input_data = pd.DataFrame(
        [student_data],
        columns=expected_features
    )

    # 5. Validate numerical features
    numerical_features = [
        "age",
        "attendance",
        "previous_marks",
        "assignment_score",
        "study_hours",
        "internal_test",
        "academic_average"
    ]

    for feature in numerical_features:

        value = input_data.loc[0, feature]

        if pd.isna(value):
            continue

        if not isinstance(value, numbers.Real):
            raise TypeError(
                f"{feature} must be a numerical value."
            )

        if feature == "age" and value <= 0:
            raise ValueError(
                "Age must be greater than zero."
            )

        if feature == "study_hours" and value < 0:
            raise ValueError(
                "Study hours cannot be negative."
            )

        if feature in [
            "attendance",
            "previous_marks",
            "assignment_score",
            "internal_test",
            "academic_average"
        ] and not 0 <= value <= 100:

            raise ValueError(
                f"{feature} must be between 0 and 100."
            )

    # 6. Validate participation
    valid_participation = ["Low", "Medium", "High"]

    participation = input_data.loc[0, "participation"]

    if pd.notna(participation):
        if participation not in valid_participation:
            raise ValueError(
                "Participation must be Low, Medium or High."
            )

    # 7. Generate prediction
    prediction = model.predict(input_data)

    return float(prediction[0])
