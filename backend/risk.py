from dataclasses import dataclass
import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class StudentSignals:
    attendance_rate: float        # 0.0 to 1.0
    quiz_avg: float               # 0.0 to 100.0
    assignment_completion: float  # 0.0 to 1.0
    missed_sessions: int          # >= 0


class RiskForecaster:
    def __init__(self) -> None:
        X_train = np.array([
            [0.95, 90.0, 0.96, 0],
            [0.88, 82.0, 0.90, 1],
            [0.82, 76.0, 0.85, 1],
            [0.75, 68.0, 0.72, 2],
            [0.65, 58.0, 0.60, 4],
            [0.52, 48.0, 0.45, 6],
            [0.40, 35.0, 0.30, 8],
            [0.92, 85.0, 0.88, 0],
        ], dtype=float)
        y_train = np.array([0, 0, 0, 1, 1, 1, 1, 0], dtype=int)

        self.model = LogisticRegression()
        self.model.fit(X_train, y_train)

    def predict(self, signals: StudentSignals) -> dict:
        features = np.array([[
            np.clip(signals.attendance_rate, 0.0, 1.0),
            np.clip(signals.quiz_avg, 0.0, 100.0),
            np.clip(signals.assignment_completion, 0.0, 1.0),
            max(0, signals.missed_sessions),
        ]], dtype=float)

        prob = float(self.model.predict_proba(features)[0][1])
        if prob >= 0.7:
            tier = "high"
            recommended_bloom = "remember"
        elif prob >= 0.4:
            tier = "medium"
            recommended_bloom = "understand"
        else:
            tier = "low"
            recommended_bloom = "apply"

        return {
            "risk_probability": round(prob, 4),
            "risk_tier": tier,
            "recommended_bloom": recommended_bloom,
        }
