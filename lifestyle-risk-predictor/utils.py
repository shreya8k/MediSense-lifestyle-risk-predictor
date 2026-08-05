import numpy as np
import joblib
import tensorflow as tf

# -------------------------
# BMI CALCULATION
# -------------------------

def compute_bmi(weight_kg, height_cm):
    try:
        h_m = float(height_cm) / 100.0
        if h_m <= 0:
            return 0.0
        return float(weight_kg) / (h_m * h_m)
    except:
        return 0.0


# -------------------------
# CATEGORY ENCODINGS
# -------------------------

GENDER_MAP = {"Male": 0, "Female": 1, "Other": 2}
ACTIVITY_MAP = {"Low": 0, "Moderate": 1, "High": 2}
SCREEN_MAP   = {"Low": 0, "Moderate": 1, "High": 2}
DIET_MAP     = {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}
WATER_MAP    = {"Low": 0, "Moderate": 1, "High": 2}
SMOKING_MAP  = {"Never": 0, "Occasionally": 1, "Regularly": 2}
ALCOHOL_MAP  = {"None": 0, "Occasionally": 1, "Frequently": 2}
FAMILY_MAP   = {"No": 0, "Maybe": 1, "Yes": 2}


# -------------------------
# SAFE FLOAT
# -------------------------

def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default


# -------------------------
# ENCODE INPUT ROW
# -------------------------

def encode_row(row):
    age = safe_float(row.get("age", 25))
    gender = GENDER_MAP.get(row.get("gender", "Other"), 2)
    height_cm = safe_float(row.get("height_cm", 160))
    weight_kg = safe_float(row.get("weight_kg", 60))

    sleep = safe_float(row.get("sleep", 7))
    activity = ACTIVITY_MAP.get(row.get("activity", "Moderate"), 1)
    screen = SCREEN_MAP.get(row.get("screen", "Moderate"), 1)
    diet = DIET_MAP.get(row.get("diet", "Average"), 1)
    water = WATER_MAP.get(row.get("water", "Moderate"), 1)
    stress = safe_float(row.get("stress", 5))
    smoking = SMOKING_MAP.get(row.get("smoking", "Never"), 0)
    alcohol = ALCOHOL_MAP.get(row.get("alcohol", "None"), 0)
    family = FAMILY_MAP.get(row.get("family", "No"), 0)

    bmi = compute_bmi(weight_kg, height_cm)

    return {
        "age": age,
        "gender": gender,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "sleep": sleep,
        "activity": activity,
        "screen": screen,
        "diet": diet,
        "water": water,
        "stress": stress,
        "smoking": smoking,
        "alcohol": alcohol,
        "family": family,
        "bmi": bmi
    }


# -------------------------
# SYNTHETIC SEQUENCE GENERATION
# -------------------------

def synthesize_sequence(encoded, days=30, seed=None):

    if seed is not None:
        np.random.seed(seed)

    seq = []

    for _ in range(days):

        sleep = np.clip(np.random.normal(encoded["sleep"], 0.6), 0, 24)
        activity = np.clip(np.random.normal(encoded["activity"], 0.3), 0, 2)
        screen = np.clip(np.random.normal(encoded["screen"], 0.5), 0, 3)
        diet = np.clip(np.random.normal(encoded["diet"], 0.4), 0, 3)
        water = np.clip(np.random.normal(encoded["water"], 0.4), 0, 3)
        stress = np.clip(np.random.normal(encoded["stress"], 1.0), 0, 10)

        smoking = 0
        if encoded["smoking"] > 0:
            smoking = int(np.random.binomial(1, 0.05) * encoded["smoking"])

        alcohol = 0
        if encoded["alcohol"] > 0:
            alcohol = int(np.random.binomial(1, 0.04) * encoded["alcohol"])

        bmi = np.clip(np.random.normal(encoded["bmi"], 0.2), 10, 45)

        seq.append([
            encoded["age"],
            encoded["gender"],
            sleep,
            activity,
            screen,
            diet,
            water,
            stress,
            smoking,
            alcohol,
            encoded["family"],
            bmi
        ])

    return np.array(seq, dtype=float)


def feature_names():
    return ["age","gender","sleep","activity","screen","diet",
            "water","stress","smoking","alcohol","family","bmi"]



# -------------------------
# FINAL MEDICAL RISK SCORE
# -------------------------
def generate_risk_score(encoded):
    """
    Improved medically-aligned lifestyle risk score (0–100)
    """

    bmi = encoded["bmi"]
    stress = float(encoded["stress"])
    sleep = float(encoded["sleep"])
    screen = encoded["screen"]
    water = encoded["water"]
    smoking = encoded["smoking"]
    alcohol = encoded["alcohol"]
    age = float(encoded["age"])

    # ---- BMI (0–20 points) ----
    if bmi < 18.5:
        bmi_risk = 6
    elif bmi <= 24.9:
        bmi_risk = 2
    elif bmi <= 29.9:
        bmi_risk = 10
    elif bmi <= 34.9:
        bmi_risk = 15
    else:
        bmi_risk = 20

    # ---- Sleep (0–15 points) ----
    if sleep < 5:
        sleep_risk = 15
    elif sleep < 6:
        sleep_risk = 10
    elif sleep < 7:
        sleep_risk = 5
    elif 7 <= sleep <= 9:
        sleep_risk = 1
    else:
        sleep_risk = 4

    # ---- Stress (0–20 points) ----
    stress_risk = (stress / 10) * 20

    # ---- Smoking (0–25 points) ----
    smoke_risk = [0, 12, 25][smoking]

    # ---- Alcohol (0–15 points) ----
    alcohol_risk = [0, 7, 15][alcohol]

    # ---- Screen Time (0–10 points) ----
    screen_risk = [2, 5, 10][screen]

    # ---- Water Intake (0–5 points) ----
    water_risk = [5, 2, 0][water]   # low → risk 5

    # ---- Age (0–10 points) ----
    if age < 30:
        age_risk = 1
    elif age < 40:
        age_risk = 3
    elif age < 50:
        age_risk = 6
    else:
        age_risk = 10

    total = (
        bmi_risk + sleep_risk + stress_risk + smoke_risk +
        alcohol_risk + screen_risk + water_risk + age_risk
    )

    return max(0, min(float(total), 100))



# -------------------------
# RULE-BASED RECOMMENDATION ENGINE
# -------------------------

def generate_recommendation(encoded_row, risk_score):

    tips = []
    bmi = encoded_row["bmi"]

    # BMI
    if bmi > 25:
        reduce_amount = bmi - 23
        tips.append(f"Reduce your BMI by ~{reduce_amount:.1f} points for better health.")
    elif bmi < 18.5:
        tips.append("Your BMI is low. Increase calorie intake with nutritious foods.")
    else:
        tips.append("Your BMI is in a healthy range.")

    # Sleep
    if encoded_row["sleep"] < 6:
        tips.append("Try improving your sleep to at least 7 hours daily.")
    elif encoded_row["sleep"] > 9:
        tips.append("Reduce oversleeping to 7–8 hours.")

    # Stress
    if encoded_row["stress"] >= 7:
        tips.append("Your stress is high — try 10 minutes of meditation daily.")

    return tips



# -------------------------
# INTEGRATED GRADIENTS (Explainability)
# -------------------------

def integrated_gradients(model, input_seq, baseline=None, steps=50):

    input_seq = np.array(input_seq, dtype=np.float32)
    if baseline is None:
        baseline = np.zeros_like(input_seq)

    scaled_inputs = np.array([
        baseline + (float(i)/steps) * (input_seq - baseline)
        for i in range(steps + 1)
    ], dtype=np.float32)

    grads = []
    for s in scaled_inputs:
        with tf.GradientTape() as tape:
            inp = tf.convert_to_tensor(s.reshape(1, 30, 12))
            tape.watch(inp)
            pred = model(inp)
        grad = tape.gradient(pred, inp).numpy()
        grads.append(grad)

    avg_grads = np.mean(np.array(grads), axis=0)
    return (input_seq - baseline) * avg_grads


def compute_ig_importance(model, seq_scaled):
    ig = integrated_gradients(model, seq_scaled[0])
    importance = np.mean(np.abs(ig), axis=0)
    return importance.tolist()



# -------------------------
# SCALER SAVE / LOAD
# -------------------------

SCALER_PATH = "scaler.save"

def save_scaler(scaler):
    joblib.dump(scaler, SCALER_PATH)

def load_scaler():
    return joblib.load(SCALER_PATH)
