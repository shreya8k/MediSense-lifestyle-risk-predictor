from flask import Flask, render_template, request
import numpy as np
import utils
from tensorflow.keras.models import load_model
from groq import Groq

app = Flask(__name__)

# ---------------------------
# Groq Client
# ---------------------------
groq_client = Groq(api_key=API_KEY)   # Replace with your key

# ---------------------------
# Load BiLSTM Model + Scaler
# ---------------------------
model = load_model("bilstm_model.h5", compile=False)
scaler = utils.load_scaler()

# ================================================================
#  AI RECOMMENDATION GENERATOR (HTML BULLET FORMAT)
# ================================================================
def generate_ai_recommendation(risk, encoded_row):
    prompt = f"""
You are a medical lifestyle coach.

Generate a clean recommendation summary in **HTML bullet points**.

### Output Rules
- Output MUST be only this format:
  <ul>
    <li>point</li>
    <li>point</li>
  </ul>
- No paragraphs.
- 5–7 short, actionable tips.
- No repeated ideas.

### User Info
Risk Score: {risk:.2f}%
Age: {encoded_row["age"]}
Gender: {encoded_row["gender"]}
BMI: {encoded_row["bmi"]:.1f}
Sleep: {encoded_row["sleep"]} hrs
Stress: {encoded_row["stress"]}
Screen Time: {encoded_row["screen"]}
Water Intake: {encoded_row["water"]}
Smoking Level: {encoded_row["smoking"]}
Alcohol Intake: {encoded_row["alcohol"]}

Now generate the HTML list:
"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip()


# ================================================================
#  AI RISK EXPLANATION (HTML BULLET FORMAT)
# ================================================================
def generate_risk_explanation(risk, encoded_row):
    prompt = f"""
You are a clinical lifestyle analyst.

Explain WHY the user's lifestyle risk score is **{risk:.2f}%**, 
based only on lifestyle factors.

### HARD RULES:
- Do NOT mention age anywhere.
- Follow the stress scale correctly:
  * 0–3 = LOW stress (reduces risk)
  * 4–6 = MODERATE stress (neutral to mild risk)
  * 7–10 = HIGH stress (increases risk)
- Never say that a stress value of 0, 1, 2, or 3 is "high".
- Use ONLY the following allowed factors:
  BMI, Sleep, Stress, Screen Time, Water Intake, Smoking, Alcohol.

### Output Format:
Return ONLY a bullet list:
<ul>
<li>reason…</li>
<li>reason…</li>
<li>reason…</li>
</ul>

### User Data
BMI: {encoded_row["bmi"]:.1f}
Sleep: {encoded_row["sleep"]}
Stress Level: {encoded_row["stress"]}
Screen Time: {encoded_row["screen"]}
Water Intake: {encoded_row["water"]}
Smoking: {encoded_row["smoking"]}
Alcohol: {encoded_row["alcohol"]}

Generate the final bullet list now:
"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip()



# ================================================================
# ROUTES
# ================================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # ---------------------------------
    # Collect Input Data
    # ---------------------------------
    row = {
        "age": request.form.get("age"),
        "gender": request.form.get("gender"),
        "height_cm": request.form.get("height_cm"),
        "weight_kg": request.form.get("weight_kg"),
        "sleep": request.form.get("sleep"),
        "stress": request.form.get("stress"),
        "water": request.form.get("water"),
        "smoking": request.form.get("smoking"),
        "alcohol": request.form.get("alcohol"),
        "activity": "Moderate",
        "diet": "Average",
        "family": "No",
    }

    # Screen time → category
    screen_hours = float(request.form.get("screen"))
    if screen_hours <= 3:
        row["screen"] = "Low"
    elif screen_hours <= 6:
        row["screen"] = "Moderate"
    else:
        row["screen"] = "High"

    # ---------------------------------
    # Encode, Generate Sequence
    # ---------------------------------
    encoded = utils.encode_row(row)

    seq = utils.synthesize_sequence(encoded, days=30)

    flat = seq.reshape(-1, seq.shape[-1])
    seq_scaled = scaler.transform(flat).reshape(1, 30, 12)

    # ---------------------------------
    # Predict Risk (Rule-based)
    # ---------------------------------
    risk = utils.generate_risk_score(encoded)
    risk = max(0, min(100, risk))

    # ---------------------------------
    # AI Outputs
    # ---------------------------------
    ai_text = generate_ai_recommendation(risk, encoded)
    risk_why = generate_risk_explanation(risk, encoded)

    # ---------------------------------
    # Risk Color
    # ---------------------------------
    if risk < 30:
        risk_class = "low-risk"
    elif risk < 60:
        risk_class = "medium-risk"
    else:
        risk_class = "high-risk"

    # ---------------------------------
    # Render Result Page
    # ---------------------------------
    return render_template(
        "result.html",
        risk=f"{risk:.2f}",
        risk_value=risk,
        ai_text=ai_text,
        risk_why=risk_why,
        risk_class=risk_class
    )


# ================================================================
# Run the App
# ================================================================
if __name__ == "__main__":
    app.run(debug=True)
