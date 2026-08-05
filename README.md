#  MediSense – AI-Powered Lifestyle Risk Assessment

MediSense is an AI-powered web application that estimates a user's lifestyle-related health risk based on daily habits and provides personalized recommendations with explainable insights.

The application combines machine learning, deep learning, and Generative AI to deliver an interactive health risk assessment experience.

---

## Features

- Lifestyle risk prediction
- Explainable AI-based risk analysis
- Personalized health recommendations using LLMs
- Interactive Flask web application
- Modern responsive user interface
- Risk visualization with a circular risk meter


---

## Input Parameters

The application evaluates the following lifestyle factors:

- Age
- Gender
- Height
- Weight
- Sleep Duration
- Stress Level
- Screen Time
- Water Intake
- Smoking Habit
- Alcohol Consumption

---

## Workflow

1. User enters lifestyle information.
2. Input data is encoded and preprocessed.
3. BMI is calculated.
4. A synthetic 30-day lifestyle sequence is generated.
5. Data is normalized using a trained StandardScaler.
6. Risk score is generated.
7. Groq Llama 3.1 generates:
   - Risk explanation
   - Personalized lifestyle recommendations
8. Results are displayed through an interactive dashboard.

