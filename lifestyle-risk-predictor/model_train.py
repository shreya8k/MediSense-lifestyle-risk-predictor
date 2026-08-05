import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Bidirectional, Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import utils
# -----------------------------------
# STEP 1: Load dataset and create X, y
# -----------------------------------

def load_and_prepare_data():
    print("Loading dataset...")
    df = pd.read_excel("dataset.xlsx")   # Make sure file is in same folder
    print("Dataset shape:", df.shape)

    print("Creating sequences and labels...")
    X, y = utils.create_training_data(df, days=30)

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y
# -----------------------------------
# STEP 2: Scale the sequences
# -----------------------------------

def scale_sequences(X):
    nsamples, days, nfeat = X.shape

    # Flatten for scaler
    flat = X.reshape(-1, nfeat)

    print("Fitting scaler on flattened data:", flat.shape)
    scaler = StandardScaler()
    scaler.fit(flat)

    # Save scaler for inference (Flask app)
    utils.save_scaler(scaler)

    # Transform
    flat_scaled = scaler.transform(flat)

    # Reshape back
    X_scaled = flat_scaled.reshape(nsamples, days, nfeat)

    print("Scaling complete.")
    return X_scaled, scaler
# -----------------------------------
# STEP 3: Build the BiLSTM model
# -----------------------------------

def build_model(timesteps, features):
    model = Sequential()
    model.add(Bidirectional(LSTM(64, return_sequences=True), input_shape=(timesteps, features)))
    model.add(Dropout(0.3))

    model.add(Bidirectional(LSTM(32)))
    model.add(Dropout(0.2))

    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))  # regression output

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model
# -----------------------------------
# STEP 4: Train the model
# -----------------------------------

def train_model():
    # Load and prepare data
    X, y = load_and_prepare_data()

    # Scale
    X_scaled, scaler = scale_sequences(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # Build model
    model = build_model(
        timesteps=X_train.shape[1],
        features=X_train.shape[2]
    )

    print("Starting training...")

    history = model.fit(
        X_train, y_train,
        epochs=25,
        batch_size=16,
        validation_data=(X_test, y_test)
    )

    print("Training complete.")

    # Save model
    model.save("bilstm_model.h5")
    print("Model saved as bilstm_model.h5")

    return model, history
