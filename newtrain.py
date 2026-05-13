import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.models import Model

def build_ovarian_cancer_model(input_dim):
    """Builds a Deep Learning model for tabular clinical data."""
    inputs = Input(shape=(input_dim,))
    
    # Hidden Layer 1
    x = Dense(64, activation='relu')(inputs)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    
    # Hidden Layer 2
    x = Dense(32, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    
    # Output Layer (Binary Classification)
    outputs = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="OvaPredict_Model")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("🚀 Loading Ovarian Cancer Dataset...")
    # Load the test cases as our dummy training data for demonstration
    # In reality, replace 'test_cases.csv' with your large training dataset
    df = pd.read_csv("test_cases.csv")
    
    # Features and Target
    X = df.drop(columns=['Diagnosis'])
    y = df['Diagnosis']
    
    # --- NORMALIZATION STRATEGY (Crucial for your project) ---
    print("⚙️ Applying Normalization Strategies (StandardScaler)...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save the scaler so the Flask API can use it on new uploads
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # Build & Train Model
    print("🧠 Building and Training Neural Network...")
    model = build_ovarian_cancer_model(input_dim=X_train.shape[1])
    
    # Train the model
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=50, batch_size=4, verbose=1)
    
    # Evaluate
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"\n✅ Training Complete! Test Accuracy: {accuracy * 100:.2f}%")
    
    # Save Model
    model.save("ovarian_model.keras")
    print("💾 Model saved as 'ovarian_model.keras' and Scaler saved as 'scaler.pkl'")
