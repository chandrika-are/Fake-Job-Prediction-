import os
import numpy as np
import pickle
import tensorflow as tf
import io
import csv
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Disable OneDNN & Reduce TensorFlow Logging
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

app = Flask(__name__)

app.secret_key = "supersecretkey" 

# Load Tokenizer
print("Loading tokenizer...")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)
print("Tokenizer loaded!")

# Load TFLite model
print("Loading TFLite model...")
interpreter = tf.lite.Interpreter(model_path="fake_job_lstm_model.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
print("TFLite model loaded!")

MAX_SEQUENCE_LENGTH = 200

def preprocess_text(text):
    sequence = tokenizer.texts_to_sequences([text])
    return pad_sequences(sequence, maxlen=MAX_SEQUENCE_LENGTH, dtype="float32")

# @app.route("/")
# def home():
#     if 'logged_in' in session and session['logged_in']:
#         return render_template("index.html", username=session.get("username"))
#     else:
#         return redirect(url_for("login"))

@app.route("/")
def home():
    
    return render_template("home.html")  # always show public homepage

@app.route("/contact")
def contact():
    return render_template("contact.html")

@app.route("/about")
def about():
    return render_template("about.html")



@app.route("/dashboard")
def dashboard():
    if 'logged_in' in session and session['logged_in']:
        return render_template("index.html", username=session.get("username"))
    else:
        return redirect(url_for("login"))


    
    
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        
        # Save user to session (simulate DB)
        session['user'] = {'username': username, 'password': password}
        flash("Registered successfully! Please login.")
        return redirect(url_for("login"))
    
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        # Check if user exists in session
        user = session.get("user")
        if user and user["username"] == username and user["password"] == password:
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid credentials")
    
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for("login"))


@app.route("/predict", methods=["POST"])
def predict():
    combined_text = request.form.get("combined_text")
    file = request.files.get("job_file")
    results = []

    def map_prediction_to_label_and_confidence(pred):
        if pred >= 0.5:
            label = "Fraudulent"
            confidence = int(pred * 100)
        else:
            label = "Legitimate"
            confidence = int((1 - pred) * 100)
        confidence = min(max(confidence, 50), 99)  # Clamp between 50 and 99
        return label, confidence

    # 🔄 Handle CSV input
    if file and file.filename.endswith(".csv"):
        try:
            content = file.read().decode("utf-8").strip()
        except UnicodeDecodeError:
            file.seek(0)
            content = file.read().decode("latin1").strip()

        stream = io.StringIO(content)
        csv_input = csv.DictReader(stream)

        for row in csv_input:
            raw_text = row.get("combined_text", "").strip()
            if not raw_text:
                continue

            input_data = preprocess_text(raw_text)
            interpreter.set_tensor(input_details[0]["index"], input_data)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]["index"])[0][0]

            result, confidence = map_prediction_to_label_and_confidence(prediction)

            results.append({
                "text": raw_text[:75] + ("..." if len(raw_text) > 75 else ""),
                "result": result,
                "confidence": confidence
            })

        return render_template("index.html", prediction_list=results,
                               labels=[r["text"] for r in results],
                               data=[r["confidence"] for r in results],
                               colors=["#e74c3c" if r["result"] == "Fraudulent" else "#2ecc71" for r in results])

    # Single job description prediction
    elif combined_text:
        input_data = preprocess_text(combined_text)
        interpreter.set_tensor(input_details[0]["index"], input_data)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]["index"])[0][0]

        result, confidence = map_prediction_to_label_and_confidence(prediction)

        return render_template("index.html", prediction=result, confidence=confidence)

    # No input
    else:
        return render_template("index.html", prediction="Please enter a job description or upload a valid CSV file.")


    
    
if __name__ == "__main__":
    app.run(debug=True)
