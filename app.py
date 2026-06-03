from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load Trained Model
model = joblib.load("house_price_model.pkl")

# Home Route
@app.route('/')
def home():

    return render_template('index.html')


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    try:

        # Get JSON data from frontend
        data = request.get_json(force=True)

        # Convert JSON to DataFrame
        input_data = pd.DataFrame([data])

        # Match model columns
        input_data = input_data.reindex(
            columns=model.feature_names_in_,
            fill_value=0
        )

        # Predict
        prediction = model.predict(input_data)

        # Return JSON response
        return jsonify({
            "success": True,
            "predicted_house_price": round(float(prediction[0]), 2)
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })


# Run Flask App
if __name__ == '__main__':

    app.run(
        debug=True,
        use_reloader=False
    )