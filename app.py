from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the model
model = joblib.load('model.pkl')

def get_personalized_tips(study_hours, screen_time, sleep_hours, focus_score, breaks, physical_activity, mood):
    tips = []
    if study_hours < 2:
        tips.append("📚 Try studying at least 2-3 hours daily for better outcomes.")
    if sleep_hours < 6:
        tips.append("😴 Get minimum 7-8 hours of sleep for better focus.")
    if focus_score < 5:
        tips.append("🧘 Practice mindfulness to improve your focus.")
    if screen_time > 5:
        tips.append("📱 Reduce screen time to avoid distractions.")
    if physical_activity == 0:
        tips.append("🏃‍♂️ Engage in at least 20 minutes of physical activity daily.")
    if breaks > 5:
        tips.append("🛑 Limit the number of breaks to stay in the flow.")
    if mood == 1:  # Sad
        tips.append("😊 Cheer up! Listening to music or taking a walk can help your mood.")
    if mood == 0:  # Neutral
        tips.append("🌟 Try finding small joys to uplift your mood!")
    if not tips:
        tips.append("🔥 Great habits! Maintain your awesome productivity!")
    return tips

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    study_hours = float(request.form['study_hours'])
    sleep_hours = float(request.form['sleep_hours'])
    focus_score = float(request.form['focus_score'])
    breaks = float(request.form['breaks'])
    physical_activity = int(request.form['physical_activity'])
    screen_time = float(request.form['screen_time'])
    mood = int(request.form['mood'])

    # Prepare input for model
    input_features = np.array([
        study_hours, sleep_hours, focus_score, breaks,
        physical_activity, screen_time, mood
    ]).reshape(1, -1)

    prediction = model.predict(input_features)[0]
    prediction = round(prediction, 2)

    tips = get_personalized_tips(
        study_hours, screen_time, sleep_hours, focus_score, breaks, physical_activity, mood
    )

    return render_template('index.html', prediction=prediction, tips=tips)

if __name__ == '__main__':
    app.run(debug=True)