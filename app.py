from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# Load and train model
data = pd.read_csv("student_data.csv")
X = data[['attendance', 'study_hours', 'previous_marks']]
y = data['final_marks']

model = LinearRegression()
model.fit(X, y)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None   # ✅ VERY IMPORTANT LINE

    if request.method == "POST":
        attendance = int(request.form["attendance"])
        study_hours = int(request.form["study_hours"])
        previous_marks = int(request.form["previous_marks"])

        prediction = model.predict(
            pd.DataFrame(
                [[attendance, study_hours, previous_marks]],
                columns=X.columns
            )
        )[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
