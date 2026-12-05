import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "Credit_Card.pkl")
NUM_FEATURES = 10

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Credit Card Predictor</title>
  <style>
    :root {
      --bg-dark: #0b1020;
      --bg-card: #131b33;
      --bg-input: #0d1428;
      --border: rgba(255, 255, 255, 0.09);
      --text-main: #f1f5f9;
      --text-muted: #94a3b8;
      --accent: #38bdf8;
      --accent-2: #818cf8;
      --success: #22c55e;
      --danger: #f43f5e;
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }

    body {
      min-height: 100vh;
      background: radial-gradient(circle at top left, rgba(56, 189, 248, 0.14), transparent 40%),
                  radial-gradient(circle at bottom right, rgba(129, 140, 248, 0.14), transparent 40%),
                  var(--bg-dark);
      color: var(--text-main);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px 16px;
    }

    .container {
      width: 100%;
      max-width: 780px;
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
      animation: fadeIn 0.35s ease-out;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(10px); }
      to { opacity: 1; transform: translateY(0); }
    }

    .header {
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 18px;
    }

    .badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: var(--accent);
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.25);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }

    h1 {
      font-size: 1.75rem;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .subtitle {
      color: var(--text-muted);
      font-size: 0.95rem;
    }

    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }

    .field {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }

    label {
      font-size: 0.85rem;
      font-weight: 500;
      color: var(--text-muted);
    }

    input[type="number"] {
      width: 100%;
      padding: 11px 13px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg-input);
      color: var(--text-main);
      font-size: 0.95rem;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    input[type="number"]:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.18);
    }

    .actions {
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
    }

    button {
      flex: 1;
      min-width: 180px;
      padding: 13px 20px;
      border: none;
      border-radius: 12px;
      font-size: 0.98rem;
      font-weight: 600;
      cursor: pointer;
      color: #061021;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      transition: transform 0.15s ease, filter 0.2s ease;
    }

    button:hover {
      filter: brightness(1.07);
      transform: translateY(-1px);
    }

    button:active {
      transform: translateY(0);
    }

    .btn-secondary {
      flex: 0 0 auto;
      background: rgba(255, 255, 255, 0.06);
      color: var(--text-main);
      border: 1px solid var(--border);
    }

    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.11);
    }

    .result-box {
      margin-top: 24px;
      padding: 20px;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: rgba(13, 20, 40, 0.85);
    }

    .result-title {
      font-size: 1.15rem;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .pos { color: var(--success); }
    .neg { color: var(--danger); }
    .err { color: var(--danger); }

    .prob-text {
      color: var(--text-muted);
      font-size: 0.92rem;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <span class="badge">Keras Sequential • 10 Features</span>
      <h1>Credit Card Prediction Dashboard</h1>
      <p class="subtitle">Enter the 10 feature values below to run inference using <code>Credit_Card.pkl</code>.</p>
    </div>

    <form method="POST">
      <div class="grid">
        {% for i in range(num_features) %}
        <div class="field">
          <label for="f{{ i + 1 }}">Feature {{ i + 1 }}</label>
          <input
            type="number"
            step="any"
            id="f{{ i + 1 }}"
            name="f{{ i + 1 }}"
            value="{{ values[i] }}"
            placeholder="0.0"
            required
          />
        </div>
        {% endfor %}
      </div>

      <div class="actions">
        <button type="submit">Predict Outcome</button>
        <button type="button" class="btn-secondary" onclick="clearInputs()">Reset</button>
      </div>
    </form>

    {% if error %}
    <div class="result-box">
      <div class="result-title err">Input Error</div>
      <p class="prob-text">{{ error }}</p>
    </div>
    {% elif prediction is not none %}
    <div class="result-box">
      <div class="result-title {{ 'pos' if prediction == 1 else 'neg' }}">
        Predicted Class: {{ prediction }} ({{ "Positive / Class 1" if prediction == 1 else "Negative / Class 0" }})
      </div>
      <p class="prob-text">Model Probability Score: <strong>{{ "%.4f"|format(probability) }}</strong></p>
    </div>
    {% endif %}
  </div>

  <script>
    function clearInputs() {
      document.querySelectorAll('input[type="number"]').forEach((el) => {
        el.value = "";
      });
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    values = [""] * NUM_FEATURES
    prediction = None
    probability = None
    error = None

    if request.method == "POST":
        try:
            parsed = []
            for i in range(NUM_FEATURES):
                raw_val = request.form.get(f"f{i + 1}", "").strip()
                values[i] = raw_val
                parsed.append(float(raw_val))

            arr = np.array([parsed], dtype=np.float32)
            prob = float(model.predict(arr, verbose=0)[0][0])
            probability = prob
            prediction = 1 if prob >= 0.5 else 0
        except ValueError:
            error = "Please enter valid numeric values for all 10 features."
        except Exception as exc:
            error = f"Prediction failed: {exc}"

    return render_template_string(
        HTML_TEMPLATE,
        num_features=NUM_FEATURES,
        values=values,
        prediction=prediction,
        probability=probability,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
