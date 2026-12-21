import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dt.pkl"), "rb") as f:
    model = pickle.load(f)


def number(name, label, lo, hi, step, default):
    return {"name": name, "label": label, "min": lo, "max": hi, "step": step, "default": default}


def choice(name, label, options, default):
    return {"name": name, "label": label, "options": options, "default": default}


# Category codes follow sklearn's LabelEncoder (alphabetical order).
# Change them here if your training notebook encoded them differently.
SECTIONS = {
    "About you": [
        number("person_age", "Age", 18, 100, 1, 25),
        choice("person_gender", "Gender", [(0, "Female"), (1, "Male")], 0),
        choice("person_education", "Education", [(3, "High school"), (0, "Associate"),
               (1, "Bachelor’s"), (4, "Master’s"), (2, "Doctorate")], 1),
        number("person_income", "Yearly income ($)", 8000, 10000000, 1, 60000),
        number("person_emp_exp", "Work experience (years)", 0, 60, 1, 3),
        choice("person_home_ownership", "Home", [(3, "Rent"), (0, "Mortgage"), (2, "Own"), (1, "Other")], 3),
    ],
    "The loan": [
        number("loan_amnt", "Loan amount ($)", 500, 35000, 1, 8000),
        choice("loan_intent", "Purpose", [(1, "Education"), (3, "Medical"), (5, "Business venture"),
               (4, "Personal"), (0, "Debt consolidation"), (2, "Home improvement")], 1),
        number("loan_int_rate", "Interest rate (%)", 5, 20, 0.01, 11),
    ],
    "Credit history": [
        number("cb_person_cred_hist_length", "Credit history (years)", 2, 30, 1, 4),
        number("credit_score", "Credit score", 390, 850, 1, 650),
        choice("previous_loan_defaults_on_file", "Defaulted on a loan before?", [(0, "No"), (1, "Yes")], 0),
    ],
}
FIELDS = [field for group in SECTIONS.values() for field in group]


def read_form(form):
    data = {}
    for f in FIELDS:
        try:
            value = float(form[f["name"]])
        except (KeyError, ValueError):
            raise ValueError(f"Enter a value for {f['label']}.")
        if "options" in f:
            if value not in [code for code, _ in f["options"]]:
                raise ValueError(f"Choose an option for {f['label']}.")
        elif not f["min"] <= value <= f["max"]:
            raise ValueError(f"{f['label']} must be between {f['min']} and {f['max']}.")
        data[f["name"]] = value
    data["loan_percent_income"] = round(data["loan_amnt"] / data["person_income"], 2)
    return data


@app.route("/", methods=["GET", "POST"])
def home():
    values = {f["name"]: str(f["default"]) for f in FIELDS}
    result = error = share = None
    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            data = read_form(request.form)
            row = pd.DataFrame([data])[list(model.feature_names_in_)]
            result = int(model.predict(row)[0])
            share = round(data["loan_amnt"] / data["person_income"] * 100)
        except ValueError as e:
            error = str(e)
    return render_template_string(PAGE, sections=SECTIONS, values=values,
                                  result=result, error=error, share=share)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Loan approval check</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@700&family=Public+Sans:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--ink:#14233b;--bg:#e8eef4;--paper:#fff;--line:#c5d0de;--go:#0f7b55;--no:#b3263a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 'Public Sans',sans-serif}
header{background:var(--ink);color:#fff;padding:40px 20px 96px}
.wrap{max-width:1040px;margin:auto}
h1{font:700 clamp(2rem,5vw,3.2rem)/1.1 'Bricolage Grotesque',sans-serif;margin:0 0 8px}
header p{margin:0;color:#c9d6ea}
main{display:grid;grid-template-columns:1fr 300px;gap:24px;max-width:1080px;margin:-64px auto 40px;padding:0 20px;align-items:start}
form,aside{background:var(--paper);border-radius:6px;box-shadow:0 12px 32px #14233b1f}
form{padding:28px}
fieldset{border:0;padding:0;margin:0 0 28px;display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
legend{font:700 1.3rem 'Bricolage Grotesque',sans-serif;margin-bottom:12px;width:100%;border-bottom:2px solid var(--ink)}
label{font-weight:600;font-size:.9rem}
input,select{display:block;width:100%;margin-top:4px;padding:11px;border:1px solid var(--line);border-radius:4px;background:#f8fafc;color:var(--ink);font:inherit}
input:focus,select:focus,button:focus-visible{outline:3px solid #4c7ddb;outline-offset:1px}
button{width:100%;padding:15px;border:0;border-radius:4px;background:var(--ink);color:#fff;font:600 1.05rem 'Public Sans',sans-serif;cursor:pointer}
button:hover{background:#24406b}
aside{position:sticky;top:20px;padding:28px 20px;text-align:center}
.stamp{display:inline-block;margin:16px 0;padding:14px 18px;border:5px double;border-radius:8px;font:700 2rem/1.1 'Bricolage Grotesque',sans-serif;transform:rotate(-7deg)}
.go{color:var(--go)}.no{color:var(--no)}
@media(prefers-reduced-motion:no-preference){.stamp{animation:press .35s ease-out}@keyframes press{from{transform:scale(1.8) rotate(-7deg);opacity:0}}}
small{display:block;color:#53627a}
@media(max-width:760px){main{grid-template-columns:1fr}aside{position:static}}
</style>
</head>
<body>
<header><div class="wrap">
<h1>Will this loan be approved?</h1>
<p>Fill in the application and a decision tree model gives its prediction.</p>
</div></header>
<main>
<form method="post" action="/#result">
{% for title, fields in sections.items() %}
<fieldset><legend>{{ title }}</legend>
{% for f in fields %}
<label>{{ f.label }}
{% if f.options %}
<select name="{{ f.name }}">
{% for code, text in f.options %}<option value="{{ code }}" {% if values[f.name] == code|string %}selected{% endif %}>{{ text }}</option>{% endfor %}
</select>
{% else %}
<input type="number" name="{{ f.name }}" min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}" value="{{ values[f.name] }}" required>
{% endif %}
</label>
{% endfor %}
</fieldset>
{% endfor %}
<button type="submit">Check approval</button>
</form>
<aside id="result" aria-live="polite">
{% if error %}
<p class="no"><strong>{{ error }}</strong></p>
{% elif result is not none %}
<div class="stamp {{ 'go' if result == 1 else 'no' }}">{{ 'Approved' if result == 1 else 'Not approved' }}</div>
<p>This loan is {{ share }}% of the yearly income.</p>
<small>A model prediction, not a lender’s decision.</small>
{% else %}
<p><strong>Your result appears here.</strong></p>
<small>Amounts are in US dollars.</small>
{% endif %}
</aside>
</main>
</body>
</html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
