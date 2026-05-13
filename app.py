import os
import uuid
import joblib
import warnings
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash
from jinja2 import DictLoader

# Machine Learning Imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel

warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = "ovarian_cancer_diagnostic_system_key"
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- IN-MEMORY DATABASE ---
users_db = {
    "admin@med.com": {"id": str(uuid.uuid4()), "name": "System Admin", "password": "admin", "role": "admin"}
}
# Store prediction history
history_db = []

# ==========================================
# MODULAR HTML TEMPLATES
# ==========================================

BASE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OC Predictor Pro</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
</head>
<body class="bg-gray-50 flex flex-col min-h-screen">
    <nav class="bg-slate-900 text-white shadow-xl p-4">
        <div class="container mx-auto flex justify-between items-center">
            <a href="/" class="text-2xl font-black tracking-tighter flex items-center gap-2">
                <span class="bg-indigo-600 p-1 rounded"><i class="fas fa-dna"></i></span> OC PREDICT
            </a>
            <div class="hidden md:flex space-x-8 items-center font-medium text-sm">
                {% if session.get('user_email') %}
                    <a href="/predict" class="hover:text-indigo-400">Diagnosis</a>
                    <a href="/history" class="hover:text-indigo-400">History</a>
                    <a href="/code" class="hover:text-indigo-400">Training Code</a>
                    {% if session['user_role'] == 'admin' %}
                        <a href="/admin/users" class="hover:text-indigo-400">Manage Users</a>
                        <a href="/train" class="hover:text-indigo-400 font-bold text-indigo-400">Training Lab</a>
                    {% endif %}
                    <div class="h-4 w-px bg-slate-700"></div>
                    <span class="text-slate-400">User: {{ session['user_name'] }}</span>
                    <a href="/logout" class="bg-red-600 px-4 py-2 rounded-lg hover:bg-red-700 transition">Logout</a>
                {% else %}
                    <a href="/login" class="hover:text-indigo-400">Login</a>
                    <a href="/register" class="bg-indigo-600 px-5 py-2 rounded-lg hover:bg-indigo-700 transition">Register</a>
                {% endif %}
            </div>
        </div>
    </nav>
    
    <main class="container mx-auto mt-10 p-4 flex-grow">
        {% with messages = get_flashed_messages(with_categories=true) %}
          {% if messages %}
            {% for category, message in messages %}
              <div class="max-w-4xl mx-auto p-4 mb-6 rounded-xl border {% if category == 'error' %}bg-red-50 text-red-700 border-red-100{% else %}bg-emerald-50 text-emerald-700 border-emerald-100{% endif %} flex items-center gap-3">
                <i class="fas {% if category == 'error' %}fa-circle-xmark{% else %}fa-circle-check{% endif %}"></i>
                {{ message }}
              </div>
            {% endfor %}
          {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </main>

    <footer class="bg-white border-t mt-16 py-8">
        <div class="container mx-auto text-center text-slate-400 text-xs">
            &copy; 2025 Ovarian Cancer ML Research Portal. All clinical data processed locally.
        </div>
    </footer>
</body>
</html>
"""

LANDING_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="flex flex-col items-center text-center py-20">
    <div class="inline-block bg-indigo-50 text-indigo-600 px-4 py-1.5 rounded-full text-xs font-bold uppercase tracking-widest mb-8 border border-indigo-100">AI-Powered Oncology</div>
    <h1 class="text-7xl font-black text-slate-900 mb-8 tracking-tight">Detect Cancer with <br><span class="text-indigo-600">Ensemble Logic.</span></h1>
    <p class="text-xl text-slate-500 max-w-2xl mb-12 leading-relaxed">
        Upload individual patient records and get high-confidence diagnostic results using our verified Stacking and Bagged SVM classifiers.
    </p>
    <div class="flex gap-6">
        {% if session.get('user_email') %}
            <a href="/predict" class="bg-slate-900 text-white px-12 py-5 rounded-2xl font-bold text-lg shadow-2xl hover:bg-black transition-transform hover:-translate-y-1">Open Diagnostic Engine</a>
        {% else %}
            <a href="/predict" class="bg-slate-900 text-white px-12 py-5 rounded-2xl font-bold text-lg shadow-2xl hover:bg-black transition-transform hover:-translate-y-1">Start Diagnosis</a>
            <a href="/register" class="bg-white border-2 border-slate-200 text-slate-700 px-12 py-5 rounded-2xl font-bold text-lg hover:border-indigo-600 hover:text-indigo-600 transition-all">Create Account</a>
        {% endif %}
    </div>
</div>
{% endblock %}
"""

LOGIN_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-md mx-auto bg-white p-10 rounded-3xl shadow-2xl border border-slate-100">
    <h2 class="text-3xl font-black text-slate-900 mb-2">Login</h2>
    <p class="text-slate-400 mb-8">Access the diagnostic laboratory.</p>
    <form method="POST">
        <div class="mb-5">
            <label class="block text-slate-700 text-sm font-bold mb-2">Email Address</label>
            <input type="email" name="email" required placeholder="admin@med.com" class="w-full px-5 py-4 bg-slate-50 border border-slate-200 rounded-2xl focus:ring-4 focus:ring-indigo-100 focus:border-indigo-500 outline-none transition-all">
        </div>
        <div class="mb-8">
            <label class="block text-slate-700 text-sm font-bold mb-2">Password</label>
            <input type="password" name="password" required placeholder="••••••••" class="w-full px-5 py-4 bg-slate-50 border border-slate-200 rounded-2xl focus:ring-4 focus:ring-indigo-100 focus:border-indigo-500 outline-none transition-all">
        </div>
        <button type="submit" class="w-full bg-indigo-600 text-white font-bold py-5 rounded-2xl hover:bg-indigo-700 shadow-xl shadow-indigo-100 transition-all">Enter Dashboard</button>
    </form>
</div>
{% endblock %}
"""

REGISTER_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-md mx-auto bg-white p-10 rounded-3xl shadow-2xl border border-slate-100">
    <h2 class="text-3xl font-black text-slate-900 mb-2">Register</h2>
    <p class="text-slate-400 mb-8">Set up your medical researcher profile.</p>
    <form method="POST">
        <div class="mb-4">
            <label class="block text-slate-700 text-sm font-bold mb-2">Full Name</label>
            <input type="text" name="name" required class="w-full px-5 py-3.5 bg-slate-50 border border-slate-200 rounded-2xl outline-none focus:border-indigo-500">
        </div>
        <div class="mb-4">
            <label class="block text-slate-700 text-sm font-bold mb-2">Email Address</label>
            <input type="email" name="email" required class="w-full px-5 py-3.5 bg-slate-50 border border-slate-200 rounded-2xl outline-none focus:border-indigo-500">
        </div>
        <div class="mb-4">
            <label class="block text-slate-700 text-sm font-bold mb-2">Password</label>
            <input type="password" name="password" required class="w-full px-5 py-3.5 bg-slate-50 border border-slate-200 rounded-2xl outline-none focus:border-indigo-500">
        </div>
        <div class="mb-8">
            <label class="block text-slate-700 text-sm font-bold mb-2">Role Type</label>
            <select name="role" class="w-full px-5 py-3.5 bg-slate-50 border border-slate-200 rounded-2xl outline-none focus:border-indigo-500">
                <option value="user">Medical Personnel</option>
                <option value="admin">System Administrator</option>
            </select>
        </div>
        <button type="submit" class="w-full bg-indigo-600 text-white font-bold py-5 rounded-2xl hover:bg-indigo-700 transition-all">Create Profile</button>
    </form>
</div>
{% endblock %}
"""

ADMIN_USERS_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-5xl mx-auto bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
    <div class="p-8 border-b bg-slate-50 flex justify-between items-center">
        <h2 class="text-2xl font-black text-slate-900">Patient Database Managers</h2>
        <span class="bg-indigo-600 text-white px-4 py-1 rounded-full text-[10px] font-black uppercase tracking-widest">{{ users|length }} Active</span>
    </div>
    <div class="overflow-x-auto">
        <table class="w-full text-left">
            <thead class="bg-slate-50 text-slate-400 text-[10px] font-black uppercase tracking-widest">
                <tr>
                    <th class="px-8 py-4">User</th>
                    <th class="px-8 py-4">Email</th>
                    <th class="px-8 py-4">Role</th>
                    <th class="px-8 py-4 text-center">Delete</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
                {% for email, u in users.items() %}
                <tr class="hover:bg-slate-50/50 transition-colors">
                    <td class="px-8 py-6 font-bold text-slate-700">{{ u.name }}</td>
                    <td class="px-8 py-6 text-slate-500">{{ email }}</td>
                    <td class="px-8 py-6">
                        <span class="px-3 py-1 rounded-full text-[10px] font-black uppercase tracking-widest {% if u.role == 'admin' %}bg-purple-100 text-purple-700{% else %}bg-blue-100 text-blue-700{% endif %}">
                            {{ u.role }}
                        </span>
                    </td>
                    <td class="px-8 py-6 text-center">
                        {% if email != session['user_email'] %}
                        <form action="/admin/delete/{{ email }}" method="POST" onsubmit="return confirm('Remove this user?');">
                            <button class="text-slate-300 hover:text-red-600 transition-all"><i class="fas fa-trash-can"></i></button>
                        </form>
                        {% else %}
                        <span class="text-slate-200 text-xs">Current</span>
                        {% endif %}
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</div>
{% endblock %}
"""

TRAIN_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-2xl mx-auto bg-white p-12 rounded-3xl shadow-xl border border-slate-100">
    <div class="flex items-center gap-6 mb-10">
        <div class="bg-indigo-600 text-white p-5 rounded-2xl text-2xl shadow-lg shadow-indigo-100"><i class="fas fa-microchip"></i></div>
        <div>
            <h2 class="text-3xl font-black text-slate-900">Training Lab</h2>
            <p class="text-slate-400">Regenerate model artifacts from raw data.</p>
        </div>
    </div>
    
    <div class="bg-slate-900 p-6 rounded-2xl mb-10">
        <h4 class="text-indigo-400 font-bold text-xs uppercase tracking-widest mb-2">Current Configuration</h4>
        <p class="text-slate-400 text-sm leading-relaxed">Source: <strong>Supplementary data 1.xlsx</strong><br>Features: Multi-Biomarker Analysis<br>Ensemble: Stacking + Bagging</p>
    </div>

    <form method="POST">
        <button type="submit" class="w-full bg-indigo-600 text-white font-bold py-5 rounded-2xl hover:bg-indigo-700 shadow-xl shadow-indigo-100 transition-all flex items-center justify-center gap-3">
            <i class="fas fa-play"></i> Run Training Pipeline
        </button>
    </form>

    {% if results %}
    <div class="mt-12 pt-12 border-t border-slate-100 grid grid-cols-2 gap-6">
        <div class="bg-slate-50 p-6 rounded-2xl border border-slate-100 text-center">
            <p class="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-1">Stacking</p>
            <div class="text-4xl font-black text-indigo-600">{{ results.stack_acc }}%</div>
        </div>
        <div class="bg-slate-50 p-6 rounded-2xl border border-slate-100 text-center">
            <p class="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-1">Bagging</p>
            <div class="text-4xl font-black text-indigo-600">{{ results.bag_acc }}%</div>
        </div>
    </div>
    {% endif %}
</div>
{% endblock %}
"""

PREDICT_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-5xl mx-auto">
    <div class="bg-white p-12 rounded-3xl shadow-2xl border border-slate-100 mb-12">
        <h2 class="text-4xl font-black text-slate-900 mb-2">Diagnosis Engine</h2>
        <p class="text-slate-400 mb-10">Upload a single-row CSV (patient record) for instant analysis.</p>
        
        <form method="POST" enctype="multipart/form-data">
            <div class="relative group">
                <div class="absolute -inset-1 bg-gradient-to-r from-indigo-600 to-slate-900 rounded-2xl blur opacity-10 group-hover:opacity-20 transition duration-1000"></div>
                <div class="relative flex flex-col items-center justify-center border-2 border-dashed border-slate-200 rounded-2xl p-16 bg-slate-50/50 hover:bg-white hover:border-indigo-400 transition-all cursor-pointer">
                    <input type="file" name="file" accept=".csv" required class="absolute inset-0 opacity-0 cursor-pointer">
                    <i class="fas fa-file-csv text-6xl text-slate-200 mb-6 group-hover:text-indigo-500 transition-colors"></i>
                    <p class="text-slate-600 font-bold text-lg">Select Patient CSV File</p>
                    <p class="text-slate-400 text-sm mt-1">Upload the record extracted from the dataset</p>
                </div>
            </div>
            <button type="submit" class="mt-10 w-full bg-slate-900 text-white font-black py-6 rounded-2xl hover:bg-black shadow-2xl transition-all uppercase tracking-widest">
                Process Diagnostics
            </button>
        </form>
    </div>

    {% if results %}
    <div class="bg-white rounded-3xl shadow-xl border border-slate-100 overflow-hidden">
        <div class="p-8 border-b bg-slate-50 flex justify-between items-center">
            <h2 class="text-2xl font-black">Clinical Results</h2>
            <div class="flex gap-4">
                <div class="flex items-center gap-2 text-[10px] font-black uppercase tracking-tighter">
                    <span class="w-3 h-3 rounded-full bg-red-500"></span> Cancer detected
                </div>
                <div class="flex items-center gap-2 text-[10px] font-black uppercase tracking-tighter">
                    <span class="w-3 h-3 rounded-full bg-emerald-500"></span> Benign
                </div>
            </div>
        </div>
        <div class="overflow-x-auto">
            <table class="w-full text-left">
                <thead class="bg-white border-b text-[10px] text-slate-400 font-black uppercase tracking-widest">
                    <tr>
                        <th class="px-8 py-4">Record Identifier</th>
                        <th class="px-8 py-4">Stacking Consensus</th>
                        <th class="px-8 py-4">Bagged SVM Verification</th>
                    </tr>
                </thead>
                <tbody class="divide-y divide-slate-100">
                    {% for r in results %}
                    <tr class="hover:bg-slate-50/50 transition">
                        <td class="px-8 py-8 font-mono text-xs text-slate-400">PATIENT_CASE_{{ r.id }}</td>
                        <td class="px-8 py-8">
                            <div class="flex items-center gap-3">
                                <div class="w-12 h-12 rounded-full flex items-center justify-center {% if r.is_cancer %}bg-red-50 text-red-600{% else %}bg-emerald-50 text-emerald-600{% endif %}">
                                    <i class="fas {% if r.is_cancer %}fa-triangle-exclamation{% else %}fa-circle-check{% endif %} text-xl"></i>
                                </div>
                                <span class="text-lg font-black {% if r.is_cancer %}text-red-600{% else %}text-emerald-600{% endif %}">
                                    {{ r.stack }}
                                </span>
                            </div>
                        </td>
                        <td class="px-8 py-8">
                            <span class="px-4 py-2 rounded-xl text-xs font-black uppercase tracking-widest {% if r.is_cancer %}bg-red-100 text-red-700{% else %}bg-emerald-100 text-emerald-700{% endif %}">
                                {{ r.bag }}
                            </span>
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>
    </div>
    {% endif %}
</div>
{% endblock %}
"""

# NEW: Training Code Page
CODE_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-5xl mx-auto">
    <div class="flex items-center justify-between mb-8">
        <div>
            <h2 class="text-3xl font-black text-slate-900">Training Algorithm</h2>
            <p class="text-slate-400">Review the Python logic used for feature selection and ensemble training.</p>
        </div>
        <i class="fas fa-code text-4xl text-slate-200"></i>
    </div>
    
    <div class="bg-slate-900 rounded-3xl p-8 overflow-hidden shadow-2xl">
        <pre class="text-indigo-300 font-mono text-sm leading-relaxed overflow-x-auto">
# Core ML Pipeline Architecture
def train_system():
    X_raw, y = get_training_data()
    
    # 1. Cleaning & Imputation
    X = X_raw.select_dtypes(include=[np.number])
    for col in X.columns: 
        X[col].fillna(X[col].median(), inplace=True)
    
    # 2. Normalization (Min-Max)
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. Feature Selection (Random Forest Meta-Selector)
    rf = RandomForestClassifier(n_estimators=100)
    sel = SelectFromModel(rf, threshold="median")
    X_final = sel.fit_transform(X_scaled, y)
    
    # 4. Ensemble Construction (Stacking)
    stack = StackingClassifier(
        estimators=[
            ('knn', KNeighborsClassifier(n_neighbors=3)),
            ('svm', SVC(C=10, probability=True)),
            ('rf', RandomForestClassifier(n_estimators=50))
        ],
        final_estimator=LogisticRegression()
    )
    
    # 5. Ensemble Construction (Bagging)
    bag = BaggingClassifier(
        estimator=SVC(C=10, probability=True), 
        n_estimators=10
    )
    
    return stack.fit(X_final, y), bag.fit(X_final, y)
        </pre>
    </div>
    <div class="mt-8 p-6 bg-white border border-slate-100 rounded-2xl flex items-start gap-4">
        <div class="bg-amber-100 text-amber-600 p-3 rounded-lg"><i class="fas fa-info-circle"></i></div>
        <p class="text-slate-500 text-sm">This algorithm implements the <strong>clinical normalization strategy</strong> discussed in the paper, utilizing both distance-based and margin-based learners to maximize predictive sensitivity.</p>
    </div>
</div>
{% endblock %}
"""

# NEW: History Page
HISTORY_HTML = """
{% extends "base.html" %}
{% block content %}
<div class="max-w-6xl mx-auto">
    <div class="flex items-center justify-between mb-8">
        <div>
            <h2 class="text-3xl font-black text-slate-900">Diagnostic Logs</h2>
            <p class="text-slate-400">View history of all patient analysis conducted on this server.</p>
        </div>
        <i class="fas fa-history text-4xl text-slate-200"></i>
    </div>

    {% if history %}
    <div class="bg-white rounded-3xl shadow-sm border border-slate-200 overflow-hidden">
        <table class="w-full text-left">
            <thead class="bg-slate-50 text-[10px] text-slate-400 font-black uppercase tracking-widest">
                <tr>
                    <th class="px-8 py-4">Timestamp</th>
                    <th class="px-8 py-4">Conducted By</th>
                    <th class="px-8 py-4">File Name</th>
                    <th class="px-8 py-4">Case Summary</th>
                </tr>
            </thead>
            <tbody class="divide-y divide-slate-100">
                {% for log in history %}
                <tr class="hover:bg-slate-50/50 transition-colors">
                    <td class="px-8 py-6 text-sm text-slate-600">{{ log.timestamp }}</td>
                    <td class="px-8 py-6 font-bold text-slate-700">{{ log.user }}</td>
                    <td class="px-8 py-6 font-mono text-xs text-indigo-500">{{ log.filename }}</td>
                    <td class="px-8 py-6">
                        <div class="flex gap-2">
                            {% for r in log.results %}
                                <span class="w-3 h-3 rounded-full {% if r.is_cancer %}bg-red-500{% else %}bg-emerald-500{% endif %}" title="{{ r.stack }}"></span>
                            {% endfor %}
                            <span class="text-xs text-slate-400 ml-2">({{ log.results|length }} records)</span>
                        </div>
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
    {% else %}
    <div class="text-center py-20 bg-white rounded-3xl border border-dashed border-slate-200">
        <p class="text-slate-400">No diagnostic history found. <a href="/predict" class="text-indigo-600 font-bold hover:underline">Run a diagnosis</a> to populate this list.</p>
    </div>
    {% endif %}
</div>
{% endblock %}
"""

# Registering templates
app.jinja_loader = DictLoader({
    "base.html": BASE_HTML,
    "landing.html": LANDING_HTML,
    "login.html": LOGIN_HTML,
    "register.html": REGISTER_HTML,
    "users.html": ADMIN_USERS_HTML,
    "train.html": TRAIN_HTML,
    "predict.html": PREDICT_HTML,
    "code.html": CODE_HTML,
    "history.html": HISTORY_HTML
})

# ==========================================
# BACKEND LOGIC & ML PIPELINE
# ==========================================

def get_training_data():
    try:
        df = pd.read_excel('Supplementary data 1.xlsx')
        if 'TYPE' in df.columns:
            df['TYPE'] = df['TYPE'].map({0: 1, 1: 0})
            return df.drop(columns=['TYPE']), df['TYPE']
    except Exception as e:
        print(f"Data Load Error: {e}")
    return None, None

def train_system():
    X_raw, y = get_training_data()
    if X_raw is None: return False, 0, 0
    
    X = X_raw.select_dtypes(include=[np.number])
    X = X.loc[:, X.nunique() > 1]
    for col in X.columns: X[col].fillna(X[col].median(), inplace=True)
    
    scaler = MinMaxScaler()
    X_sc = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    rf_sel = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_sc, y)
    sel = SelectFromModel(rf_sel, threshold="median", prefit=True)
    cols = X_sc.columns[(sel.get_support())]
    X_final = X_sc[cols]
    
    X_tr, X_te, y_tr, y_te = train_test_split(X_final, y, test_size=0.2, random_state=42, stratify=y)
    
    stack = StackingClassifier(
        estimators=[
            ('k', KNeighborsClassifier(n_neighbors=3)),
            ('s', SVC(C=10, probability=True)),
            ('r', RandomForestClassifier(n_estimators=50))
        ],
        final_estimator=LogisticRegression()
    ).fit(X_tr, y_tr)
    
    bag = BaggingClassifier(estimator=SVC(C=10, probability=True), n_estimators=10).fit(X_tr, y_tr)
    
    joblib.dump(stack, 'best_stacking_model_d1.pkl')
    joblib.dump(bag, 'best_bagged_svm_d1.pkl')
    joblib.dump(scaler, 'minmax_scaler.pkl')
    joblib.dump(cols, 'selected_features_d1.pkl')
    
    return True, round(stack.score(X_te, y_te)*100, 2), round(bag.score(X_te, y_te)*100, 2)

# --- ROUTES ---

@app.route('/')
def index():
    return render_template("landing.html")

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email, pwd = request.form['email'], request.form['password']
        if email in users_db and users_db[email]['password'] == pwd:
            session['user_email'], session['user_name'], session['user_role'] = email, users_db[email]['name'], users_db[email]['role']
            flash("Authorization successful.", "success")
            return redirect(url_for('predict'))
        flash("Invalid identification provided.", "error")
    return render_template("login.html")

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        email = request.form['email']
        if email in users_db:
            flash("Registry already contains this email.", "error")
        else:
            users_db[email] = {"name": request.form['name'], "password": request.form['password'], "role": request.form['role']}
            flash("Profile created successfully.", "success")
            return redirect(url_for('login'))
    return render_template("register.html")

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/admin/users')
def admin_users():
    if session.get('user_role') != 'admin': return redirect('/')
    return render_template("users.html", users=users_db)

@app.route('/admin/delete/<email>', methods=['POST'])
def delete_user(email):
    if session.get('user_role') == 'admin' and email != session['user_email']:
        del users_db[email]
        flash("Record removed from system.", "success")
    return redirect(url_for('admin_users'))

@app.route('/train', methods=['GET', 'POST'])
def train():
    if session.get('user_role') != 'admin': return redirect('/')
    res = None
    if request.method == 'POST':
        success, s_acc, b_acc = train_system()
        if success:
            res = {"stack_acc": s_acc, "bag_acc": b_acc}
            flash("Pipeline execution complete.", "success")
        else:
            flash("Pipeline failed. Check source file.", "error")
    return render_template("train.html", results=res)

@app.route('/code')
def code():
    if not session.get('user_email'): return redirect(url_for('login'))
    return render_template("code.html")

@app.route('/history')
def history():
    if not session.get('user_email'): return redirect(url_for('login'))
    # Admins see all history, users see only theirs
    display_history = history_db if session['user_role'] == 'admin' else [h for h in history_db if h['user'] == session['user_email']]
    return render_template("history.html", history=display_history)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if not session.get('user_email'): 
        flash("Please login to access the diagnosis tool.", "error")
        return redirect(url_for('login'))
    output = []
    if request.method == 'POST':
        file = request.files['file']
        if file:
            filename = file.filename
            path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(path)
            try:
                sc = joblib.load('minmax_scaler.pkl')
                cols = joblib.load('selected_features_d1.pkl')
                stack = joblib.load('best_stacking_model_d1.pkl')
                bag = joblib.load('best_bagged_svm_d1.pkl')
                
                df_test = pd.read_csv(path)
                exp = sc.feature_names_in_
                X_clean = pd.DataFrame(index=range(len(df_test)), columns=exp)
                for c in exp:
                    X_clean[c] = df_test[c] if c in df_test.columns else 0
                X_clean = X_clean.apply(pd.to_numeric, errors='coerce').fillna(0)
                
                X_sc = pd.DataFrame(sc.transform(X_clean), columns=exp)
                X_fin = X_sc[cols]
                
                s_preds = stack.predict(X_fin)
                b_preds = bag.predict(X_fin)
                
                for i in range(len(s_preds)):
                    output.append({
                        "id": i + 1,
                        "stack": "Ovarian Cancer" if s_preds[i] == 1 else "Benign",
                        "bag": "Ovarian Cancer" if b_preds[i] == 1 else "Benign",
                        "is_cancer": s_preds[i] == 1
                    })
                
                # SAVE TO HISTORY
                history_db.append({
                    "user": session['user_email'],
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "filename": filename,
                    "results": output
                })
                
                flash("Diagnosis generated and saved to history.", "success")
            except Exception as e:
                flash(f"Engine Error: {e}. Run training first.", "error")
    return render_template("predict.html", results=output)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
