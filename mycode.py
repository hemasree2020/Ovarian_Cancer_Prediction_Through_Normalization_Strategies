import os
import zipfile

# ==========================================
# 1. FILE CONTENTS
# ==========================================

APP_PY = '''
import os
import sqlite3
import pandas as pd
import joblib
from flask import Flask, session, request, redirect, url_for, flash, render_template, send_from_directory
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

app = Flask(__name__)
app.secret_key = 'ovarian_cancer_secure_key_2026'

FEATURES = ['Age', 'ALB', 'ALP', 'AST', 'BASO#', 'BASO%', 'CA125', 'CREA', 'GLU.', 'HE4', 
            'IBIL', 'K', 'LYM#', 'LYM%', 'MCH', 'Menopause', 'Mg', 'MPV', 'Na', 'NEU', 
            'PCT', 'PDW', 'PLT', 'TBIL', 'TP']

DB_FILE = 'app.db'

def init_db():
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                role TEXT NOT NULL
            )
        """)
        c.execute('SELECT COUNT(*) FROM users')
        if c.fetchone()[0] == 0:
            c.execute('INSERT INTO users (username, password, role) VALUES (?, ?, ?)',
                      ('admin', generate_password_hash('admin'), 'admin'))
            c.execute('INSERT INTO users (username, password, role) VALUES (?, ?, ?)',
                      ('user', generate_password_hash('user'), 'user'))
        conn.commit()

init_db()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'error')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if session.get('role') != 'admin':
            flash('Admin access required.', 'error')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/', methods=['GET'])
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute('SELECT id, username, password, role FROM users WHERE username = ?', (username,))
            user = c.fetchone()
            if user and check_password_hash(user[2], password):
                session['user_id'] = user[0]
                session['username'] = user[1]
                session['role'] = user[3]
                flash('Successfully logged in!', 'success')
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid username or password.', 'error')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/admin/users', methods=['GET'])
@login_required
@admin_required
def manage_users():
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute('SELECT id, username, password, role FROM users')
        users = c.fetchall()
    return render_template('crud.html', users=users)

@app.route('/admin/users/add', methods=['POST'])
@login_required
@admin_required
def add_user():
    username = request.form['username']
    password = generate_password_hash(request.form['password'])
    role = request.form['role']
    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute('INSERT INTO users (username, password, role) VALUES (?, ?, ?)', (username, password, role))
            conn.commit()
        flash(f'User {username} added successfully.', 'success')
    except sqlite3.IntegrityError:
        flash('Username already exists.', 'error')
    return redirect(url_for('manage_users'))

@app.route('/admin/users/delete/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def delete_user(user_id):
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute('DELETE FROM users WHERE id = ? AND username != "admin"', (user_id,))
        conn.commit()
    flash('User deleted successfully.', 'success')
    return redirect(url_for('manage_users'))

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if request.method == 'POST':
        try:
            input_data = {}
            for feature in FEATURES:
                input_data[feature] = [float(request.form[feature])]
            df_input = pd.DataFrame(input_data)
            
            model_path = os.path.join('outputs', 'best_ovarian_cancer_model.joblib')
            scaler_path = os.path.join('outputs', 'best_scaler.joblib')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                model = joblib.load(model_path)
                scaler = joblib.load(scaler_path)
                scaled_input = scaler.transform(df_input)
                prediction = model.predict(scaled_input)[0]
                result = "Cancer (OC)" if prediction == 1 else "Benign (BOT)"
            else:
                flash("Warning: Actual model files not found in 'outputs/'. Showing simulated result.", "error")
                val = df_input['CA125'].values[0]
                result = "Cancer (OC)" if val > 35 else "Benign (BOT)"
                
            return render_template('predict.html', features=FEATURES, result=result)
        except Exception as e:
            flash(f"An error occurred during prediction: {str(e)}", "error")
            
    return render_template('predict.html', features=FEATURES)

@app.route('/analytics')
@login_required
def analytics():
    return render_template('analytics.html')

@app.route('/paper')
@login_required
def paper():
    return render_template('paper.html')

@app.route('/outputs/<path:filename>')
@login_required
def serve_outputs(filename):
    return send_from_directory('outputs', filename)

if __name__ == '__main__':
    os.makedirs('outputs', exist_ok=True)
    print("🚀 Starting OvaPredict AI Web Server...")
    print("🌐 Access the app at: http://127.0.0.1:5000")
    print("🔑 Default Logins -> Admin: admin/admin | User: user/user")
    app.run(debug=True)
'''

TRAIN_PY = '''
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    print(f"Loading data from {filepath}...")
    try:
        df = pd.read_csv(filepath) if filepath.endswith('.csv') else pd.read_excel(filepath)
    except FileNotFoundError:
        print(f"Error: File '{filepath}' not found.")
        return None, None
    
    if 'TYPE' in df.columns:
        df['TYPE'] = df['TYPE'].apply(lambda x: 1 if x == 0 else 0)
        y = df['TYPE']
        X = df.drop(columns=['TYPE'])
    else:
        return None, None

    if 'SUBJECT_ID' in X.columns:
        X = X.drop(columns=['SUBJECT_ID'])

    X = X.replace({r'[><\t]': ''}, regex=True)
    X = X.apply(pd.to_numeric, errors='coerce')
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    return X_imputed, y

def apply_feature_selection(X, y, k=25):
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    selected_mask = selector.get_support()
    selected_features = X.columns[selected_mask]
    print(f"Top features selected: {list(selected_features)}\n")
    return X_selected

def evaluate_models(X_train, X_test, y_train, y_test, scaler_name, output_dir="outputs"):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=1.5, random_state=42),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, weights='distance'),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=15, class_weight='balanced', random_state=42),
        "AdaBoost": AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, random_state=42),
        "SVM": SVC(C=10, gamma='scale', probability=True, random_state=42),
        "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=1000, random_state=42)
    }
    
    results = []
    trained_models = {}
    
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else [0]*len(y_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob) if hasattr(model, "predict_proba") else 0.0
        
        results.append({'Model': name, 'Scaler': scaler_name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1': f1, 'AUC': auc})
        if hasattr(model, "predict_proba"):
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves - {scaler_name}')
    plt.legend(loc="lower right")
    roc_filename = os.path.join(output_dir, f"ROC_Curves_{scaler_name.replace(' ', '_')}.png")
    plt.savefig(roc_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    return pd.DataFrame(results), trained_models

def main():
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Intelligently find the file
    files = [f for f in os.listdir('.') if f.startswith('Supplementary') and (f.endswith('.csv') or f.endswith('.xlsx'))]
    if not files:
        print("ERROR: Could not find Supplementary data file. Please place it in this folder.")
        return
    filepath = files[0]
    
    X, y = load_and_preprocess_data(filepath)
    if X is None: return
    X_selected = apply_feature_selection(X, y, k=25)
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42, stratify=y)

    minmax_scaler = MinMaxScaler()
    X_train_minmax = minmax_scaler.fit_transform(X_train)
    X_test_minmax = minmax_scaler.transform(X_test)
    
    standard_scaler = StandardScaler()
    X_train_zscore = standard_scaler.fit_transform(X_train)
    X_test_zscore = standard_scaler.transform(X_test)

    results_minmax, models_minmax = evaluate_models(X_train_minmax, X_test_minmax, y_train, y_test, "Min-Max Scaling", output_dir)
    results_zscore, models_zscore = evaluate_models(X_train_zscore, X_test_zscore, y_train, y_test, "Z-Score Normalization", output_dir)
    
    all_results = pd.concat([results_minmax, results_zscore], ignore_index=True)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=all_results, x='Model', y='Accuracy', hue='Scaler')
    plt.title('Model Accuracy Comparison')
    plt.xticks(rotation=45)
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "Accuracy_Comparison_BarChart.png"), dpi=300)
    plt.close()
    
    best_row = all_results.loc[all_results['Accuracy'].idxmax()]
    best_model_name = best_row['Model']
    best_scaler_name = best_row['Scaler']
    
    if best_scaler_name == "Min-Max Scaling":
        best_model = models_minmax[best_model_name]
        best_X_test = X_test_minmax
        joblib.dump(minmax_scaler, os.path.join(output_dir, "best_scaler.joblib"))
    else:
        best_model = models_zscore[best_model_name]
        best_X_test = X_test_zscore
        joblib.dump(standard_scaler, os.path.join(output_dir, "best_scaler.joblib"))
        
    y_pred_best = best_model.predict(best_X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Cancer"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix: {best_model_name}")
    plt.savefig(os.path.join(output_dir, "Best_Model_Confusion_Matrix.png"), dpi=300)
    plt.close()
    
    joblib.dump(best_model, os.path.join(output_dir, "best_ovarian_cancer_model.joblib"))
    print(f"Training Complete! Best Model: {best_model_name} with {best_row['Accuracy']:.4f} accuracy.")

if __name__ == "__main__":
    main()
'''

BASE_HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OvaPredict AI</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        body { background: linear-gradient(135deg, #0f172a 0%, #312e81 50%, #4c1d95 100%); min-height: 100vh; color: #f8fafc; }
        .glass { background: rgba(255, 255, 255, 0.05); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(255, 255, 255, 0.1); }
        .glass-input { background: rgba(0, 0, 0, 0.2); border: 1px solid rgba(255, 255, 255, 0.2); color: white; }
        .glass-input:focus { outline: none; border-color: #a855f7; box-shadow: 0 0 0 2px rgba(168, 85, 247, 0.2); }
    </style>
</head>
<body class="font-sans antialiased flex flex-col">
    {% if session.get('user_id') %}
    <nav class="glass sticky top-0 z-50 px-6 py-4 flex justify-between items-center shadow-lg">
        <div class="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-pink-400 to-violet-400 tracking-tight">
            <i class="fas fa-dna mr-2"></i>OvaPredict AI
        </div>
        <div class="space-x-4 flex items-center">
            <a href="/dashboard" class="hover:text-pink-400 transition"><i class="fas fa-chart-pie mr-1"></i> Dashboard</a>
            <a href="/predict" class="hover:text-pink-400 transition"><i class="fas fa-stethoscope mr-1"></i> Predict</a>
            <a href="/analytics" class="hover:text-pink-400 transition"><i class="fas fa-chart-line mr-1"></i> Analytics</a>
            <a href="/paper" class="hover:text-pink-400 transition"><i class="fas fa-book-open mr-1"></i> Base Paper</a>
            {% if session.get('role') == 'admin' %}
                <a href="/admin/users" class="hover:text-pink-400 transition text-yellow-300"><i class="fas fa-users-cog mr-1"></i> Users</a>
            {% endif %}
            <span class="border-l border-white/20 h-6 mx-2"></span>
            <span class="text-sm text-gray-300">Hi, {{ session.get('username') }}</span>
            <a href="/logout" class="bg-white/10 hover:bg-white/20 px-4 py-2 rounded-full transition text-sm">Logout</a>
        </div>
    </nav>
    {% endif %}
    
    <main class="flex-grow container mx-auto px-4 py-8">
        {% with messages = get_flashed_messages(with_categories=true) %}
          {% if messages %}
            {% for category, message in messages %}
              <div class="mb-6 px-4 py-3 rounded-lg glass {% if category == 'error' %}border-red-500/50 text-red-200{% else %}border-green-500/50 text-green-200{% endif %}">
                  {{ message }}
              </div>
            {% endfor %}
          {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </main>
    
    <footer class="glass py-4 text-center text-sm text-gray-400 mt-auto">
        &copy; 2026 OvaPredict AI. Based on PLCO Dataset Research.
    </footer>
</body>
</html>
'''

LOGIN_HTML = '''
{% extends 'base.html' %}
{% block content %}
<div class="flex items-center justify-center min-h-[80vh]">
    <div class="glass p-10 rounded-2xl w-full max-w-md shadow-2xl relative overflow-hidden">
        <div class="absolute -top-20 -right-20 w-40 h-40 bg-pink-500 rounded-full mix-blend-multiply filter blur-2xl opacity-50"></div>
        <div class="absolute -bottom-20 -left-20 w-40 h-40 bg-violet-500 rounded-full mix-blend-multiply filter blur-2xl opacity-50"></div>
        
        <div class="relative z-10">
            <div class="text-center mb-8">
                <i class="fas fa-dna text-5xl text-pink-400 mb-3"></i>
                <h1 class="text-3xl font-bold">Welcome Back</h1>
                <p class="text-gray-300 mt-2">Sign in to access OvaPredict AI</p>
            </div>
            <form action="/login" method="POST" class="space-y-6">
                <div>
                    <label class="block text-sm font-medium mb-2 text-gray-200">Username</label>
                    <input type="text" name="username" class="glass-input w-full px-4 py-3 rounded-xl" required>
                </div>
                <div>
                    <label class="block text-sm font-medium mb-2 text-gray-200">Password</label>
                    <input type="password" name="password" class="glass-input w-full px-4 py-3 rounded-xl" required>
                </div>
                <button type="submit" class="w-full bg-gradient-to-r from-pink-500 to-violet-600 hover:from-pink-400 hover:to-violet-500 text-white font-bold py-3 px-4 rounded-xl shadow-lg transform hover:-translate-y-0.5 transition duration-200">
                    Sign In <i class="fas fa-arrow-right ml-2"></i>
                </button>
            </form>
            <div class="mt-6 text-center text-sm text-gray-400">
                <p>Admin: admin/admin | User: user/user</p>
            </div>
        </div>
    </div>
</div>
{% endblock %}
'''

DASHBOARD_HTML = '''
{% extends 'base.html' %}
{% block content %}
<div class="mb-8">
    <h1 class="text-4xl font-bold mb-2">Welcome to the Dashboard</h1>
    <p class="text-gray-300">Your central hub for ML-based Ovarian Cancer diagnostics.</p>
</div>

<div class="grid grid-cols-1 md:grid-cols-3 gap-6">
    <a href="/predict" class="glass p-8 rounded-2xl hover:bg-white/10 transition group cursor-pointer">
        <div class="bg-gradient-to-br from-blue-400 to-blue-600 w-16 h-16 rounded-full flex items-center justify-center mb-6 group-hover:scale-110 transition">
            <i class="fas fa-stethoscope text-2xl text-white"></i>
        </div>
        <h2 class="text-2xl font-semibold mb-2">Run Prediction</h2>
        <p class="text-gray-400">Input patient biomarkers and clinical data to evaluate cancer probability using our trained ML model.</p>
    </a>
    <a href="/analytics" class="glass p-8 rounded-2xl hover:bg-white/10 transition group cursor-pointer">
        <div class="bg-gradient-to-br from-pink-400 to-pink-600 w-16 h-16 rounded-full flex items-center justify-center mb-6 group-hover:scale-110 transition">
            <i class="fas fa-chart-bar text-2xl text-white"></i>
        </div>
        <h2 class="text-2xl font-semibold mb-2">Model Analytics</h2>
        <p class="text-gray-400">View real-time confusion matrices, ROC curves, and performance metrics.</p>
    </a>
    <a href="/paper" class="glass p-8 rounded-2xl hover:bg-white/10 transition group cursor-pointer">
        <div class="bg-gradient-to-br from-violet-400 to-violet-600 w-16 h-16 rounded-full flex items-center justify-center mb-6 group-hover:scale-110 transition">
            <i class="fas fa-file-alt text-2xl text-white"></i>
        </div>
        <h2 class="text-2xl font-semibold mb-2">Base Paper Info</h2>
        <p class="text-gray-400">Explore the research foundation and methodology.</p>
    </a>
</div>
{% endblock %}
'''

CRUD_HTML = '''
{% extends 'base.html' %}
{% block content %}
<h1 class="text-3xl font-bold mb-6"><i class="fas fa-users-cog mr-2"></i> User Management</h1>
<div class="grid grid-cols-1 lg:grid-cols-3 gap-8">
    <div class="glass p-6 rounded-2xl h-fit">
        <h2 class="text-xl font-semibold mb-4 border-b border-white/10 pb-2">Add New User</h2>
        <form action="/admin/users/add" method="POST" class="space-y-4">
            <div>
                <label class="block text-sm text-gray-300 mb-1">Username</label>
                <input type="text" name="username" class="glass-input w-full px-3 py-2 rounded-lg" required>
            </div>
            <div>
                <label class="block text-sm text-gray-300 mb-1">Password</label>
                <input type="password" name="password" class="glass-input w-full px-3 py-2 rounded-lg" required>
            </div>
            <div>
                <label class="block text-sm text-gray-300 mb-1">Role</label>
                <select name="role" class="glass-input w-full px-3 py-2 rounded-lg [&>option]:text-black" required>
                    <option value="user">User</option>
                    <option value="admin">Admin</option>
                </select>
            </div>
            <button type="submit" class="w-full bg-violet-600 hover:bg-violet-500 py-2 rounded-lg font-semibold transition mt-4">
                Create User
            </button>
        </form>
    </div>
    <div class="lg:col-span-2 glass p-6 rounded-2xl overflow-x-auto">
        <table class="w-full text-left border-collapse">
            <thead>
                <tr class="border-b border-white/20">
                    <th class="py-3 px-4">ID</th>
                    <th class="py-3 px-4">Username</th>
                    <th class="py-3 px-4">Role</th>
                    <th class="py-3 px-4 text-right">Actions</th>
                </tr>
            </thead>
            <tbody>
                {% for user in users %}
                <tr class="border-b border-white/5 hover:bg-white/5 transition">
                    <td class="py-3 px-4">{{ user[0] }}</td>
                    <td class="py-3 px-4 font-semibold">{{ user[1] }}</td>
                    <td class="py-3 px-4">
                        <span class="px-2 py-1 rounded text-xs font-bold {% if user[3] == 'admin' %}bg-pink-500/20 text-pink-300{% else %}bg-blue-500/20 text-blue-300{% endif %}">
                            {{ user[3]|upper }}
                        </span>
                    </td>
                    <td class="py-3 px-4 text-right">
                        {% if user[1] != 'admin' %}
                        <form action="/admin/users/delete/{{ user[0] }}" method="POST" class="inline">
                            <button type="submit" class="text-red-400 hover:text-red-300 bg-red-400/10 hover:bg-red-400/20 px-3 py-1 rounded transition" onclick="return confirm('Are you sure?')">
                                <i class="fas fa-trash"></i> Delete
                            </button>
                        </form>
                        {% else %}
                        <span class="text-gray-500 italic text-sm">Protected</span>
                        {% endif %}
                    </td>
                </tr>
                {% endfor %}
            </tbody>
        </table>
    </div>
</div>
{% endblock %}
'''

PREDICT_HTML = '''
{% extends 'base.html' %}
{% block content %}
<div class="max-w-6xl mx-auto">
    <div class="mb-6 flex justify-between items-end">
        <div>
            <h1 class="text-3xl font-bold mb-2"><i class="fas fa-microscope mr-2"></i> Clinical Prediction</h1>
            <p class="text-gray-300">Enter patient biomarker data to run analysis.</p>
        </div>
        <button type="button" onclick="fillMockData()" class="glass px-4 py-2 rounded-lg hover:bg-white/10 text-sm transition text-violet-300">
            <i class="fas fa-magic mr-1"></i> Fill Sample Data
        </button>
    </div>
    
    <form action="/predict" method="POST" class="glass p-8 rounded-2xl relative overflow-hidden">
        <div class="absolute top-0 right-0 w-64 h-64 bg-pink-600/20 rounded-full blur-3xl -mr-10 -mt-10"></div>
        <div class="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-4 relative z-10">
            {% for feature in features %}
            <div>
                <label class="block text-xs font-semibold text-gray-300 mb-1 uppercase tracking-wider">{{ feature }}</label>
                <input type="number" step="any" name="{{ feature }}" id="input_{{ feature }}" class="glass-input w-full px-3 py-2 rounded-lg text-sm" required placeholder="0.0">
            </div>
            {% endfor %}
        </div>
        <div class="mt-8 flex justify-end relative z-10">
            <button type="submit" class="bg-gradient-to-r from-pink-500 to-violet-600 hover:from-pink-400 hover:to-violet-500 text-white font-bold py-3 px-8 rounded-xl shadow-lg transition duration-200 text-lg">
                <i class="fas fa-brain mr-2"></i> Run AI Analysis
            </button>
        </div>
    </form>
    
    {% if result is defined %}
    <div class="mt-8 glass p-8 rounded-2xl text-center animate-pulse-once border-2 {% if result == 'Cancer (OC)' %}border-red-500/50 bg-red-900/20{% else %}border-green-500/50 bg-green-900/20{% endif %}">
        <h2 class="text-2xl text-gray-300 mb-2">Prediction Result:</h2>
        <div class="text-5xl font-black {% if result == 'Cancer (OC)' %}text-red-400{% else %}text-green-400{% endif %}">{{ result }}</div>
    </div>
    {% endif %}
</div>

<script>
    function fillMockData() {
        const mock = {'Age': 55, 'ALB': 42.1, 'ALP': 65, 'AST': 22, 'BASO#': 0.02, 'BASO%': 0.4, 'CA125': 45.3, 'CREA': 68, 'GLU.': 5.2, 'HE4': 80.5, 'IBIL': 4.1, 'K': 4.2, 'LYM#': 1.8, 'LYM%': 30.5, 'MCH': 29.5, 'Menopause': 1, 'Mg': 0.85, 'MPV': 10.2, 'Na': 140, 'NEU': 65.2, 'PCT': 0.25, 'PDW': 12.1, 'PLT': 250, 'TBIL': 12.5, 'TP': 72.4};
        for (const [key, value] of Object.entries(mock)) {
            let el = document.getElementById('input_' + key);
            if(el) el.value = value;
        }
    }
</script>
<style>@keyframes pulse-once { 0% { transform: scale(0.98); opacity: 0.8; } 100% { transform: scale(1); opacity: 1; } } .animate-pulse-once { animation: pulse-once 0.5s ease-out forwards; }</style>
{% endblock %}
'''

ANALYTICS_HTML = '''
{% extends 'base.html' %}
{% block content %}
<div class="mb-8">
    <h1 class="text-3xl font-bold mb-2"><i class="fas fa-chart-area mr-2"></i> Model Analytics</h1>
    <p class="text-gray-300">Visual performance metrics extracted directly from the ML training phase.</p>
</div>
<div class="grid grid-cols-1 md:grid-cols-2 gap-8">
    <div class="glass p-4 rounded-xl flex flex-col items-center">
        <h3 class="font-semibold text-lg mb-4 text-pink-300">Accuracy Comparison</h3>
        <div class="bg-white/90 p-2 rounded-lg w-full max-w-lg">
            <img src="/outputs/Accuracy_Comparison_BarChart.png" alt="Accuracy Chart" class="w-full h-auto rounded" onerror="this.src='https://via.placeholder.com/800x400?text=Run+train.py+First'">
        </div>
    </div>
    <div class="glass p-4 rounded-xl flex flex-col items-center">
        <h3 class="font-semibold text-lg mb-4 text-violet-300">Confusion Matrix</h3>
        <div class="bg-white/90 p-2 rounded-lg w-full max-w-md">
            <img src="/outputs/Best_Model_Confusion_Matrix.png" alt="Confusion Matrix" class="w-full h-auto rounded" onerror="this.src='https://via.placeholder.com/600x600?text=Run+train.py+First'">
        </div>
    </div>
    <div class="glass p-4 rounded-xl flex flex-col items-center">
        <h3 class="font-semibold text-lg mb-4 text-blue-300">ROC Curves (Min-Max)</h3>
        <div class="bg-white/90 p-2 rounded-lg w-full max-w-md">
            <img src="/outputs/ROC_Curves_Min-Max_Scaling.png" alt="ROC Min-Max" class="w-full h-auto rounded" onerror="this.src='https://via.placeholder.com/600x600?text=Run+train.py+First'">
        </div>
    </div>
    <div class="glass p-4 rounded-xl flex flex-col items-center">
        <h3 class="font-semibold text-lg mb-4 text-green-300">ROC Curves (Z-Score)</h3>
        <div class="bg-white/90 p-2 rounded-lg w-full max-w-md">
            <img src="/outputs/ROC_Curves_Z-Score_Normalization.png" alt="ROC Z-Score" class="w-full h-auto rounded" onerror="this.src='https://via.placeholder.com/600x600?text=Run+train.py+First'">
        </div>
    </div>
</div>
{% endblock %}
'''

PAPER_HTML = '''
{% extends 'base.html' %}
{% block content %}
<div class="max-w-4xl mx-auto glass p-10 rounded-2xl relative">
    <div class="absolute top-0 right-0 p-6 opacity-20">
        <i class="fas fa-quote-right text-8xl"></i>
    </div>
    <h1 class="text-4xl font-bold mb-4 leading-tight bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-violet-400">
        Optimizing Machine Learning-Based Ovarian Cancer Prediction Through Normalization Strategies
    </h1>
    <div class="flex flex-wrap gap-2 mb-8">
        <span class="px-3 py-1 glass rounded-full text-xs text-pink-300 font-semibold">IEEE Access (2025)</span>
        <span class="px-3 py-1 glass rounded-full text-xs text-blue-300 font-semibold">Dataset: PLCO Trial</span>
    </div>
    <div class="space-y-6 text-gray-300 leading-relaxed">
        <section>
            <h3 class="text-xl font-bold text-white mb-2 border-b border-white/20 pb-2">Abstract Summary</h3>
            <p>Ovarian cancer is one of the most challenging cancers to detect early, often leading to poor survival rates. This study explores supervised and unsupervised machine learning and deep learning approaches to improve predictive performance.</p>
        </section>
        <section>
            <h3 class="text-xl font-bold text-white mb-2 border-b border-white/20 pb-2">Methodology</h3>
            <p>The research emphasizes careful data preprocessing and feature selection, comparing Min-Max Scaling and Z-Score Normalization.</p>
        </section>
    </div>
</div>
{% endblock %}
'''

# ==========================================
# 2. BUILD PROJECT & ZIP FILE
# ==========================================

PROJECT_STRUCTURE = {
    'app.py': APP_PY,
    'train.py': TRAIN_PY,
    'templates/base.html': BASE_HTML,
    'templates/login.html': LOGIN_HTML,
    'templates/dashboard.html': DASHBOARD_HTML,
    'templates/crud.html': CRUD_HTML,
    'templates/predict.html': PREDICT_HTML,
    'templates/analytics.html': ANALYTICS_HTML,
    'templates/paper.html': PAPER_HTML
}

def main():
    print("Building Project Files...")
    
    # Write files to disk
    for filepath, content in PROJECT_STRUCTURE.items():
        # Ensure directories exist
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
            
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content.strip() + '\n')
        print(f"Created {filepath}")

    print("\nCompressing into Ovarian_Cancer_Project.zip...")
    # Create the zip file
    with zipfile.ZipFile('Ovarian_Cancer_Project.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
        for filepath in PROJECT_STRUCTURE.keys():
            zipf.write(filepath)
            
        # Add an empty outputs directory to the zip so it extracts nicely
        zipinfo = zipfile.ZipInfo('outputs/')
        zipf.writestr(zipinfo, '')
        
    print("\n✅ Success! All files generated.")
    print("You can now find 'Ovarian_Cancer_Project.zip' in your folder.")
    print("\nTo run the project:")
    print("1. Ensure your dataset ('Supplementary data 4.xlsx') is in the folder.")
    print("2. Run: python train.py")
    print("3. Run: python app.py")

if __name__ == "__main__":
    main()
