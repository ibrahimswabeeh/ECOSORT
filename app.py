"""
EcoSort AI - Flask backend
  * Model   : MobileNetV2 exported to TFLite (small and fast, no full TensorFlow needed)
  * Database: PostgreSQL when DATABASE_URL is set (accounts survive restarts and work
              on every device), otherwise a local SQLite file for development.
  * Every error that the browser can see is returned as JSON, never as an empty reply.
"""

import os, json, io, traceback, sqlite3, datetime, threading, re
from functools import wraps

import numpy as np
from flask import Flask, request, jsonify, render_template, redirect, url_for, session, g
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException
from werkzeug.security import generate_password_hash, check_password_hash

# The small LiteRT runtime is used on the server. If it is not installed (for example
# on your own PC, where you have full TensorFlow) fall back to TensorFlow's interpreter.
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:                                            # pragma: no cover
    from tensorflow.lite.python.interpreter import Interpreter

app = Flask(__name__)

# ── Config ───────────────────────────────────────────────────────────────────
IS_PROD     = bool(os.environ.get('RENDER'))
MAX_MB      = 10
MODEL_PATH  = 'ecosort_model.tflite'
LABELS_PATH = 'class_names.json'
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, 'ecosort.db')
DATABASE_URL = os.environ.get('DATABASE_URL', '').strip()
USE_PG      = bool(DATABASE_URL)

app.secret_key = os.environ.get('SECRET_KEY', 'ecosort-dev-secret-key-change-in-production')
if IS_PROD and app.secret_key.startswith('ecosort-dev'):
    raise RuntimeError('Set a real SECRET_KEY environment variable in production')

app.config.update(
    MAX_CONTENT_LENGTH=(MAX_MB + 1) * 1024 * 1024,        # reject huge uploads early
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',                        # works on Android Chrome
    SESSION_COOKIE_SECURE=IS_PROD,                        # https only in production
    PERMANENT_SESSION_LIFETIME=datetime.timedelta(days=30),
)
CORS(app)
Image.MAX_IMAGE_PIXELS = 60_000_000                       # refuse decompression bombs

if USE_PG:
    import psycopg2, psycopg2.extras
    INTEGRITY_ERRORS = (sqlite3.IntegrityError, psycopg2.IntegrityError)
else:
    INTEGRITY_ERRORS = (sqlite3.IntegrityError,)

# ── Database ─────────────────────────────────────────────────────────────────
def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        if USE_PG:
            db = psycopg2.connect(DATABASE_URL, connect_timeout=15,
                                  cursor_factory=psycopg2.extras.RealDictCursor)
        else:
            db = sqlite3.connect(DB_PATH)
            db.row_factory = sqlite3.Row
        g._database = db
    return db

@app.teardown_appcontext
def close_db(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        try:
            if USE_PG and exception is not None:
                db.rollback()
            db.close()
        except Exception:
            pass

def db_run(sql, params=()):
    """Run one statement. Write SQL with ? placeholders; they are converted for Postgres."""
    db = get_db()
    if USE_PG:
        cur = db.cursor()
        cur.execute(sql.replace('?', '%s'), params)
        return cur
    return db.execute(sql, params)

def db_one(sql, params=()):
    row = db_run(sql, params).fetchone()
    return dict(row) if row else None

def db_all(sql, params=()):
    return [dict(r) for r in db_run(sql, params).fetchall()]

_SCHEMA = {
    'sqlite': [
        """CREATE TABLE IF NOT EXISTS users (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL,
               password_hash TEXT NOT NULL, full_name TEXT,
               created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, last_login TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS predictions (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               user_id INTEGER NOT NULL, image_name TEXT, predicted_class TEXT,
               confidence REAL, disposal_type TEXT,
               created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
               FOREIGN KEY (user_id) REFERENCES users(id))""",
        "CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id)",
    ],
    'pg': [
        """CREATE TABLE IF NOT EXISTS users (
               id SERIAL PRIMARY KEY,
               username TEXT UNIQUE NOT NULL, email TEXT UNIQUE NOT NULL,
               password_hash TEXT NOT NULL, full_name TEXT,
               created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, last_login TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS predictions (
               id SERIAL PRIMARY KEY,
               user_id INTEGER NOT NULL REFERENCES users(id), image_name TEXT,
               predicted_class TEXT, confidence REAL, disposal_type TEXT,
               created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
        "CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id)",
    ],
}

_db_ready = False
_db_lock = threading.Lock()

def ensure_db():
    """Create the tables once. Retried on the next request if the database was unreachable."""
    global _db_ready
    if _db_ready:
        return
    with _db_lock:
        if _db_ready:
            return
        for stmt in _SCHEMA['pg' if USE_PG else 'sqlite']:
            db_run(stmt)
        get_db().commit()
        _db_ready = True
        print('[DB] Ready (%s)' % ('postgres' if USE_PG else DB_PATH), flush=True)

@app.before_request
def _before():
    if request.endpoint != 'static':
        ensure_db()

# ── Auth helpers ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            if request.is_json or request.path.startswith(('/predict', '/api/')):
                return jsonify({'success': False, 'error': 'Authentication required', 'redirect': '/login'}), 401
            return redirect(url_for('login_page', next=request.path))
        return f(*args, **kwargs)
    return decorated

def get_current_user():
    if 'user_id' not in session:
        return None
    return db_one('SELECT * FROM users WHERE id = ?', (session['user_id'],))

# ── Model (TFLite) ───────────────────────────────────────────────────────────
_model = None            # (interpreter, input_index, output_index, img_size)
_class_names = None
_load_error = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()      # an Interpreter must not be used by two threads at once

def get_model():
    global _model, _class_names, _load_error
    if _model is not None:
        return _model, _class_names, None
    with _load_lock:
        if _model is not None:
            return _model, _class_names, None
        try:
            interp = Interpreter(model_path=os.path.join(BASE_DIR, MODEL_PATH), num_threads=2)
            interp.allocate_tensors()
            i = interp.get_input_details()[0]
            o = interp.get_output_details()[0]
            with open(os.path.join(BASE_DIR, LABELS_PATH)) as f:
                names = json.load(f)
            if int(o['shape'][-1]) != len(names):
                raise ValueError('Model has %d outputs but class_names.json has %d names'
                                 % (o['shape'][-1], len(names)))
            _model = (interp, i['index'], o['index'], int(i['shape'][1]))
            _class_names = names
            _load_error = None
            return _model, _class_names, None
        except Exception:
            _load_error = traceback.format_exc()
            app.logger.error('Model failed to load:\n%s', _load_error)
            return None, None, _load_error

def run_model(arr):
    interp, in_idx, out_idx, _ = _model
    with _infer_lock:
        interp.set_tensor(in_idx, arr)
        interp.invoke()
        return interp.get_tensor(out_idx)[0].copy()

# ── Disposal metadata ────────────────────────────────────────────────────────
WASTE_META = {
    'aerosol_cans':               ('Recyclable',    'metal',    'Empty completely. Do NOT puncture. Metal recycling bin.'),
    'aluminum_food_cans':         ('Recyclable',    'metal',    'Rinse and crush. Metal recycling bin.'),
    'aluminum_soda_cans':         ('Recyclable',    'metal',    'Rinse and crush. Aluminum recycling bin.'),
    'cardboard_boxes':            ('Recyclable',    'paper',    'Flatten, remove tape. Cardboard bin.'),
    'cardboard_packaging':        ('Recyclable',    'paper',    'Flatten, remove plastic. Cardboard recycling.'),
    'clothing':                   ('Donate/Textile','textile',  'Donate if wearable, else textile drop-off.'),
    'coffee_grounds':             ('Compostable',   'organic',  'Add to compost bin.'),
    'disposable_plastic_cutlery': ('General Waste', 'plastic',  'Usually not recyclable. General waste.'),
    'eggshells':                  ('Compostable',   'organic',  'Crush and add to compost.'),
    'food_waste':                 ('Compostable',   'organic',  'Food/organic waste bin or compost.'),
    'glass_beverage_bottles':     ('Recyclable',    'glass',    'Rinse, remove caps. Glass bin.'),
    'glass_cosmetic_containers':  ('Recyclable',    'glass',    'Rinse, remove pumps. Glass bin.'),
    'glass_food_jars':            ('Recyclable',    'glass',    'Remove lid, rinse. Glass bin.'),
    'magazines':                  ('Recyclable',    'paper',    'Remove plastic covers. Paper bin.'),
    'newspaper':                  ('Recyclable',    'paper',    'Keep dry. Paper bin.'),
    'office_paper':               ('Recyclable',    'paper',    'Shred if sensitive. Paper bin.'),
    'paper_cups':                 ('General Waste', 'paper',    'Plastic-lined — usually general waste.'),
    'plastic_cup_lids':           ('General Waste', 'plastic',  'Hard to recycle. General waste.'),
    'plastic_detergent_bottles':  ('Recyclable',    'plastic',  'Rinse, replace cap. HDPE #2 bin.'),
    'plastic_food_containers':    ('Recyclable',    'plastic',  'Rinse. Most #1 and #2 recyclable.'),
    'plastic_shopping_bags':      ('Soft Plastic',  'plastic',  'Return to supermarket drop-off.'),
    'plastic_soda_bottles':       ('Recyclable',    'plastic',  'Empty, rinse, replace cap. PET #1.'),
    'plastic_straws':             ('General Waste', 'plastic',  'Too small. General waste bin.'),
    'plastic_trash_bags':         ('General Waste', 'plastic',  'Soft plastic — supermarket drop-off.'),
    'plastic_water_bottles':      ('Recyclable',    'plastic',  'Rinse, crush, replace cap. PET #1.'),
    'shoes':                      ('Donate/Textile','textile',  'Donate if wearable. Textile recycling.'),
    'steel_food_cans':            ('Recyclable',    'metal',    'Rinse, leave lid in. Metal bin.'),
    'styrofoam_cups':             ('General Waste', 'styrofoam','EPS foam rarely recyclable.'),
    'styrofoam_food_containers':  ('General Waste', 'styrofoam','Not widely recyclable.'),
    'tea_bags':                   ('Compostable',   'organic',  'Compostable. Add to food waste bin.'),
}
CAT_COLOR = {
    'metal':'#4ade80','paper':'#a3e635','organic':'#86efac',
    'glass':'#38bdf8','plastic':'#fbbf24','textile':'#c084fc','styrofoam':'#f87171',
}


def preprocess(image_bytes, size):
    img = Image.open(io.BytesIO(image_bytes))
    try:
        img.draft('RGB', (size * 4, size * 4))        # JPEG: decode a smaller copy, saves memory
    except Exception:
        pass
    img = ImageOps.exif_transpose(img)                # phone photos are often stored rotated
    img = img.convert('RGB').resize((size, size), Image.BILINEAR)
    # NOTE: raw 0-255 pixels. The model rescales them itself (Rescaling layer inside).
    return np.expand_dims(np.array(img, dtype=np.float32), 0)

# ═══════════════════════════════════════════════════════════════════════════════
#  ERRORS - always JSON for the API, so the browser never gets an empty reply
# ═══════════════════════════════════════════════════════════════════════════════
def _wants_json():
    return request.path.startswith(('/api/', '/predict', '/health', '/classes'))

@app.errorhandler(HTTPException)
def handle_http(e):
    if _wants_json():
        msg = 'The photo is larger than %d MB.' % MAX_MB if e.code == 413 else (e.description or e.name)
        return jsonify({'success': False, 'error': msg}), e.code
    return e

@app.errorhandler(Exception)
def handle_unexpected(e):
    app.logger.error('Unhandled error on %s:\n%s', request.path, traceback.format_exc())
    if _wants_json():
        return jsonify({'success': False, 'error': 'Something went wrong on the server. Please try again.'}), 500
    return 'Something went wrong on the server. Please try again.', 500

# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════════════
@app.route('/')
def index():
    return render_template('index.html', user=get_current_user())

# ── Auth pages ───────────────────────────────────────────────────────────────
@app.route('/login')
def login_page():
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('login.html')

@app.route('/register')
def register_page():
    if 'user_id' in session:
        return redirect(url_for('index'))
    return render_template('register.html')

def _start_session(user_id, username):
    session.clear()
    session['user_id'] = user_id
    session['username'] = username
    session.permanent = True                          # stay signed in on the phone for 30 days

@app.route('/api/auth/register', methods=['POST'])
def api_register():
    data = request.get_json(silent=True) or {}
    username  = (data.get('username') or '').strip().lower()
    email     = (data.get('email') or '').strip().lower()
    password  = data.get('password') or ''
    full_name = (data.get('full_name') or '').strip()[:100]

    errors = {}
    if len(username) < 3 or len(username) > 30:
        errors['username'] = 'Username must be 3 to 30 characters'
    elif not (username.isalnum() and username.isascii()):
        errors['username'] = 'Username can only use letters and numbers'
    if not re.match(r'^[^@\s]+@[^@\s]+\.[^@\s]+$', email) or len(email) > 254:
        errors['email'] = 'Enter a valid email address'
    if len(password) < 6:
        errors['password'] = 'Password must be at least 6 characters'
    elif len(password) > 128:
        errors['password'] = 'Password is too long'
    if errors:
        return jsonify({'success': False, 'errors': errors}), 400

    if db_one('SELECT id FROM users WHERE username = ? OR email = ?', (username, email)):
        return jsonify({'success': False, 'errors': {'general': 'Username or email already exists'}}), 409

    pw_hash = generate_password_hash(password, method='pbkdf2:sha256', salt_length=16)
    try:
        if USE_PG:
            cur = db_run('INSERT INTO users (username, email, password_hash, full_name) '
                         'VALUES (?, ?, ?, ?) RETURNING id', (username, email, pw_hash, full_name))
            new_id = cur.fetchone()['id']
        else:
            cur = db_run('INSERT INTO users (username, email, password_hash, full_name) '
                         'VALUES (?, ?, ?, ?)', (username, email, pw_hash, full_name))
            new_id = cur.lastrowid
        get_db().commit()
    except INTEGRITY_ERRORS:
        get_db().rollback()
        return jsonify({'success': False, 'errors': {'general': 'Username or email already exists'}}), 409

    _start_session(new_id, username)
    return jsonify({'success': True, 'user': {'id': new_id, 'username': username, 'email': email}}), 201

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    data = request.get_json(silent=True) or {}
    identifier = (data.get('identifier') or '').strip().lower()
    password = data.get('password') or ''
    if not identifier or not password:
        return jsonify({'success': False, 'errors': {'general': 'Username/email and password required'}}), 400

    user = db_one('SELECT * FROM users WHERE username = ? OR email = ?', (identifier, identifier))
    if not user or not check_password_hash(user['password_hash'], password):
        return jsonify({'success': False, 'errors': {'general': 'Invalid credentials'}}), 401

    db_run('UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE id = ?', (user['id'],))
    get_db().commit()
    _start_session(user['id'], user['username'])
    return jsonify({'success': True, 'user': {'id': user['id'], 'username': user['username'],
                                              'email': user['email']}}), 200

@app.route('/api/auth/logout', methods=['POST'])
def api_logout():
    session.clear()
    return jsonify({'success': True}), 200

@app.route('/api/auth/me')
def api_me():
    user = get_current_user()
    if not user:
        session.clear()          # cookie points at an account that no longer exists
        return jsonify({'authenticated': False}), 200
    return jsonify({'authenticated': True,
                    'user': {'id': user['id'], 'username': user['username'],
                             'email': user['email'], 'full_name': user['full_name']}}), 200

# ── Predict (sign-in required) ───────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
@login_required
def predict():
    model, class_names, load_err = get_model()
    if load_err:
        return jsonify({'success': False, 'error': 'The model could not be loaded on the server.'}), 500

    f = request.files.get('file')
    if f is None:
        return jsonify({'success': False, 'error': 'No photo was received.'}), 400
    raw = f.read()
    if not raw:
        return jsonify({'success': False, 'error': 'The photo was empty. Try choosing it again.'}), 400
    if len(raw) > MAX_MB * 1024 * 1024:
        return jsonify({'success': False, 'error': 'The photo is larger than %d MB.' % MAX_MB}), 413

    try:
        arr = preprocess(raw, model[3])
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify({'success': False, 'error': 'That file could not be read as a photo.'}), 400

    preds = run_model(arr)
    top5_idx = np.argsort(preds)[::-1][:5]
    best_cls = class_names[int(top5_idx[0])]
    best_conf = float(preds[top5_idx[0]])
    meta = WASTE_META.get(best_cls, ('General Waste', 'other', 'Check local guidelines.'))

    top5 = [{'class': class_names[int(i)],
             'label': class_names[int(i)].replace('_', ' ').title(),
             'confidence': round(float(preds[i]) * 100, 2)} for i in top5_idx]

    # Saving history must never stop the person from getting their answer.
    try:
        db_run('INSERT INTO predictions (user_id, image_name, predicted_class, confidence, disposal_type) '
               'VALUES (?, ?, ?, ?, ?)',
               (session['user_id'], (f.filename or '')[:200], best_cls, round(best_conf * 100, 2), meta[0]))
        get_db().commit()
    except Exception:
        app.logger.error('Could not save prediction:\n%s', traceback.format_exc())
        try:
            get_db().rollback()
        except Exception:
            pass

    return jsonify({
        'success': True,
        'top5': top5,
        'best': {
            'class': best_cls,
            'label': best_cls.replace('_', ' ').title(),
            'confidence': round(best_conf * 100, 2),
            'disposal': meta[0],
            'category': meta[1],
            'tip': meta[2],
            'color': CAT_COLOR.get(meta[1], '#888'),
        },
        'model_info': {'name': 'MobileNetV2', 'classes': len(class_names), 'accuracy': '81.07%'},
    }), 200

# ── Other routes ─────────────────────────────────────────────────────────────
@app.route('/health')
def health():
    model, classes, err = get_model()
    if err:
        return jsonify({'status': 'error', 'error': 'model failed to load'}), 500
    try:
        db_run('SELECT 1')
    except Exception:
        app.logger.error('Health check DB error:\n%s', traceback.format_exc())
        return jsonify({'status': 'error', 'error': 'database not reachable'}), 500
    return jsonify({'status': 'ok', 'model': 'MobileNetV2 (TFLite)', 'classes': len(classes),
                    'accuracy': '81.07%', 'database': 'postgres' if USE_PG else 'sqlite'})

@app.route('/classes')
def get_classes():
    _, class_names, err = get_model()
    if err:
        return jsonify({'error': 'model failed to load'}), 500
    return jsonify({'classes': [
        {'class': n, 'label': n.replace('_', ' ').title(),
         'disposal': WASTE_META.get(n, ('', '', ''))[0],
         'category': WASTE_META.get(n, ('', 'other', ''))[1],
         'tip': WASTE_META.get(n, ('', '', ''))[2],
         'color': CAT_COLOR.get(WASTE_META.get(n, ('', 'other', ''))[1], '#888')}
        for n in class_names], 'total': len(class_names)})

@app.route('/api/history')
@login_required
def get_history():
    rows = db_all('SELECT * FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT 50',
                  (session['user_id'],))
    return jsonify({'success': True, 'history': rows})

if __name__ == '__main__':
    # Local development only. In production gunicorn runs the app and never reaches here.
    # Debug mode is OFF unless you explicitly ask for it:  set FLASK_DEBUG=1
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1', host='127.0.0.1', port=5000)
