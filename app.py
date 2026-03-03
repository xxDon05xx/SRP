import os
import numpy as np
import tensorflow as tf
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, request, render_template, jsonify, session, redirect, url_for, flash
from supabase import create_client, Client
from PIL import Image
from datetime import datetime

app = Flask(__name__)

# --- CONFIGURATION ---
# Use absolute paths where possible to avoid issues on Windows
MODEL_PATH = 'my_model.h5'
DATA_DIR = 'Original Images'
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.secret_key = 'rice_doctor_super_secret_key_123'  # Required for sessions
print(f"Upload Folder Path: {UPLOAD_FOLDER}")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- SUPABASE DATABASE SETUP ---
SUPABASE_URL = 'https://eclthmxchjqvhyodvaea.supabase.co'
SUPABASE_KEY = 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImVjbHRobXhjaGpxdmh5b2R2YWVhIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NzE5NDI4NzEsImV4cCI6MjA4NzUxODg3MX0.-ayZRmOcT6bzEUYhQ8zFaMJt8TonRNaL88KSGLBTsWU'
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
print('Connected to Supabase!')

# --- LOAD MODEL ---
print("Loading AI Brain...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    if os.path.exists(DATA_DIR):
        class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    else:
        # Fallback class names
        class_names = ['Bacterial Leaf Blight', 'Brown Spot', 'Healthy Rice Leaf', 'Leaf Blast', 'Leaf scald', 'Narrow Brown Leaf Spot', 'Rice Hispa', 'Sheath Blight']
    print(f"Model loaded. Classes: {class_names}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    class_names = []

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def prepare_image(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img_array

def analyze_severity(image_path, disease_class):
    """Analyze the severity of a leaf disease using HSV color space analysis.
    Returns severity_percent (0-100) and severity_label."""
    if disease_class == 'Healthy Rice Leaf':
        return 0.0, 'ആരോഗ്യകരം'  # Healthy

    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((256, 256))  # Standardize size
        arr = np.array(img, dtype=np.float32)

        # Convert RGB to HSV manually using numpy
        r, g, b = arr[:,:,0]/255.0, arr[:,:,1]/255.0, arr[:,:,2]/255.0
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        diff = cmax - cmin

        # Hue calculation
        h = np.zeros_like(cmax)
        mask_r = (cmax == r) & (diff > 0)
        mask_g = (cmax == g) & (diff > 0)
        mask_b = (cmax == b) & (diff > 0)
        h[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / diff[mask_r]) + 360) % 360
        h[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 120) % 360
        h[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 240) % 360

        s = np.where(cmax > 0, diff / cmax, 0)  # Saturation
        v = cmax  # Value

        # Identify leaf area (not background: saturation > 0.1, value > 0.1)
        leaf_mask = (s > 0.1) & (v > 0.1)
        total_leaf = np.sum(leaf_mask)
        if total_leaf < 100:
            return 0.0, 'അപര്യാപ്തം'  # Not enough leaf pixels

        # Identify diseased regions:
        # Brown/yellow lesions: Hue 10-50, moderate saturation
        # Dark spots: low value, any hue
        # Pale/scald regions: very low saturation, high value
        brown_yellow = leaf_mask & (h >= 10) & (h <= 50) & (s > 0.15)
        dark_spots = leaf_mask & (v < 0.25)
        pale_scald = leaf_mask & (s < 0.15) & (v > 0.5)
        white_damage = leaf_mask & (h >= 0) & (h <= 30) & (s < 0.2) & (v > 0.7)

        diseased_pixels = np.sum(brown_yellow | dark_spots | pale_scald | white_damage)
        severity_pct = round(float(diseased_pixels / total_leaf * 100), 1)

        # Clamp to 0-100
        severity_pct = min(max(severity_pct, 0), 100)

        # Classify
        if severity_pct < 15:
            label = 'കുറവ്'       # Low
        elif severity_pct < 35:
            label = 'മിതമായ'      # Moderate
        elif severity_pct < 60:
            label = 'ഉയർന്ന'     # High
        else:
            label = 'ഗുരുതരം'    # Severe

        return severity_pct, label
    except Exception:
        return 0.0, 'അജ്ഞാതം'  # Unknown

def get_weather_integrated_recommendation(disease, temp_c, humidity, is_rain):
    """Returns one unified recommendation shaped by disease + current weather."""
    hot      = temp_c is not None and temp_c >= 32
    humid    = humidity is not None and humidity >= 80
    cool_dry = temp_c is not None and temp_c < 24 and (humidity is None or humidity < 60)

    if is_rain:         scenario = 'rainy'
    elif hot and humid: scenario = 'hot_humid'
    elif humid:         scenario = 'humid'
    elif hot:           scenario = 'hot'
    elif cool_dry:      scenario = 'cool_dry'
    else:               scenario = 'normal'

    t = round(temp_c) if temp_c else '?'
    h = int(humidity) if humidity else '?'

    matrix = {
        'Bacterial Leaf Blight': {
            'rainy':     '🌧️ മഴ ഉള്ളതിനാൽ ഇന്ന് കെമിക്കൽ തളിക്കൽ ഒഴിവാക്കുക. ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക, ബാധിത ചെടികൾ നീക്കം ചെയ്യുക. മഴ ശമിച്ചശേഷം കോപ്പർ ഓക്‌സിക്ലോറൈഡ് ഉപയോഗിക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ബാക്ടീരിയ ദ്രുതഗതിയിൽ പടരാൻ സാധ്യതയുണ്ട്. ഉടൻ കോപ്പർ ഓക്‌സിക്ലോറൈഡ് വൈകുന്നേരം തളിക്കുക. നൈട്രജൻ വളം ഒഴിവാക്കുക; ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക.',
            'humid':     f'💧 {h}% ആർദ്രത — രോഗ വ്യാപന ഭീഷണി. വൈകുന്നേരം കോപ്പർ കുമിൾനാശിനി തളിക്കുക. നൈട്രജൻ വളം ഉപയോഗിക്കുന്നത് നിർത്തുക.',
            'hot':       f'🌡️ {t}°C — ബാക്ടീരിയ ആക്ടീവ് ആണ്. രാവിലെ 7–9 മണിക്ക് കോപ്പർ ഓക്‌സിക്ലോറൈഡ് തളിക്കുക. ഉച്ചസമയത്ത് ജലസേചനം ഒഴിവാക്കുക.',
            'cool_dry':  f'❄️ {t}°C — ഇപ്പോൾ രോഗ ഭീഷണി കുറവാണ്. ബാധിത ചെടികൾ നീക്കം ചെയ്ത് കോപ്പർ കുമിൾനാശിനി പ്രതിരോധമായി ഉപയോഗിക്കുക.',
            'normal':    'കോപ്പർ ഓക്‌സിക്ലോറൈഡ് തളിക്കുക. ബാധിത ചെടികൾ നീക്കം ചെയ്യുക. ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക. നൈട്രജൻ വളം കുറയ്ക്കുക.',
        },
        'Brown Spot': {
            'rainy':     '🌧️ ഫംഗൽ സ്‌പോറുകൾ മഴവെള്ളത്തിലൂടെ പടരാം. ഇന്ന് ഫംഗിസൈഡ് തളിക്കുന്നത് ഒഴിവാക്കുക; മഴ ശമിച്ചശേഷം മാൻകോസേബ് ഉപയോഗിക്കുക. ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ഫംഗൽ ഭീഷണി കൂടുതലാണ്. ഉടൻ മാൻകോസേബ് വൈകുന്നേരം തളിക്കുക. സിലിക്കൺ-പൊട്ടാഷ് വളങ്ങൾ ചേർക്കുക.',
            'humid':     f'💧 {h}% — ഫംഗൽ ഭീഷണി. മാൻകോസേബ് (2.5 g/L) വൈകുന്നേരം തളിക്കുക.',
            'hot':       f'🌡️ {t}°C — ഫംഗസ് ആക്ടീവ് ആണ്. രാവിലെ ട്രൈസൈക്ലസോൾ ഉപയോഗിക്കുക. പൊട്ടാഷ്-സിലിക്കൺ വളങ്ങൾ നൽകുക.',
            'cool_dry':  f'❄️ {t}°C — ഫംഗൽ ഭീഷണി കുറവാണ്. ഒരു ഫംഗിസൈഡ് ഉപയോഗിക്കുക. നല്ലയിനം വിത്തുകൾ ഉപയോഗിക്കുന്നത് ഉറപ്പാക്കുക.',
            'normal':    'മാൻകോസേബ് അല്ലെങ്കിൽ ട്രൈസൈക്ലസോൾ ഫംഗിസൈഡ് ഉപയോഗിക്കുക. സിലിക്കൺ, പൊട്ടാഷ് വളങ്ങൾ ഉപയോഗിക്കുക.',
        },
        'Healthy Rice Leaf': {
            'rainy':     '🌧️ ചെടി ആരോഗ്യകരമാണ്! എങ്കിലും മഴക്കാലത്ത് ഫംഗൽ ഭീഷണി ഉണ്ടാകാം — ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക; ആഴ്ചതോറും ഇലകൾ നിരീക്ഷിക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ചെടിക്ക് നിലവിൽ കുഴപ്പമില്ല. എന്നാൽ ഈ കാലാവസ്ഥ ബ്ലാസ്റ്റ്, പോള രോഗം എന്നിവയ്ക്ക് കാരണമായേക്കാം. ആഴ്ചതോറും ഇലകൾ പരിശോധിക്കുക.',
            'humid':     f'💧 {h}% — ആരോഗ്യം നിലനിർത്തുന്നു. ഫംഗൽ ഭീഷണി ഉണ്ടാകാം; 5–7 ദിവസത്തിലൊരിക്കൽ ഇലകൾ നിരീക്ഷിക്കുക.',
            'hot':       f'🌡️ {t}°C — ചെടി ആരോഗ്യകരമാണ്. ഉച്ചസമയത്ത് ജലസേചനം ഒഴിവാക്കുക; ബ്ലാസ്റ്റ് രോഗത്തിന്റെ ലക്ഷണങ്ങൾ ശ്രദ്ധിക്കുക.',
            'cool_dry':  f'✅ {t}°C — കാലാവസ്ഥ നിലവിൽ അനുകൂലമാണ്. കൃഷി ഇതുപോലെ തുടരുക. ആഴ്ചതോറും ഇലകൾ പരിശോധിച്ച് ഉറപ്പുവരുത്തുക.',
            'normal':    '✅ ചെടി ആരോഗ്യകരമാണ്! കൃത്യമായ ജലം, വളം, കളനാശിനി എന്നിവ തുടരുക. ആഴ്ചതോറും ഒന്നു വീക്ഷിക്കുന്നത് നന്നായിരിക്കും.',
        },
        'Leaf Blast': {
            'rainy':     '🌧️ ഇന്ന് ഫംഗിസൈഡ് ഒഴിവാക്കുക; മഴ ശമിച്ചശേഷം ഉടൻ ട്രൈസൈക്ലസോൾ തളിക്കുക. ഇളം ഇലകൾ പ്രത്യേകം ശ്രദ്ധിക്കുക — അവ വേഗത്തിൽ രോഗബാധിതരാകാം.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ഇത് ഏറ്റവും ഗുരുതരമായ അവസ്ഥയാണ്. ഉടൻ ട്രൈസൈക്ലസോൾ (0.6 g/L) വൈകുന്നേരം തളിക്കുക. നൈട്രജൻ വളങ്ങൾ നൽകുന്നത് ഉടൻ നിർത്തുക.',
            'humid':     f'💧 {h}% — ബ്ലാസ്റ്റ് ഫംഗസ് ആക്ടീവ് ആണ്. ഇന്ന് വൈകുന്നേരം ട്രൈസൈക്ലസോൾ തളിക്കുക. 10–14 ദിവസങ്ങൾക്ക് ശേഷം ഇത് ആവർത്തിക്കുക.',
            'hot':       f'🌡️ {t}°C — ഫംഗസ് ഭീഷണി. ഉടൻ ചികിത്സ ആരംഭിക്കുക. ഉച്ചസമയത്ത് തളിക്കുന്നത് ഒഴിവാക്കി രാവിലെ അല്ലെങ്കിൽ വൈകുന്നേരം ഉപയോഗിക്കുക.',
            'cool_dry':  f'❄️ {t}°C — ഭീഷണി കുറഞ്ഞ അവസ്ഥയാണ്. ട്രൈസൈക്ലസോൾ ഒരു തവണ ഉപയോഗിക്കുക. അടുത്ത സീസണിൽ ബ്ലാസ്റ്റ്-പ്രതിരോധ ശേഷിയുള്ള ഇനങ്ങൾ തിരഞ്ഞെടുക്കുക.',
            'normal':    'ട്രൈസൈക്ലസോൾ ഫംഗിസൈഡ് ഉടൻ ഉപയോഗിക്കുക. നൈട്രജൻ വളം കുറയ്ക്കുക. ബ്ലാസ്റ്റ്-പ്രതിരോധ ശേഷിയുള്ള ഇനങ്ങൾ തിരഞ്ഞെടുക്കുക.',
        },
        'Leaf scald': {
            'rainy':     '🌧️ രോഗബാധിത ഇലകൾ ഇന്ന് തന്നെ നീക്കം ചെയ്ത് നശിപ്പിക്കുക. മഴ ശമിച്ചശേഷം പ്രൊപ്പിക്കൊണസോൾ (Propiconazole) ഉപയോഗിക്കുക. വായുസഞ്ചാരം ഉറപ്പാക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — രോഗവ്യാപനം അതിവേഗത്തിലാകാൻ സാധ്യതയുണ്ട്. പ്രൊപ്പിക്കൊണസോൾ അല്ലെങ്കിൽ ടെബുകോണസോൾ വൈകുന്നേരം തളിക്കുക.',
            'humid':     f'💧 {h}% — ഫംഗൽ ഭീഷണി. ബാധിത ഭാഗങ്ങൾ നീക്കം ചെയ്ത് പ്രൊപ്പിക്കൊണസോൾ വൈകുന്നേരം തളിക്കുക.',
            'hot':       f'🌡️ {t}°C — ഇലകൾ കരിയാൻ സാധ്യതയുണ്ട്. പ്രൊപ്പിക്കൊണസോൾ ഉടൻ ഉപയോഗിക്കുക; ഉച്ചസമയത്തെ നനയ്ക്കൽ ഒഴിവാക്കുക.',
            'cool_dry':  f'❄️ {t}°C — ഫംഗൽ ആക്ടിവിറ്റി കുറവാണ്. ബാധിത ഭാഗങ്ങൾ നീക്കം ചെയ്ത് ഒരു ഫംഗിസൈഡ് തളിക്കുക.',
            'normal':    'ബാധിത ഭാഗങ്ങൾ നീക്കം ചെയ്ത് പ്രൊപ്പിക്കൊണസോൾ ഉപയോഗിക്കുക. ചെടികൾ തമ്മിലുള്ള അകലം വർദ്ധിപ്പിക്കുക.',
        },
        'Narrow Brown Leaf Spot': {
            'rainy':     '🌧️ ഫംഗൽ സ്‌പോറുകൾ മഴവെള്ളത്തിലൂടെ പടരാം. ഇന്ന് ഫംഗിസൈഡ് ഒഴിവാക്കുക; മഴ ശമിച്ചശേഷം മാൻകോസേബ് ഉപയോഗിക്കുക. ജലനിർഗ്ഗമനം ഉറപ്പാക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ഫംഗൽ ഭീഷണി. ഉടൻ മാൻകോസേബ് അല്ലെങ്കിൽ ഐപ്രോഡിയോൺ (Iprodione) വൈകുന്നേരം ഉപയോഗിക്കുക. പൊട്ടാഷ്, ഫോസ്ഫേറ്റ് വളങ്ങൾ നൽകുക.',
            'humid':     f'💧 {h}% — ഫംഗൽ ഭീഷണി. മാൻകോസേബ് (2.5 g/L) വൈകുന്നേരം ഉപയോഗിക്കുക.',
            'hot':       f'🌡️ {t}°C — ഫംഗൽ വ്യാപനത്തിന് സാധ്യത. രാവിലെ ഫംഗിസൈഡ് ഉപയോഗിക്കുക. അടുത്ത സീസണിൽ ആരോഗ്യകരമായ വിത്തുകൾ തിരഞ്ഞെടുക്കുക.',
            'cool_dry':  f'❄️ {t}°C — ഫംഗൽ ഭീഷണി കുറവാണ്. ഒരു ഫംഗിസൈഡ് ഉപയോഗിക്കുക. വിത്ത് ഗുണമേന്മയുള്ളതാണെന്ന് ഉറപ്പാക്കുക.',
            'normal':    'മാൻകോസേബ് അല്ലെങ്കിൽ ഐപ്രോഡിയോൺ ഫംഗിസൈഡ് ഉപയോഗിക്കുക. പൊട്ടാഷ്, ഫോസ്ഫേറ്റ് വളങ്ങൾ ഉചിതമായ അളവിൽ നൽകുക.',
        },
        'Rice Hispa': {
            'rainy':     '🌧️ ഇന്ന് കീടനാശിനി പ്രയോഗിക്കുന്നത് ഒഴിവാക്കുക. ബാധിത ഇലകൾ കൈകൊണ്ട് പറിച്ചു നശിപ്പിക്കുക. മഴ ശമിച്ചശേഷം ക്ലോർ‌പൈ‌രിഫോസ് ഉപയോഗിക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — ഹിസ്പ വണ്ടുകൾ സജീവമായ അവസ്ഥയാണ്. ഉടൻ ക്ലോർ‌പൈ‌രിഫോസ് തളിക്കുക. ഞാറ്‌ നേരത്തേ നടുന്നത് ഭാവിയിൽ ഭീഷണി കുറയ്ക്കാൻ സഹായിക്കും.',
            'humid':     f'💧 {h}% — കീടങ്ങൾ സജീവമാകാൻ സാധ്യത. ഫിപ്രോണിൽ അല്ലെങ്കിൽ ക്ലോർ‌പൈ‌രിഫോസ് ഉപയോഗിക്കുക. ബാധിത ഇലകൾ ആദ്യം നീക്കം ചെയ്യുക.',
            'hot':       f'🌡️ {t}°C — കീടങ്ങൾ സജീവം. ഉച്ചസമയത്ത് ഒഴിവാക്കി രാവിലെ അല്ലെങ്കിൽ വൈകുന്നേരം കീടനാശിനി ഉപയോഗിക്കുക.',
            'cool_dry':  f'❄️ {t}°C — കീടാക്രമണം കുറവാണ്. ബാധിത ഇലകൾ നീക്കം ചെയ്ത് ആവശ്യമെങ്കിൽ കീടനാശിനി പ്രയോഗിക്കുക.',
            'normal':    'ക്ലോർ‌പൈ‌രിഫോസ് അല്ലെങ്കിൽ ഫിപ്രോണിൽ കീടനാശിനി ഉപയോഗിക്കുക. ബാധിത ഇലകൾ കൈകൊണ്ട് പറിച്ചു നശിപ്പിക്കുക. ഞാറു നടുന്നത് നേരത്തേയാക്കുക.',
        },
        'Sheath Blight': {
            'rainy':     '🌧️ പോള രോഗം അല്ലെങ്കിൽ ഷീത് ബ്ലൈറ്റ് മഴയിലൂടെ വേഗം പടരാം. ഇന്ന് ഫംഗിസൈഡ് ഒഴിവാക്കുക; മഴ ശമിച്ചശേഷം ഹെക്‌സ‌കൊ‌ണ‌സോൾ ഉപയോഗിക്കുക.',
            'hot_humid': f'🌡️💧 {t}°C / {h}% — രോഗബാധ ഏറ്റവും ഗുരുതരമായേക്കാം. ഉടൻ ഹെക്‌സ‌കൊ‌ണ‌സോൾ അല്ലെങ്കിൽ ട്രൈക്കോഡെർമ (Trichoderma) ഉപയോഗിക്കുക. നൈട്രജൻ വളങ്ങൾ നിർത്തുക.',
            'humid':     f'💧 {h}% — ഫംഗൽ ഭീഷണി. ഹെക്‌സ‌കൊ‌ണ‌സോൾ അല്ലെങ്കിൽ ട്രൈക്കോഡെർമ ഉപയോഗിക്കുക. വായുസഞ്ചാരം ഉറപ്പാക്കാൻ ചെടി നിബിഡത കുറയ്ക്കുക.',
            'hot':       f'🌡️ {t}°C — ഫംഗസ് സജീവമാണ്. ഉടൻ ഹെക്‌സ‌കൊ‌ണ‌സോൾ ഉപയോഗിക്കുക. ചെടികൾ തിങ്ങിനിറഞ്ഞു നിൽക്കുന്നത് ഒഴിവാക്കുക.',
            'cool_dry':  f'❄️ {t}°C — ഫംഗൽ ഭീഷണി കുറവാണ്. ഒരു ഫംഗിസൈഡ് ഉപയോഗിക്കുക. വായുസഞ്ചാരം ഉറപ്പാക്കുക.',
            'normal':    'ഹെക്‌സ‌കൊ‌ണ‌സോൾ അല്ലെങ്കിൽ ട്രൈക്കോഡെർമ ഉപയോഗിക്കുക. ചെടികൾ തിങ്ങിനിറഞ്ഞു നിൽക്കുന്നത് ഒഴിവാക്കുക. നൈട്രജൻ വളത്തിന്റെ അളവ് നിയന്ത്രിക്കുക.',
        },
    }

    disease_matrix = matrix.get(disease)
    if not disease_matrix:
        return None
    return disease_matrix.get(scenario, disease_matrix.get('normal', None))

@app.route('/')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/scan')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

# --- AUTH ROUTES ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        result = supabase.table('users').select('*').eq('username', username).execute()
        user = result.data[0] if result.data else None
        
        if user and check_password_hash(user['password'], password):
            session['username'] = username
            return redirect(url_for('index'))
        else:
            flash('തെറ്റായ യൂസർനെയിം അല്ലെങ്കിൽ പാസ്\u200cവേഡ് (Invalid Username or Password)')
            
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        # Check if user already exists
        existing = supabase.table('users').select('id').eq('username', username).execute()
        if existing.data:
            flash('യൂസർനെയിം നിലവിലുണ്ട് (Username already exists)')
            return render_template('signup.html')
            
        hashed_pw = generate_password_hash(password)
        try:
            supabase.table('users').insert({'username': username, 'password': hashed_pw}).execute()
            flash('അക്കൗണ്ട് വിജയകരമായി നിർമ്മിച്ചു! ദയവായി ലോഗിൻ ചെയ്യുക.')
            return redirect(url_for('login'))
        except Exception:
            flash('സെർവർ തകരാർ (Server error)')
            
    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        try:
            file.save(filepath)
        except Exception as e:
            return jsonify({'error': f'Failed to save file: {str(e)}'})
        
        if model:
            try:
                img_array = prepare_image(filepath)
                predictions = model.predict(img_array)
                predicted_class = class_names[np.argmax(predictions)]
                confidence = float(100 * np.max(predictions))
                
                translations = {
                    'Bacterial Leaf Blight': 'ബാക്ടീരിയൽ ലീഫ് ബ്ലൈറ്റ്',
                    'Brown Spot': 'തവിട്ടു പുള്ളി രോഗം',
                    'Healthy Rice Leaf': 'ആരോഗ്യമുള്ള ഇല',
                    'Leaf Blast': 'ബ്ലാസ്റ്റ് രോഗം',
                    'Leaf scald': 'ഇല കരിച്ചിൽ',
                    'Narrow Brown Leaf Spot': 'നാരോ ബ്രൗൺ ലീഫ് സ്പോട്ട്',
                    'Rice Hispa': 'റൈസ് ഹിസ്പ',
                    'Sheath Blight': 'പോള രോഗം'
                }

                recommendations = {
                    'Bacterial Leaf Blight': 'ചെമ്പ് അടങ്ങിയ കുമിൾനാശിനികൾ (കോപ്പർ ഓക്‌സിക്ലോറൈഡ്) തളിക്കുക. രോഗബാധിത ചെടികൾ നീക്കം ചെയ്യുക. വയലിൽ വെള്ളം കെട്ടിനിൽക്കാതെ ശ്രദ്ധിക്കുക. നൈട്രജൻ വളം ആവശ്യത്തിൽ കൂടുതൽ ഉപയോഗിക്കരുത്.',
                    'Brown Spot': 'മാൻകോസേബ് അല്ലെങ്കിൽ ട്രൈസൈക്ലസോൾ കൊണ്ടുള്ള കുമിൾനാശിനി തളിക്കുക. സിലിക്കൺ, പൊട്ടാഷ് എന്നിവ അടങ്ങിയ വളങ്ങൾ ഉപയോഗിക്കുക. വിതക്കുന്നതിന് മുൻപ് വിത്ത് ശുദ്ധീകരിക്കുക.',
                    'Healthy Rice Leaf': 'ചെടി ആരോഗ്യത്തോടെ ഇരിക്കുന്നു! പതിവ് നനയ്ക്കൽ, വളം ഇടൽ, കളനാശിനി ഉപയോഗം തുടരുക. മുൻകരുതൽ ആയി ആഴ്ചയിൽ ഒരിക്കൽ ചെടി നിരീക്ഷിക്കുക.',
                    'Leaf Blast': 'ട്രൈസൈക്ലസോൾ (Tricyclazole) കൊണ്ടുള്ള കുമിൾനാശിനി ഉടൻ തളിക്കുക. നൈട്രജൻ വളം കുറയ്ക്കുക. ബ്ലാസ്റ്റ്-പ്രതിരോധ ശേഷിയുള്ള ഇനങ്ങൾ തിരഞ്ഞെടുക്കുക.',
                    'Leaf scald': 'ബാധിത ഭാഗങ്ങൾ നീക്കം ചെയ്ത് നശിപ്പിക്കുക. കുമിൾനാശിനി (ഉദാ: Propiconazole) തളിക്കുക. സസ്യങ്ങൾ തമ്മിലുള്ള അകലം വർദ്ധിപ്പിക്കുക.',
                    'Narrow Brown Leaf Spot': 'കുമിൾനാശിനി (മാൻകോസേബ്) തളിക്കുക. പൊട്ടാഷ്, ഫോസ്ഫറസ് വളങ്ങൾ ഉചിതമായ അളവിൽ ഉപയോഗിക്കുക. ആരോഗ്യകരമായ ഇനം വിത്തുകൾ ഉപയോഗിക്കുക.',
                    'Rice Hispa': 'ക്ലോറോപൈരിഫോസ് അല്ലെങ്കിൽ ഫിപ്രോണിൽ കൊണ്ടുള്ള കീടനാശിനി തളിക്കുക. ബാധിത ഇലകൾ കൈകൊണ്ട് പറിച്ചു നീക്കി നശിപ്പിക്കുക. ഞാറുനടുന്ന സമ൯ം നേരത്തെ ആക്കുക.',
                    'Sheath Blight': 'ഹെക്‌സകൊണസോൾ (Hexaconazole) അല്ലെങ്കിൽ ഇൻ‌ഡ്യൂസ്ഡ് കോന്ത്ര കുമിൾ (Trichoderma) ഉപയോഗിക്കുക. സസ്യനിബിഡത കുറയ്ക്കുക. നൈട്രജൻ വളം ശ്രദ്ധിച്ചു ഉപയോഗിക്കുക.'
                }

                translated_class = translations.get(predicted_class, predicted_class)

                # Get weather context sent by frontend
                weather_rec = None
                try:
                    temp_c = float(request.form.get('temp_c', 0)) or None
                    humidity = float(request.form.get('humidity', 0)) or None
                    is_rain = request.form.get('is_rain', 'false').lower() == 'true'
                    if temp_c is not None or is_rain:
                        weather_rec = get_weather_integrated_recommendation(
                            predicted_class, temp_c, humidity, is_rain
                        )
                except Exception:
                    pass

                # Use weather-fused recommendation if available, else base fallback
                recommendation = weather_rec if weather_rec else recommendations.get(
                    predicted_class, 'ഒരു കൃഷി വിദഗ്ദ്ധനെ സമീപിക്കുക.'
                )

                # Analyze severity through image processing
                severity_pct, severity_label = analyze_severity(filepath, predicted_class)

                # Save prediction to database for dashboard
                try:
                    pred_user = supabase.table('users').select('id').eq('username', session['username']).execute()
                    pred_user_id = pred_user.data[0]['id'] if pred_user.data else 0
                    supabase.table('predictions').insert({
                        'user_id': pred_user_id,
                        'username': session['username'],
                        'disease_class': predicted_class,
                        'disease_ml': translated_class,
                        'confidence': round(confidence, 2),
                        'severity': severity_pct,
                        'severity_label': severity_label,
                        'image_url': f'/static/uploads/{filename}',
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    }).execute()
                except Exception:
                    pass  # Don't break prediction if saving fails

                return jsonify({
                    'class': translated_class,
                    'confidence': confidence,
                    'image_url': f'/static/uploads/{filename}',
                    'recommendation': recommendation,
                    'severity': severity_pct,
                    'severity_label': severity_label
                })
            except Exception as e:
                import traceback
                traceback.print_exc()
                return jsonify({'error': f'Error processing image: {str(e)}'})
        else:
            return jsonify({'error': 'Model not loaded'})

    return jsonify({'error': 'Invalid file type'})
# --- DASHBOARD API ---

@app.route('/api/dashboard', methods=['GET'])
def get_dashboard_data():
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    username = session['username']

    # Fetch all predictions for this user
    result = supabase.table('predictions').select('*').eq('username', username).order('id', desc=True).execute()
    preds = result.data if result.data else []

    total_scans = len(preds)
    healthy_count = sum(1 for p in preds if p['disease_class'] == 'Healthy Rice Leaf')
    diseased_count = total_scans - healthy_count

    # Disease breakdown (count per disease)
    disease_breakdown = {}
    for p in preds:
        d = p['disease_class']
        disease_breakdown[d] = disease_breakdown.get(d, 0) + 1

    # Timeline: group by date, include severity
    timeline = {}
    for p in preds:
        date_str = p['timestamp'][:10] if p.get('timestamp') else 'Unknown'
        if date_str not in timeline:
            timeline[date_str] = {'total': 0, 'healthy': 0, 'diseased': 0, 'severities': []}
        timeline[date_str]['total'] += 1
        if p['disease_class'] == 'Healthy Rice Leaf':
            timeline[date_str]['healthy'] += 1
        else:
            timeline[date_str]['diseased'] += 1
            sev = p.get('severity', 0) or 0
            timeline[date_str]['severities'].append(sev)

    # Sort timeline by date
    sorted_timeline = sorted(timeline.items())

    # Health score: % of healthy predictions (farm improvement metric)
    health_score = round((healthy_count / total_scans * 100), 1) if total_scans > 0 else 0

    # Severity trend analysis
    # Compare avg severity of last 3 scans vs previous 3 scans
    diseased_preds = [p for p in preds if p['disease_class'] != 'Healthy Rice Leaf']
    avg_severity = 0
    severity_trend = 'stable'  # 'improving', 'worsening', 'stable'
    severity_trend_pct = 0

    if diseased_preds:
        all_severities = [p.get('severity', 0) or 0 for p in diseased_preds]
        avg_severity = round(sum(all_severities) / len(all_severities), 1)

        if len(diseased_preds) >= 4:
            # Recent half vs older half
            mid = len(diseased_preds) // 2
            recent_sev = [p.get('severity', 0) or 0 for p in diseased_preds[:mid]]
            older_sev = [p.get('severity', 0) or 0 for p in diseased_preds[mid:]]
            recent_avg = sum(recent_sev) / len(recent_sev) if recent_sev else 0
            older_avg = sum(older_sev) / len(older_sev) if older_sev else 0

            severity_trend_pct = round(recent_avg - older_avg, 1)
            if severity_trend_pct < -3:
                severity_trend = 'improving'
            elif severity_trend_pct > 3:
                severity_trend = 'worsening'
            else:
                severity_trend = 'stable'

    # Average severity per disease
    disease_severity = {}
    for p in diseased_preds:
        d = p['disease_class']
        if d not in disease_severity:
            disease_severity[d] = []
        disease_severity[d].append(p.get('severity', 0) or 0)
    disease_avg_severity = {k: round(sum(v)/len(v), 1) for k, v in disease_severity.items()}

    # Recent predictions (last 10)
    recent = [{
        'disease_class': p['disease_class'],
        'disease_ml': p.get('disease_ml', p['disease_class']),
        'confidence': p['confidence'],
        'severity': p.get('severity', 0) or 0,
        'severity_label': p.get('severity_label', ''),
        'image_url': p.get('image_url'),
        'timestamp': p['timestamp']
    } for p in preds[:10]]

    # Most common disease
    most_common = max(disease_breakdown, key=disease_breakdown.get) if disease_breakdown else None

    return jsonify({
        'total_scans': total_scans,
        'healthy_count': healthy_count,
        'diseased_count': diseased_count,
        'health_score': health_score,
        'avg_severity': avg_severity,
        'severity_trend': severity_trend,
        'severity_trend_pct': severity_trend_pct,
        'disease_breakdown': disease_breakdown,
        'disease_avg_severity': disease_avg_severity,
        'timeline': [{'date': d, 'total': v['total'], 'healthy': v['healthy'], 'diseased': v['diseased'], 'avg_severity': round(sum(v['severities'])/len(v['severities']),1) if v['severities'] else 0} for d, v in sorted_timeline],
        'recent': recent,
        'most_common': most_common
    })

FORUM_UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads', 'forum')
os.makedirs(FORUM_UPLOAD_FOLDER, exist_ok=True)

def load_posts(current_username=None):
    """Load top-level posts (parent_id is null) with their replies and likes."""
    # Fetch top-level posts (newest first)
    posts_result = supabase.table('messages').select('*').is_('parent_id', 'null').order('id', desc=True).limit(50).execute()
    posts = posts_result.data if posts_result.data else []

    # Fetch all replies for these posts
    post_ids = [p['id'] for p in posts]
    replies = []
    likes = []
    if post_ids:
        replies_result = supabase.table('messages').select('*').in_('parent_id', post_ids).order('id').execute()
        replies = replies_result.data if replies_result.data else []
        # Fetch likes
        likes_result = supabase.table('likes').select('*').in_('message_id', post_ids).execute()
        likes = likes_result.data if likes_result.data else []

    # Group replies by parent_id
    replies_map = {}
    for r in replies:
        pid = r['parent_id']
        if pid not in replies_map:
            replies_map[pid] = []
        replies_map[pid].append({
            'id': r['id'],
            'username': r['username'],
            'text': r['text'],
            'timestamp': r['timestamp']
        })

    # Group likes by message_id
    likes_count_map = {}
    liked_by_me_map = {}
    for lk in likes:
        mid = lk['message_id']
        likes_count_map[mid] = likes_count_map.get(mid, 0) + 1
        if current_username and lk['username'] == current_username:
            liked_by_me_map[mid] = True

    # Build post list with nested replies
    result = []
    for p in posts:
        result.append({
            'id': p['id'],
            'username': p['username'],
            'text': p['text'],
            'image_url': p.get('image_url'),
            'timestamp': p['timestamp'],
            'replies': replies_map.get(p['id'], []),
            'likes_count': likes_count_map.get(p['id'], 0),
            'liked_by_me': liked_by_me_map.get(p['id'], False)
        })
    return result

def save_post(username, text, image_url=None, parent_id=None):
    """Save a post or reply to Supabase."""
    user_result = supabase.table('users').select('id').eq('username', username).execute()
    user_id = user_result.data[0]['id'] if user_result.data else 0
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = {
        'user_id': user_id,
        'username': username,
        'text': text,
        'timestamp': now
    }
    if image_url:
        row['image_url'] = image_url
    if parent_id:
        row['parent_id'] = parent_id
    supabase.table('messages').insert(row).execute()
    row['id'] = None  # Will be set by DB
    return row

@app.route('/chat')
def chat():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('chat.html')

@app.route('/contact')
def contact():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('contact.html')

@app.route('/api/posts', methods=['GET'])
def get_posts():
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    return jsonify(load_posts(current_username=session['username']))

@app.route('/api/posts', methods=['POST'])
def create_post():
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    text = request.form.get('text', '').strip()
    file = request.files.get('image')
    image_url = None

    if file and file.filename and allowed_file(file.filename):
        filename = secure_filename(f"{datetime.now().strftime('%Y%m%d%H%M%S')}_{file.filename}")
        filepath = os.path.join(FORUM_UPLOAD_FOLDER, filename)
        file.save(filepath)
        image_url = f'/static/uploads/forum/{filename}'

    if not text and not image_url:
        return jsonify({'error': 'Post cannot be empty'}), 400

    sender = session['username']
    post = save_post(sender, text, image_url=image_url)
    return jsonify(post)

@app.route('/api/posts/<int:post_id>/reply', methods=['POST'])
def reply_to_post(post_id):
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.json
    if not data or not data.get('text', '').strip():
        return jsonify({'error': 'Reply cannot be empty'}), 400

    sender = session['username']
    reply = save_post(sender, data['text'].strip(), parent_id=post_id)
    return jsonify(reply)

@app.route('/api/posts/<int:post_id>/like', methods=['POST'])
def toggle_like(post_id):
    if 'username' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    username = session['username']
    user_result = supabase.table('users').select('id').eq('username', username).execute()
    user_id = user_result.data[0]['id'] if user_result.data else 0

    # Check if already liked
    existing = supabase.table('likes').select('id').eq('message_id', post_id).eq('user_id', user_id).execute()
    if existing.data:
        # Unlike
        supabase.table('likes').delete().eq('message_id', post_id).eq('user_id', user_id).execute()
        return jsonify({'liked': False})
    else:
        # Like
        supabase.table('likes').insert({
            'message_id': post_id,
            'user_id': user_id,
            'username': username
        }).execute()
        return jsonify({'liked': True})

if __name__ == '__main__':
    app.run(debug=True)
