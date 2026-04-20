import streamlit as st
import cv2
import numpy as np
from doctr.io import DocumentFile
from doctr.models import ocr_predictor
from rapidfuzz import process, fuzz
import re
from gtts import gTTS
import base64
import os
import time
from PIL import Image, ImageEnhance
import tempfile
import io
import threading

st.set_page_config(page_title="Medicine Voice Detector", page_icon="🔊", layout="wide")

st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .stApp {background: #0a0a0a;}
        .medicine-box {
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            border: 3px solid #00d4ff;
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            margin: 10px 0;
            box-shadow: 0 0 30px rgba(0,212,255,0.3);
        }
        .medicine-name {
            font-size: 56px;
            font-weight: 900;
            color: #00d4ff;
            letter-spacing: 3px;
            text-shadow: 0 0 20px rgba(0,212,255,0.8);
            font-family: 'Arial Black', sans-serif;
            word-break: break-word;
        }
        .medicine-label {
            font-size: 15px;
            color: #888;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 3px;
        }
        .status-box {
            background: #111;
            border: 1px solid #333;
            border-radius: 10px;
            padding: 12px;
            text-align: center;
            margin: 8px 0;
        }
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
        .scanning { font-size:20px; color:#f0a500; animation:pulse 1s infinite; }
        .found    { font-size:20px; color:#00ff88; }
        .notfound { font-size:20px; color:#ff4444; }
        .progress-bar-bg {
            background:#222; border-radius:10px; height:14px;
            margin:10px 0; overflow:hidden;
        }
        .progress-bar-fill {
            height:14px; border-radius:10px;
            transition: width 0.1s linear;
        }
    </style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# TTS — gTTS generates audio, JS plays it loudly
# Each call is unique uid to prevent browser caching
# ══════════════════════════════════════════════════
def speak(text):
    try:
        tts = gTTS(text=text, lang='en', slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        b64 = base64.b64encode(fp.read()).decode()
        uid = str(int(time.time() * 1000))

        # JS forces volume = 1.0 and plays immediately
        st.markdown(f"""
            <audio id="spk_{uid}" autoplay style="display:none">
                <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
            </audio>
            <script>
            (function() {{
                var a = document.getElementById('spk_{uid}');
                if (a) {{
                    a.volume = 1.0;
                    var p = a.play();
                    if (p !== undefined) {{
                        p.catch(function() {{
                            // fallback: Web Speech API
                            if ('speechSynthesis' in window) {{
                                window.speechSynthesis.cancel();
                                var u = new SpeechSynthesisUtterance("{text.replace('"', '')}");
                                u.lang = 'en-US';
                                u.rate = 0.88;
                                u.pitch = 1.0;
                                u.volume = 1.0;
                                window.speechSynthesis.speak(u);
                            }}
                        }});
                    }}
                }}
            }})();
            </script>
        """, unsafe_allow_html=True)
    except Exception as e:
        print(f"TTS error: {e}")


def speak_with_pause(texts, pause=3.0):
    for i, text in enumerate(texts):
        speak(text)
        if i < len(texts) - 1:
            time.sleep(pause)


# ══════════════════════════════════════════════════
# MODEL
# ══════════════════════════════════════════════════
@st.cache_resource
def load_model():
    try:
        return ocr_predictor(
            det_arch='db_resnet50',
            reco_arch='crnn_vgg16_bn',
            pretrained=True,
            assume_straight_pages=True,
            straighten_pages=True,
        )
    except Exception as e:
        print(f"Model error: {e}")
        return None


# ══════════════════════════════════════════════════
# MEDICINE LIST — all uppercase, deduplicated
# ══════════════════════════════════════════════════
medicine_list = sorted(set([m.upper() for m in [
    "TAXIM","TAXIM-O","CEFIXIME","CEFTRIAXONE","CEFTAZ",
    "AZITHROMYCIN","AZEE","ZITHROMAX","AZIWOK",
    "AMOXICILLIN","AMOXICLAV","AUGMENTIN","CLAVAM","MOX",
    "DOXYCYCLINE","DOXY","LEVOFLOXACIN","LEVOFLOX",
    "CIPROFLOXACIN","CIPLOX","CIFRAN","OFLOXACIN","NORFLOXACIN",
    "PARACETAMOL","CROCIN","CALPOL","DOLO","PCM",
    "IBUPROFEN","BRUFEN","IBUGESIC",
    "DICLOFENAC","VOVERAN","DICLOMAX",
    "MEFENAMIC","MEFTAL","PONSTAN",
    "ASPIRIN","ECOSPRIN","DISPRIN","KETOROLAC","KETOROL",
    "CETRIZINE","CETZINE","ALERID","ZYRTEC",
    "LEVOCETRIZINE","LEVOCET","XYZAL",
    "FEXOFENADINE","ALLEGRA","MONTELUKAST","MONTAIR","MONTEK",
    "AMBROXOL","ASCORIL",
    "PANTOPRAZOLE","PANTOCID","PAN",
    "OMEPRAZOLE","OMIZAC","RABEPRAZOLE","RABELOC",
    "ESOMEPRAZOLE","NEXIUM","ONDANSETRON","EMESET","ZOFRAN",
    "RANITIDINE","ACILOC","FAMOTIDINE","DICYCLOMINE","CYCLOPAM",
    "METFORMIN","GLUCOPHAGE","GLUMET",
    "GLIMEPIRIDE","GLIMY","SITAGLIPTIN","JANUVIA",
    "AMLODIPINE","STAMLO","AMLOKIND",
    "TELMISARTAN","TELMA","LOSARTAN",
    "RAMIPRIL","CARDACE","METOPROLOL","BETALOC",
    "ATORVASTATIN","ATORLIP","ROSUVASTATIN","CRESTOR",
    "BECOSULES","BECOZYM","SUPRADYN","ZINCOVIT",
    "MECOBALAMIN","FOLIC ACID","FOLVITE",
    "THYRONORM","ELTROXIN","THYROXINE",
    "FLUCONAZOLE","FLUZOL","ACYCLOVIR","ACIVIR",
    "ALBENDAZOLE","ZENTEL","BENDA",
    "PRAZIQUANTEL","PYRANTEL","MEBENDAZOLE","FENBENDAZOLE","IVERMECTIN",
    "PREDNISOLONE","WYSOLONE",
    "BETAMETHASONE","BETNOVATE","HYDROCORTISONE","MOMETASONE","CLOBETASOL",
    "TAPE-CAT","KICK","VEKO","DEWORMER",
    "DRONTAL","MILBEMAX","PROFENDER",
    "NEXGARD","BRAVECTO","FRONTLINE",
    "RIMADYL","METACAM","MELOXICAM",
    "ENROFLOXACIN","ENROFLOX","BAYTRIL","CEPHALEXIN",
    "MOXIFLOXACIN","VIGAMOX","TOBRAMYCIN","TOBREX","ARTELAC","REFRESH",
    "BUDECORT","BUDESONIDE","DERIPHYLLIN","THEOPHYLLINE",
    "GABAPENTIN","GABANTIN","TRAMADOL",
    "GLYCO","LIV52","LIVOGEN",
    "CIPLA","SUN PHARMA","RANBAXY","LUPIN","MANKIND","ALKEM","GLENMARK",
]]))


# ══════════════════════════════════════════════════
# PREPROCESSING — 4 variants for maximum OCR coverage
# ══════════════════════════════════════════════════
def preprocess_image(img):
    variants = []
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img_rgb)

    # Variant 1 — High contrast + sharpened color (best for colored strips)
    v1 = pil.copy()
    v1 = ImageEnhance.Contrast(v1).enhance(2.8)
    v1 = ImageEnhance.Sharpness(v1).enhance(3.5)
    v1 = ImageEnhance.Brightness(v1).enhance(1.15)
    v1 = v1.resize((v1.width * 2, v1.height * 2), Image.LANCZOS)
    variants.append(np.array(v1))

    # Variant 2 — Grayscale + CLAHE + denoise (best for foil/blister packs)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.fastNlMeansDenoising(gray, h=9)
    # Sharpen the grayscale
    kernel_sharp = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    gray = cv2.filter2D(gray, -1, kernel_sharp)
    variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))

    # Variant 3 — Adaptive threshold (best for printed flat text)
    gray2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.resize(gray2, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    thresh = cv2.adaptiveThreshold(
        gray2, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    variants.append(cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB))

    # Variant 4 — Inverted adaptive threshold (for light text on dark bg)
    thresh_inv = cv2.bitwise_not(thresh)
    variants.append(cv2.cvtColor(thresh_inv, cv2.COLOR_GRAY2RGB))

    return variants


# ══════════════════════════════════════════════════
# OCR — all 4 variants merged, confidence filtered
# ══════════════════════════════════════════════════
def extract_text(image_variants, model):
    all_text = ""
    for img_arr in image_variants:
        try:
            pil_img = Image.fromarray(img_arr)
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                temp_path = f.name
                pil_img.save(temp_path)          # PNG = lossless, better for OCR
            doc = DocumentFile.from_images(temp_path)
            result = model(doc)
            os.unlink(temp_path)
            for page in result.pages:
                for block in page.blocks:
                    for line in block.lines:
                        for word in line.words:
                            if word.confidence > 0.25:
                                all_text += word.value + " "
        except Exception as e:
            print(f"OCR variant error: {e}")
    return all_text.strip()


# ══════════════════════════════════════════════════
# MATCHING — multi-strategy, scored and ranked
# ══════════════════════════════════════════════════
def match_medicines(ocr_text):
    if not ocr_text:
        return []

    cleaned = re.sub(r'[^A-Za-z\-\s]', ' ', ocr_text.upper())
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    words   = [w for w in cleaned.split() if len(w) >= 3]

    scores  = {}   # med_name → best score

    def update(med, score):
        if score > scores.get(med, 0):
            scores[med] = score

    # Strategy 1 — exact substring (highest priority, score=100)
    for med in medicine_list:
        if len(med) >= 4 and med in cleaned:
            update(med, 100)

    # Strategy 2 — single word partial ratio
    for word in words:
        r = process.extractOne(word, medicine_list, scorer=fuzz.partial_ratio)
        if r and r[1] >= 62:
            update(r[0], r[1])

    # Strategy 3 — two word combo partial ratio
    for i in range(len(words) - 1):
        for sep in ["-", " "]:
            combo = words[i] + sep + words[i + 1]
            r = process.extractOne(combo, medicine_list, scorer=fuzz.partial_ratio)
            if r and r[1] >= 68:
                update(r[0], r[1])

    # Strategy 4 — token sort ratio for long words
    for word in words:
        if len(word) >= 5:
            r = process.extractOne(word, medicine_list, scorer=fuzz.token_sort_ratio)
            if r and r[1] >= 58:
                update(r[0], r[1])

    # Strategy 5 — WRatio (best overall fuzzy, catches typos)
    for word in words:
        if len(word) >= 5:
            r = process.extractOne(word, medicine_list, scorer=fuzz.WRatio)
            if r and r[1] >= 72:
                update(r[0], r[1])

    # Sort by score descending — best match first
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return [med for med, score in ranked]


# ══════════════════════════════════════════════════
# SHARED STATE
# ══════════════════════════════════════════════════
if 'shared' not in st.session_state:
    st.session_state.shared = {
        'frame': None,
        'stable_pct': 0,
        'trigger': False,
        'lock': threading.Lock(),
    }

for k, v in {
    'model_loaded':     False,
    'model':            None,
    'last_medicine':    None,
    'last_raw_text':    '',
    'camera_running':   False,
    'cam_index':        0,
    'welcomed':         False,
    'repeat_announce':  None,
    'repeat_count':     0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════
# BACKGROUND CAMERA THREAD
# ══════════════════════════════════════════════════
def camera_thread(shared, cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_gray       = None
    stable_count    = 0
    STABLE_NEEDED   = 15
    DIFF_THRESHOLD  = 18
    triggered       = False
    trigger_cooldown = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        small     = cv2.resize(frame, (160, 120))
        curr_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None:
            mean_diff = float(np.mean(cv2.absdiff(curr_gray, prev_gray)))

            if mean_diff > DIFF_THRESHOLD:
                stable_count = 0
                triggered    = False
            else:
                stable_count = min(stable_count + 1, STABLE_NEEDED)

            pct = int((stable_count / STABLE_NEEDED) * 100)

            if trigger_cooldown > 0:
                trigger_cooldown -= 1

            should_trigger = (
                stable_count >= STABLE_NEEDED
                and not triggered
                and trigger_cooldown == 0
            )

            with shared['lock']:
                shared['frame']      = frame.copy()
                shared['stable_pct'] = pct
                if should_trigger:
                    shared['trigger']  = True
                    triggered          = True
                    trigger_cooldown   = 60
        else:
            with shared['lock']:
                shared['frame']      = frame.copy()
                shared['stable_pct'] = 0

        prev_gray = curr_gray
        time.sleep(0.1)

    cap.release()


# ══════════════════════════════════════════════════
# LOAD MODEL
# ══════════════════════════════════════════════════
if not st.session_state.model_loaded:
    with st.spinner("⏳ Loading OCR model... please wait"):
        model = load_model()
        if model:
            st.session_state.model       = model
            st.session_state.model_loaded = True
        else:
            st.error("Model failed to load. Restart the app.")
            st.stop()


# ══════════════════════════════════════════════════
# START CAMERA THREAD (only once)
# ══════════════════════════════════════════════════
if not st.session_state.camera_running:
    t = threading.Thread(
        target=camera_thread,
        args=(st.session_state.shared, st.session_state.cam_index),
        daemon=True
    )
    t.start()
    st.session_state.camera_running = True
    time.sleep(1.5)


# ══════════════════════════════════════════════════
# READ SHARED STATE
# ══════════════════════════════════════════════════
with st.session_state.shared['lock']:
    frame      = st.session_state.shared['frame']
    stable_pct = st.session_state.shared['stable_pct']
    triggered  = st.session_state.shared['trigger']
    if triggered:
        st.session_state.shared['trigger'] = False


# ══════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════
col1, col2 = st.columns([1, 1])

with col1:
    cam_placeholder = st.empty()
    bar_placeholder = st.empty()

    if frame is not None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cam_placeholder.image(rgb, use_container_width=True)
    else:
        cam_placeholder.info("📷 Starting camera...")

    bar_color = "#00ff88" if stable_pct == 100 else "#f0a500"
    bar_placeholder.markdown(f"""
        <div style="margin-top:6px;">
            <div style="color:#888;font-size:13px;margin-bottom:4px;">
                {'🟢 STABLE — scanning now!' if stable_pct == 100
                 else f'⏳ Hold still... {stable_pct}%'}
            </div>
            <div class="progress-bar-bg">
                <div class="progress-bar-fill"
                     style="width:{stable_pct}%;background:{bar_color};">
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    result_ph = st.empty()
    status_ph = st.empty()
    ocr_ph    = st.empty()

    if st.session_state.last_medicine:
        display_name = "<br>".join(st.session_state.last_medicine[:3])
        result_ph.markdown(f"""
            <div class="medicine-box">
                <div class="medicine-label">💊 Medicine Detected</div>
                <div class="medicine-name">{display_name}</div>
            </div>
        """, unsafe_allow_html=True)
        status_ph.markdown("""
            <div class="status-box">
                <div class="found">✅ Show next medicine in front of camera</div>
            </div>
        """, unsafe_allow_html=True)
    else:
        result_ph.markdown("""
            <div class="medicine-box">
                <div class="medicine-label">📷 Waiting for Medicine</div>
                <div class="medicine-name" style="font-size:28px;color:#444;">
                    Hold medicine strip<br>in front of camera
                </div>
            </div>
        """, unsafe_allow_html=True)
        status_ph.markdown("""
            <div class="status-box">
                <div class="scanning">🔍 Hold medicine still for 1.5 seconds</div>
            </div>
        """, unsafe_allow_html=True)

        if not st.session_state.welcomed:
            st.session_state.welcomed = True
            speak_with_pause([
                "Welcome to Medicine Voice Detector.",
                "Hold the medicine strip in front of the camera.",
                "Hold it still for one and a half seconds to scan."
            ], pause=2.8)

    if st.session_state.last_raw_text:
        ocr_ph.markdown(f"""
            <div style="color:#444;font-size:11px;padding:6px;background:#0d0d0d;
            border-radius:6px;word-break:break-all;margin-top:6px;">
                📝 OCR: {st.session_state.last_raw_text[:400]}
            </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# PROCESS WHEN TRIGGERED
# ══════════════════════════════════════════════════
if triggered and frame is not None:

    st.session_state.repeat_announce = None
    st.session_state.repeat_count    = 0

    status_ph.markdown("""
        <div class="status-box">
            <div class="scanning">⏳ Reading medicine name...</div>
        </div>
    """, unsafe_allow_html=True)

    try:
        variants  = preprocess_image(frame)
        text      = extract_text(variants, st.session_state.model)
        medicines = match_medicines(text)
        st.session_state.last_raw_text = text

        print(f"\n=== OCR TEXT ===\n{text}")
        print(f"=== MEDICINES MATCHED ===\n{medicines}\n")

        if medicines:
            st.session_state.last_medicine   = medicines
            top_medicine                      = medicines[0]   # highest scored

            if len(medicines) == 1:
                announce = f"The medicine in your hand is {top_medicine}"
            else:
                # Only announce top 2 to keep it clear
                announce = f"The medicine in your hand is {medicines[0]}"

            st.session_state.repeat_announce = announce

            display_name = "<br>".join(medicines[:3])
            result_ph.markdown(f"""
                <div class="medicine-box">
                    <div class="medicine-label">💊 Medicine Detected</div>
                    <div class="medicine-name">{display_name}</div>
                </div>
            """, unsafe_allow_html=True)
            status_ph.markdown(f"""
                <div class="status-box">
                    <div class="found">✅ {top_medicine}</div>
                </div>
            """, unsafe_allow_html=True)

            # ── Speak name 3 times clearly ──
            for i in range(3):
                speak(announce)
                word_count = len(announce.split())
                time.sleep(max(2.8, word_count * 0.44))

            speak("Please show the next medicine.")
            time.sleep(3.0)

        else:
            st.session_state.last_medicine   = None
            st.session_state.repeat_announce = None

            result_ph.markdown("""
                <div class="medicine-box" style="border-color:#ff4444;">
                    <div class="medicine-label" style="color:#ff4444;">❌ Not Detected</div>
                    <div class="medicine-name" style="font-size:28px;color:#ff4444;">
                        Try better lighting<br>or hold closer
                    </div>
                </div>
            """, unsafe_allow_html=True)

            if text:
                speak("Could not identify the medicine. Please hold it closer and try again.")
                time.sleep(5)
            else:
                speak("No text detected. Please ensure good lighting.")
                time.sleep(4)

            speak("Please show the next medicine.")

    except Exception as e:
        print(f"Process error: {e}")
        speak("Error reading medicine. Please try again.")
        time.sleep(3)

    time.sleep(0.8)
    st.rerun()


# ══════════════════════════════════════════════════
# CONTINUOUS REPEAT — re-reads every 7 sec, up to 4x
# Stops on new trigger automatically
# ══════════════════════════════════════════════════
elif (
    st.session_state.get('repeat_announce')
    and st.session_state.get('repeat_count', 0) < 4
    and not triggered
):
    time.sleep(7)
    st.session_state.repeat_count += 1
    speak(st.session_state.repeat_announce)
    word_count = len(st.session_state.repeat_announce.split())
    time.sleep(max(2.8, word_count * 0.44))
    st.rerun()


# ══════════════════════════════════════════════════
# AUTO REFRESH every 300ms
# ══════════════════════════════════════════════════
else:
    time.sleep(0.3)
    st.rerun()