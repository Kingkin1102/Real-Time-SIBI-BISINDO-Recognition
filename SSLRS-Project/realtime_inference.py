import cv2, json, time
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ==========================================
# 1. PARAMETER
# ==========================================
MODEL_PATH = 'sibi_bisindo_dual_head_best.keras' 
META_PATH  = 'sign_meta.json'
TASK_PATH  = 'hand_landmarker.task'

HAND_CONF_MIN        = 0.30   
SIGN_CONF_THRESHOLD  = 0.01   
HAND_PRESENT_MIN     = 1      
STABLE_FRAMES_LETTER = 3      
HAND_ABSENT_FINALIZE = 3      
SENTENCE_TIMEOUT_SEC = 60.0   
SENTENCE_MAX_WORDS   = 30

# ==========================================
# 2. LOAD METADATA & MODEL
# ==========================================
print("Memuat metadata...")
with open(META_PATH) as f:
    meta = json.load(f)
idx_to_sign = {int(k): v for k, v in meta['idx_to_sign'].items()}
SEQ_LEN     = int(meta.get('sequence_length', 30)) 

print("Memuat model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("  Model siap!")

@tf.function(reduce_retracing=True)
def predict_fast(seq_input):
    return model(seq_input, training=False)

# ==========================================
# 3. MEDIAPIPE TASKS API
# ==========================================
base_options = mp_python.BaseOptions(model_asset_path=TASK_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=HAND_CONF_MIN,
    min_hand_presence_confidence=HAND_CONF_MIN,
    min_tracking_confidence=0.3, 
)
landmarker = vision.HandLandmarker.create_from_options(options)

def extract_feat(rgb, ts_ms):
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    r = landmarker.detect_for_video(mp_img, ts_ms)
    
    if not r.hand_landmarks:
        return None, 0
        
    raw_pts = []
    for hl in r.hand_landmarks:
        pts = np.array([[lm.x, lm.y, lm.z] for lm in hl], dtype=np.float32)
        raw_pts.append(pts)
        
    hands = []
    if len(raw_pts) > 0:
        global_anchor = raw_pts[0][0].copy()  
        for pts in raw_pts:
            normalized_pts = pts - global_anchor
            scale = np.linalg.norm(normalized_pts[9])
            if scale > 1e-6:
                normalized_pts = normalized_pts / scale
            hands.append(normalized_pts.flatten().astype(np.float32))

    while len(hands) < 2:
        hands.append(np.zeros(63, dtype=np.float32))
        
    return np.concatenate(hands[:2]).astype(np.float32), len(r.hand_landmarks)

# --- FUNGSI LAMA (RAW) ---
def strip_prefix(label):
    lang, _, name = label.partition('_')

    if lang == "BISINDO":
        # "0.0" ... "25.0" -> letters A-Z
        try:
            f = float(name)
            if name.endswith(".0") and 0 <= f <= 25:
                return chr(65 + int(f))
        except ValueError:
            pass
        # "1".."10" stay as real numbers; "A", "TERIMAKASIH", etc. stay as they are
        return name

    return name  # SIBI

def apply_clahe(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl,a,b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

# ==========================================
# 4. STATE MACHINE & CAMERA SETUP
# ==========================================
current_letters = []      
sentence_words  = []      

hand_present_cnt   = 0
hand_absent_cnt    = 0
stable_sign        = None   
stable_cnt         = 0      
last_activity_time = time.time()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

ts_ms = 0
prev_t = time.time()
pred_counter = 0
print("Kamera menyala (RAW LABEL MODE). 'q'=keluar, 'c'=hapus.")

# ==========================================
# 5. LOOPING UTAMA
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break
    ts_ms += 33
    
    frame_display = frame.copy() 
    frame_process = cv2.resize(frame, (640, 480)) 
    
    frame_process_clahe = apply_clahe(frame_process)
    rgb_process = cv2.cvtColor(frame_process_clahe, cv2.COLOR_BGR2RGB)
    
    h, w = frame_display.shape[:2]

    now = time.time()
    fps = 1.0 / max(now - prev_t, 1e-6)
    prev_t = now

    status_text = ""

    feat, n_hands = extract_feat(rgb_process, ts_ms)

    if feat is None or n_hands == 0:
        hand_present_cnt = 0
        hand_absent_cnt += 1
        stable_sign = None
        stable_cnt = 0

        if hand_absent_cnt >= HAND_ABSENT_FINALIZE and current_letters:
            sentence_words.append("".join(current_letters))
            current_letters = []
            if len(sentence_words) > SENTENCE_MAX_WORDS:
                sentence_words.pop(0)
            last_activity_time = now
        status_text = "Tangan tidak terdeteksi"
    else:
        hand_absent_cnt  = 0
        hand_present_cnt += 1
        last_activity_time = now

        if hand_present_cnt >= HAND_PRESENT_MIN:
            pred_counter += 1
            
            if pred_counter % 2 == 0:
                seq = np.tile(feat, (SEQ_LEN, 1))[np.newaxis, ...].astype(np.float32)
                
                lang_p, sign_p = predict_fast(seq)
                
                sign_idx  = int(tf.argmax(sign_p[0]).numpy())
                sign_conf = float(sign_p[0][sign_idx])
                lang_idx  = int(tf.argmax(lang_p[0]).numpy())
                lang_name = "SIBI" if lang_idx == 1 else "BISINDO"
                
                # --- INI BAGIAN YANG BELUM DIPERBAIKI ---
                clean = strip_prefix(idx_to_sign[sign_idx])
                # ----------------------------------------

                if sign_conf >= SIGN_CONF_THRESHOLD:
                    if sign_idx == stable_sign:
                        stable_cnt += 1
                    else:
                        stable_sign = sign_idx
                        stable_cnt = 1

                    if stable_cnt >= STABLE_FRAMES_LETTER:
                        if not current_letters or current_letters[-1] != clean:
                            current_letters.append(clean)
                        
                        status_text = f"Tercatat: {clean}"
                        stable_cnt = 0 
                    else:
                        status_text = f"Deteksi: {clean} ({sign_conf:.0%}) - Tahan..."
                else:
                    status_text = f"Ragu ({sign_conf:.0%})"

    if SENTENCE_TIMEOUT_SEC > 0 and sentence_words and (now - last_activity_time) > SENTENCE_TIMEOUT_SEC:
        sentence_words = []
        current_letters = []

    # ==========================================
    # 6. RENDER TAMPILAN
    # ==========================================
    cv2.putText(frame_display, f"FPS: {fps:.0f}", (w - 100, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    live = " ".join(current_letters) if current_letters else "-"
    cv2.putText(frame_display, f"Ejaan  : {live}", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    sentence_display = " ".join(sentence_words)
    if current_letters:
        sentence_display = (sentence_display + " " if sentence_display else "") + "".join(current_letters) + "_"
    if not sentence_display:
        sentence_display = "(belum ada kata)"
    cv2.putText(frame_display, f"Kalimat: {sentence_display}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame_display, status_text, (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 180), 2)

    cv2.imshow('SSLRS Smart High-Res (RAW LABELS)', frame_display)
    
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):
        break
    elif k == ord('c'):
        sentence_words.clear()
        current_letters.clear()

cap.release()
cv2.destroyAllWindows()
landmarker.close()