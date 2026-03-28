#!/usr/bin/env python3
"""SENTINEL IQ — AI-Powered Footfall Analytics with Facial Recognition & Attendance"""
import torchvision as _tv
_orig_nms = _tv.ops.nms
def _cpu_nms(b, s, t): return _orig_nms(b.cpu(), s.cpu(), t).to(b.device)
_tv.ops.nms = _cpu_nms

import os, sys, time, cv2, torch, numpy as np, csv, argparse, logging, signal, pickle, threading, atexit
from ultralytics import YOLO
from collections import OrderedDict, deque, defaultdict
from datetime import datetime

# ── Config ──
if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(sys.executable)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH     = os.getenv("MODEL_PATH", os.path.join(APP_DIR, "models", "yolo26s-seg.pt"))
DWELL_SECS     = float(os.getenv("DWELL_SECS", "20"))
MIN_DWELL      = float(os.getenv("MIN_DWELL_SECS", "2"))
CONF           = float(os.getenv("CONF", "0.40"))
ZONE_X1        = float(os.getenv("ZONE_X1", "0.20"))
ZONE_Y1        = float(os.getenv("ZONE_Y1", "0.10"))
ZONE_X2        = float(os.getenv("ZONE_X2", "0.80"))
ZONE_Y2        = float(os.getenv("ZONE_Y2", "0.90"))
CAM_W, CAM_H   = int(os.getenv("CAM_W", "1280")), int(os.getenv("CAM_H", "720"))
IMG_SIZE       = int(os.getenv("IMG_SIZE", "960"))
LOGS_DIR       = os.path.join(APP_DIR, "logs")
FACES_DIR      = os.getenv("FACES_DIR", os.path.join(APP_DIR, "faces"))
FACE_DB_PATH   = os.getenv("FACE_DB_PATH", os.path.join(FACES_DIR, "face_db.pkl"))
FACE_THRESHOLD = float(os.getenv("FACE_THRESHOLD", "0.45"))
FACE_RECHECK   = int(os.getenv("FACE_RECHECK", "30"))

# ── Layout (1920x1200) ──
W, H     = 1920, 1200
SIDE     = 720
LEFT     = W - SIDE
PAD      = 16
HDR      = 56

# ── Colors (BGR) ──
BG       = (0, 0, 0)
SF       = (18, 18, 18)
SF2      = (26, 26, 26)
BD       = (40, 40, 40)
HBG      = (10, 10, 10)
CY       = (255, 185, 0)
CY2      = (240, 180, 0)
GR       = (140, 210, 80)
RS       = (100, 80, 240)
WH       = (235, 235, 235)
T1       = (200, 200, 200)
T2       = (120, 120, 120)
T3       = (65, 65, 65)
ZC       = (255, 185, 0)
GI       = (80, 220, 100)
GO       = (70, 70, 70)
GD       = (255, 160, 0)
CB       = (60, 120, 255)
CQ       = (160, 160, 60)
CM       = (140, 210, 80)
FC       = (255, 200, 80)
EN       = (100, 255, 200)

FN  = cv2.FONT_HERSHEY_SIMPLEX
FD  = cv2.FONT_HERSHEY_DUPLEX
CLOSE_R = (W - 46, 8, W - 8, 48)
HANDLE_R = 10

# ── Helpers ──
def tx(c, s, x, y, sc=0.45, cl=None, th=1, f=FN):
    cv2.putText(c, str(s), (x, y), f, sc, cl or T2, th, cv2.LINE_AA)

def txr(c, s, xr, y, sc=0.45, cl=None, th=1, f=FN):
    (tw, _), _ = cv2.getTextSize(str(s), f, sc, th)
    tx(c, s, xr - tw, y, sc, cl, th, f)

def txc(c, s, cx, y, sc=0.45, cl=None, th=1, f=FN):
    (tw, _), _ = cv2.getTextSize(str(s), f, sc, th)
    tx(c, s, cx - tw // 2, y, sc, cl, th, f)

def fmts(s):
    if s is None: return "--"
    return f"{s:.0f}s" if s < 60 else f"{int(s//60)}m {s%60:.0f}s"

def rr(img, x1, y1, x2, y2, col, r=8, bd=None):
    r = min(r, (x2-x1)//2, (y2-y1)//2)
    if r < 2:
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
    else:
        cv2.rectangle(img, (x1+r, y1), (x2-r, y2), col, -1)
        cv2.rectangle(img, (x1, y1+r), (x2, y2-r), col, -1)
        for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
            cv2.circle(img, (cx, cy), r, col, -1)
    if bd:
        cv2.rectangle(img, (x1, y1), (x2, y2), bd, 1)

def crd(c, x1, y1, x2, y2, col=None):
    rr(c, x1, y1, x2, y2, col or SF, r=8, bd=BD)

# ── Logging ──
def setup_log():
    os.makedirs(LOGS_DIR, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S",
        handlers=[logging.FileHandler(os.path.join(LOGS_DIR, "sentineliq.log")),
                  logging.StreamHandler(sys.stdout)])
log = logging.getLogger("sentineliq")

# ══════════════════════════════════════════════════════════════
# FACIAL RECOGNITION
# ══════════════════════════════════════════════════════════════

class FaceRecognizer:
    def __init__(self, faces_dir, db_path, threshold=0.45):
        self.faces_dir = faces_dir
        self.db_path = db_path
        self.threshold = threshold
        self.app = None
        self.db_names = []
        self.db_embeddings = np.empty((0, 512), dtype=np.float32)
        self.enabled = False

    def init(self):
        try:
            import insightface
            self.app = insightface.app.FaceAnalysis(
                name='buffalo_l',
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            self.app.prepare(ctx_id=0, det_size=(320, 320))
            log.info("InsightFace loaded (buffalo_l)")
        except Exception as e:
            log.warning("InsightFace not available: %s", e)
            return
        self._build_database()
        self.enabled = True
        if len(self.db_names) > 0:
            log.info("Face recognition ENABLED — %d people enrolled", len(self.db_names))
        else:
            log.info("Face recognition ENABLED — no faces enrolled yet")
            log.info("Press E or click ENROLL FACE to add people")

    def _build_database(self):
        os.makedirs(self.faces_dir, exist_ok=True)
        rebuild = not os.path.exists(self.db_path)
        if not rebuild:
            db_mtime = os.path.getmtime(self.db_path)
            for root, dirs, files in os.walk(self.faces_dir):
                for f in files:
                    if os.path.getmtime(os.path.join(root, f)) > db_mtime:
                        rebuild = True; break
                if rebuild: break
        if not rebuild:
            try:
                with open(self.db_path, 'rb') as f:
                    data = pickle.load(f)
                self.db_names = data['names']
                self.db_embeddings = data['embeddings']
                log.info("Loaded cached face DB: %d people", len(self.db_names))
                return
            except Exception:
                pass
        names, embeddings = [], []
        for person_name in sorted(os.listdir(self.faces_dir)):
            person_dir = os.path.join(self.faces_dir, person_name)
            if not os.path.isdir(person_dir): continue
            person_embs = []
            for img_file in os.listdir(person_dir):
                if not img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')): continue
                img = cv2.imread(os.path.join(person_dir, img_file))
                if img is None: continue
                faces = self.app.get(img)
                if not faces: continue
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                person_embs.append(face.embedding)
            if person_embs:
                mean_emb = np.mean(person_embs, axis=0).astype(np.float32)
                mean_emb = mean_emb / np.linalg.norm(mean_emb)
                names.append(person_name)
                embeddings.append(mean_emb)
                log.info("  Enrolled '%s' — %d photos", person_name, len(person_embs))
        self.db_names = names
        self.db_embeddings = np.array(embeddings, dtype=np.float32) if embeddings else np.empty((0, 512), dtype=np.float32)
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump({'names': self.db_names, 'embeddings': self.db_embeddings}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
        except Exception: pass

    def recognize(self, person_crop):
        if not self.enabled or self.app is None: return None, 0.0
        if person_crop is None or person_crop.size == 0: return None, 0.0
        try:
            faces = self.app.get(person_crop)
        except Exception:
            return None, 0.0
        if not faces: return None, 0.0
        face = max(faces, key=lambda f: f.det_score)
        if face.det_score < 0.4: return None, 0.0
        if len(self.db_names) == 0 or self.db_embeddings.size == 0:
            return "unknown", 0.0
        scores = self.db_embeddings @ face.embedding
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        if best_score >= self.threshold:
            return self.db_names[best_idx], best_score
        return "unknown", best_score

    def live_enroll(self, name, frame):
        if self.app is None: return False, "InsightFace not loaded"
        faces = self.app.get(frame)
        if not faces: return False, "No face detected in frame"
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        if face.det_score < 0.5: return False, f"Face quality too low ({face.det_score:.2f})"
        person_dir = os.path.join(self.faces_dir, name)
        os.makedirs(person_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        x1, y1, x2, y2 = map(int, face.bbox)
        fh, fw = frame.shape[:2]
        pad = int(max(x2-x1, y2-y1) * 0.4)
        crop = frame[max(0,y1-pad):min(fh,y2+pad), max(0,x1-pad):min(fw,x2+pad)]
        cv2.imwrite(os.path.join(person_dir, f"{ts}.jpg"), crop)
        emb = face.embedding.astype(np.float32)
        emb = emb / np.linalg.norm(emb)
        if name in self.db_names:
            idx = self.db_names.index(name)
            new_emb = (self.db_embeddings[idx] + emb) / 2.0
            self.db_embeddings[idx] = new_emb / np.linalg.norm(new_emb)
        else:
            self.db_names.append(name)
            if self.db_embeddings.size == 0:
                self.db_embeddings = emb.reshape(1, -1)
            else:
                self.db_embeddings = np.vstack([self.db_embeddings, emb.reshape(1, -1)])
        self.enabled = True
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump({'names': self.db_names, 'embeddings': self.db_embeddings}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
        except Exception: pass
        log.info("[ENROLL] '%s' enrolled from live camera", name)
        return True, f"Enrolled '{name}' successfully"

# ══════════════════════════════════════════════════════════════
# ENROLLMENT UI
# ══════════════════════════════════════════════════════════════

class EnrollUI:
    IDLE = 0; TYPING = 1; RESULT = 2

    def __init__(self, face_rec):
        self.face_rec = face_rec
        self.state = self.IDLE
        self.name_buf = ""
        self.captured_frame = None
        self.result_msg = ""
        self.result_ok = False
        self.result_time = 0
        self.face_preview = None

    def start(self, frame):
        if self.face_rec is None or self.face_rec.app is None:
            self.state = self.RESULT; self.result_msg = "Face recognition not available"
            self.result_ok = False; self.result_time = time.time(); return
        self.captured_frame = frame.copy()
        self.name_buf = ""; self.state = self.TYPING
        try:
            faces = self.face_rec.app.get(frame)
            if faces:
                face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
                x1, y1, x2, y2 = map(int, face.bbox)
                fh, fw = frame.shape[:2]
                pad = int(max(x2-x1, y2-y1) * 0.3)
                self.face_preview = frame[max(0,y1-pad):min(fh,y2+pad), max(0,x1-pad):min(fw,x2+pad)]
            else:
                self.face_preview = None
        except Exception:
            self.face_preview = None

    def handle_key(self, key):
        if self.state == self.IDLE: return False
        if self.state == self.RESULT:
            if time.time() - self.result_time > 2.0: self.state = self.IDLE
            return True
        if self.state == self.TYPING:
            if key == 27: self.state = self.IDLE; return True
            elif key == 13 or key == 10:
                if len(self.name_buf.strip()) > 0:
                    ok, msg = self.face_rec.live_enroll(self.name_buf.strip(), self.captured_frame)
                    self.result_msg = msg; self.result_ok = ok
                    self.result_time = time.time(); self.state = self.RESULT
                return True
            elif key == 8 or key == 127:
                self.name_buf = self.name_buf[:-1]; return True
            elif 32 <= key <= 126:
                if len(self.name_buf) < 30: self.name_buf += chr(key)
                return True
            return True
        return False

    def draw(self, canvas):
        if self.state == self.IDLE: return
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)
        dw, dh = 500, 340; dx = (W - dw) // 2; dy = (H - dh) // 2
        rr(canvas, dx, dy, dx+dw, dy+dh, SF, r=12, bd=CY)
        if self.state == self.TYPING:
            txc(canvas, "ENROLL NEW PERSON", W//2, dy+36, 0.65, EN, 1, FD)
            if self.face_preview is not None and self.face_preview.size > 0:
                ph = 120; aspect = self.face_preview.shape[1] / max(self.face_preview.shape[0], 1)
                pw = min(int(ph * aspect), 160)
                preview = cv2.resize(self.face_preview, (pw, ph))
                px = W//2 - pw//2; py = dy + 56
                canvas[py:py+ph, px:px+pw] = preview
                cv2.rectangle(canvas, (px-1, py-1), (px+pw+1, py+ph+1), EN, 1)
                name_y = dy + 56 + ph + 30
            else:
                txc(canvas, "No face preview", W//2, dy+120, 0.4, T3); name_y = dy + 150
            tx(canvas, "Name:", dx+40, name_y, 0.5, T2)
            fx1, fy1 = dx+120, name_y-22; fx2, fy2 = dx+dw-40, name_y+8
            rr(canvas, fx1, fy1, fx2, fy2, (30,30,30), r=4, bd=EN)
            tx(canvas, self.name_buf + "|", fx1+8, name_y, 0.5, WH)
            txc(canvas, "Type name and press ENTER to enroll", W//2, dy+dh-60, 0.38, T2)
            txc(canvas, "Press ESC to cancel", W//2, dy+dh-35, 0.35, T3)
        elif self.state == self.RESULT:
            col = EN if self.result_ok else RS
            txc(canvas, "OK" if self.result_ok else "!!", W//2, dy+80, 1.2, col, 2, FD)
            txc(canvas, self.result_msg, W//2, dy+140, 0.55, col, 1)
            if self.result_ok:
                txc(canvas, f"Database: {len(self.face_rec.db_names)} people", W//2, dy+180, 0.4, T2)
            if time.time() - self.result_time > 2.5: self.state = self.IDLE

    @property
    def active(self):
        return self.state != self.IDLE

# ══════════════════════════════════════════════════════════════
# ATTENDANCE
# ══════════════════════════════════════════════════════════════

class AttendanceLog:
    HDR = ["date", "name", "first_seen", "last_seen", "total_dwell_secs", "visit_count"]
    def __init__(self):
        os.makedirs(LOGS_DIR, exist_ok=True)
        self.path = os.path.join(LOGS_DIR, f"attendance_{datetime.now():%Y-%m-%d}.csv")
        self.records = {}
        self._load()
    def _load(self):
        if not os.path.exists(self.path): return
        try:
            with open(self.path) as f:
                for r in csv.DictReader(f):
                    if r.get("date") != f"{datetime.now():%Y-%m-%d}": continue
                    self.records[r["name"]] = {"first_seen": r["first_seen"], "last_seen": r["last_seen"],
                        "total_dwell": float(r.get("total_dwell_secs", 0)), "visits": int(r.get("visit_count", 1))}
        except Exception as e: log.warning("Attendance load: %s", e)
    def mark(self, name, dwell=0.0):
        now_str = f"{datetime.now():%H:%M:%S}"
        if name not in self.records:
            self.records[name] = {"first_seen": now_str, "last_seen": now_str, "total_dwell": dwell, "visits": 1}
            log.info("[ATTENDANCE] %s — first seen at %s", name, now_str)
        else:
            rec = self.records[name]; rec["last_seen"] = now_str; rec["total_dwell"] += dwell; rec["visits"] += 1
    def save(self):
        today = f"{datetime.now():%Y-%m-%d}"
        try:
            with open(self.path, "w", newline="") as f:
                w = csv.writer(f); w.writerow(self.HDR)
                for name, rec in sorted(self.records.items()):
                    w.writerow([today, name, rec["first_seen"], rec["last_seen"],
                                f"{rec['total_dwell']:.1f}", rec["visits"]])
        except Exception as e: log.warning("Attendance save: %s", e)
    def total_present(self): return len(self.records)
    def get_recent(self, n=20):
        return sorted(self.records.items(), key=lambda x: x[1]["last_seen"], reverse=True)[:n]
    def reset(self): self.records.clear()

# ══════════════════════════════════════════════════════════════
# CSV / TIMELINE / ANALYTICS (original)
# ══════════════════════════════════════════════════════════════

class CSVLog:
    HDR = ["date","entry_time","exit_time","dwell_seconds","person_id","name","hour","period"]
    def __init__(self):
        os.makedirs(LOGS_DIR, exist_ok=True)
        self.path = os.path.join(LOGS_DIR, f"session_{datetime.now():%Y-%m-%d}.csv")
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="") as f: csv.writer(f).writerow(self.HDR)
    def write(self, pid, t_in, t_out, dwell, name="unknown"):
        d = datetime.fromtimestamp(t_in); h = d.hour
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([f"{d:%Y-%m-%d}", f"{d:%H:%M:%S}",
                f"{datetime.fromtimestamp(t_out):%H:%M:%S}", f"{dwell:.1f}",
                pid, name, f"{d:%H}:00",
                "Morning" if h<12 else ("Afternoon" if h<17 else "Evening")])
    def load(self):
        v, hr = [], defaultdict(int)
        if not os.path.exists(self.path): return v, hr
        today = f"{datetime.now():%Y-%m-%d}"
        try:
            with open(self.path) as f:
                for r in csv.DictReader(f):
                    if r.get("date") != today: continue
                    d = float(r["dwell_seconds"])
                    v.append({"id": r.get("person_id","?"), "entry": r.get("entry_time",""),
                              "dwell": d, "name": r.get("name", "unknown")})
                    hk = r.get("hour","");
                    if hk: hr[hk] += 1
        except Exception as e: log.warning("CSV load: %s", e)
        return v, hr

class Timeline:
    def __init__(self):
        self.hourly = defaultdict(int); self.ev = deque(maxlen=500)
    def add(self, pid, ts):
        d = datetime.fromtimestamp(ts)
        self.hourly[f"{d:%H}:00"] += 1; self.ev.appendleft((ts, pid, f"{d:%H:%M:%S}"))
    def peak(self):
        if not self.hourly: return None, 0
        h = max(self.hourly, key=self.hourly.get); return h, self.hourly[h]
    def quiet(self):
        if not self.hourly: return None, 0
        h = min(self.hourly, key=self.hourly.get); return h, self.hourly[h]
    def status(self):
        c = time.time() - 3600; n = sum(1 for t,_,_ in self.ev if t >= c)
        if n >= 10: return "BUSY", CB
        if n <= 3: return "QUIET", CQ
        return "MODERATE", CM
    def restore(self, h):
        for k, v in h.items(): self.hourly[k] += v
    def reset(self): self.hourly.clear(); self.ev.clear()

class Analytics:
    def __init__(self, csv_log, tl):
        self.csv = csv_log; self.tl = tl; self.dw = []; self.vlog = deque(maxlen=50)
    def add(self, pid, t_in, t_out, dwell, name="unknown"):
        self.dw.append(dwell); self.csv.write(pid, t_in, t_out, dwell, name)
        self.tl.add(pid, t_in)
        self.vlog.appendleft({"id": pid, "entry": f"{datetime.fromtimestamp(t_in):%H:%M:%S}",
                              "dwell": dwell, "name": name})
    def restore(self, visits, hourly):
        for v in visits: self.dw.append(v["dwell"]); self.vlog.append(v)
        self.tl.restore(hourly)
    def total(self): return len(self.dw)
    def longest(self): return max(self.dw) if self.dw else None
    def shortest(self): return min(self.dw) if self.dw else None
    def average(self): return sum(self.dw)/len(self.dw) if self.dw else None
    def dist(self):
        b = {"<10s":0,"10-20s":0,"20-30s":0,"30-60s":0,"60s+":0}
        for d in self.dw:
            if d<10: b["<10s"]+=1
            elif d<20: b["10-20s"]+=1
            elif d<30: b["20-30s"]+=1
            elif d<60: b["30-60s"]+=1
            else: b["60s+"]+=1
        return b
    def reset(self): self.dw.clear(); self.vlog.clear(); self.tl.reset()

# ══════════════════════════════════════════════════════════════
# ZONE TRACKER (original + face recognition in background thread)
# ══════════════════════════════════════════════════════════════

class ZoneTracker:
    def __init__(self, face_rec=None, attendance=None):
        self.state = {}
        self.prev_ids = set()
        self.face_rec = face_rec
        self.attendance = attendance
        self._face_busy = False

    def _bg_face(self, tid, crop, frame_num):
        try:
            name, conf = self.face_rec.recognize(crop)
            if tid in self.state:
                s = self.state[tid]
                s['last_face_frame'] = frame_num
                s['face_attempts'] += 1
                if name and name != 'unknown':
                    s['name'] = name; s['confidence'] = conf
                    log.info("[FACE] #%d identified as '%s' (%.2f)", tid, name, conf)
                    if self.attendance: self.attendance.mark(name)
        finally:
            self._face_busy = False

    def update(self, track_ids, boxes, zone, now, analytics, frame=None, frame_num=0, masks=None):
        zx1, zy1, zx2, zy2 = zone
        current_ids = set(); tracks = {}
        if masks is None: masks = [None] * len(track_ids)
        for tid, box, mask in zip(track_ids, boxes, masks):
            current_ids.add(tid)
            if tid not in self.state:
                self.state[tid] = {'zone_t': None, 'dwell': 0.0, 'counted': False,
                                   'name': 'unknown', 'confidence': 0.0,
                                   'last_face_frame': -999, 'face_attempts': 0}
            s = self.state[tid]
            iz = overlap(box, zx1, zy1, zx2, zy2) >= 0.50
            # Face recognition — runs in background thread, never blocks main loop
            if (self.face_rec and self.face_rec.enabled and frame is not None
                    and not self._face_busy and s['name'] == 'unknown'
                    and (frame_num - s['last_face_frame']) >= FACE_RECHECK
                    and s['face_attempts'] < 60):
                x1, y1, x2, y2_box = box
                fh, fw = frame.shape[:2]
                pad_x = int((x2 - x1) * 0.1); pad_y = int((y2_box - y1) * 0.05)
                crop = frame[max(0, y1-pad_y):min(fh, y2_box+pad_y),
                             max(0, x1-pad_x):min(fw, x2+pad_x)].copy()
                self._face_busy = True
                threading.Thread(target=self._bg_face, args=(tid, crop, frame_num), daemon=True).start()
            if iz:
                if s['zone_t'] is None: s['zone_t'] = now
                s['dwell'] = now - s['zone_t']
                if not s['counted'] and s['dwell'] >= DWELL_SECS:
                    s['counted'] = True; log.info("[COUNT] #%d (%s)", tid, s['name'])
            else:
                if s['zone_t'] is not None and s['dwell'] >= MIN_DWELL:
                    analytics.add(tid, s['zone_t'], now, s['dwell'], s['name'])
                    if self.attendance and s['name'] != 'unknown': self.attendance.mark(s['name'], s['dwell'])
                s['zone_t'] = None; s['dwell'] = 0.0; s['counted'] = False
            tracks[tid] = {'box': box, 'in_zone': iz, 'dwell': s['dwell'],
                           'counted': s['counted'], 'mask': mask,
                           'name': s['name'], 'confidence': s['confidence']}
        for tid in self.prev_ids - current_ids:
            if tid in self.state:
                s = self.state[tid]
                if s['zone_t'] is not None and s['dwell'] >= MIN_DWELL:
                    analytics.add(tid, s['zone_t'], now, s['dwell'], s['name'])
                    if self.attendance and s['name'] != 'unknown': self.attendance.mark(s['name'], s['dwell'])
                del self.state[tid]
        self.prev_ids = current_ids; return tracks

    def in_zone_count(self, tracks):
        return sum(1 for t in tracks.values() if t['in_zone'])
    def reset(self):
        self.state.clear(); self.prev_ids.clear()

# ── Draggable Zone (original) ──
class DragZone:
    def __init__(self, x1f, y1f, x2f, y2f):
        self.x1f, self.y1f = x1f, y1f; self.x2f, self.y2f = x2f, y2f
        self.dragging = None
        self.cam_ox, self.cam_oy = 0, 0; self.cam_w, self.cam_h = 1, 1
    def set_cam_rect(self, ox, oy, cw, ch, fw, fh):
        self.cam_ox, self.cam_oy = ox, oy; self.cam_w, self.cam_h = cw, ch
    def zone_px(self, fw, fh):
        return (int(self.x1f*fw), int(self.y1f*fh), int(self.x2f*fw), int(self.y2f*fh))
    def _screen_to_frac(self, sx, sy):
        cx = (sx - self.cam_ox) / self.cam_w; cy = (sy - self.cam_oy) / self.cam_h
        return max(0.02, min(0.98, cx)), max(0.02, min(0.98, cy))
    def _corner_screen(self):
        def f2s(fx, fy):
            return (int(self.cam_ox + fx * self.cam_w), int(self.cam_oy + fy * self.cam_h))
        return {'tl': f2s(self.x1f, self.y1f), 'tr': f2s(self.x2f, self.y1f),
                'bl': f2s(self.x1f, self.y2f), 'br': f2s(self.x2f, self.y2f)}
    def on_down(self, sx, sy):
        corners = self._corner_screen()
        for name, (cx, cy) in corners.items():
            if abs(sx - cx) < HANDLE_R * 2 and abs(sy - cy) < HANDLE_R * 2:
                self.dragging = name; return True
        return False
    def on_move(self, sx, sy):
        if self.dragging is None: return
        fx, fy = self._screen_to_frac(sx, sy); d = self.dragging
        if 'l' in d: self.x1f = min(fx, self.x2f - 0.05)
        if 'r' in d: self.x2f = max(fx, self.x1f + 0.05)
        if 't' in d: self.y1f = min(fy, self.y2f - 0.05)
        if 'b' in d: self.y2f = max(fy, self.y1f + 0.05)
    def on_up(self): self.dragging = None
    def draw_handles(self, canvas):
        corners = self._corner_screen()
        for name, (cx, cy) in corners.items():
            col = WH if self.dragging == name else CY
            cv2.circle(canvas, (cx, cy), HANDLE_R, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), HANDLE_R, BD, 1, cv2.LINE_AA)

def overlap(box, zx1, zy1, zx2, zy2):
    x1,y1,x2,y2 = box
    ox = max(0, min(x2,zx2)-max(x1,zx1)); oy = max(0, min(y2,zy2)-max(y1,zy1))
    return (ox*oy)/((x2-x1)*(y2-y1)+1e-6)

# ── Header (original) ──
def make_header():
    hdr = np.zeros((HDR, LEFT, 3), dtype=np.uint8); hdr[:] = HBG
    cv2.line(hdr, (0, HDR-1), (LEFT, HDR-1), BD, 1)
    cx, cy = PAD + 22, 24
    pts = np.array([(cx,cy-20),(cx-16,cy-16),(cx-16,cy+8),(cx-12,cy+14),
                    (cx,cy+20),(cx+12,cy+14),(cx+16,cy+8),(cx+16,cy-16)], np.int32)
    cv2.fillPoly(hdr, [pts], CY)
    pts2 = np.array([(cx,cy-16),(cx-12,cy-13),(cx-12,cy+6),(cx-9,cy+11),
                     (cx,cy+16),(cx+9,cy+11),(cx+12,cy+6),(cx+12,cy-13)], np.int32)
    cv2.fillPoly(hdr, [pts2], HBG)
    cv2.ellipse(hdr, (cx, cy), (8,5), 0, 0, 360, CY, 1, cv2.LINE_AA)
    cv2.circle(hdr, (cx, cy), 3, CY, -1, cv2.LINE_AA)
    cv2.circle(hdr, (cx, cy), 1, HBG, -1)
    tx(hdr, "SENTINEL", PAD+46, 36, 0.72, CY, 2, FD)
    (tw,_),_ = cv2.getTextSize("SENTINEL", FD, 0.72, 2)
    tx(hdr, "IQ", PAD+50+tw, 36, 0.72, WH, 2, FD)
    tx(hdr, "LIVE", LEFT-56, 35, 0.42, GI, 1)
    cv2.circle(hdr, (LEFT-70, 30), 6, GI, -1)
    return hdr

# ── Render camera (original + name labels) ──
def render_cam(canvas, hdr, frame, tracks, dz, nz, fps):
    fh, fw = frame.shape[:2]; zone = dz.zone_px(fw, fh)
    zx1, zy1, zx2, zy2 = zone; cl = 25
    for cx, cy in [(zx1,zy1),(zx2,zy1),(zx1,zy2),(zx2,zy2)]:
        dx = cl if cx == zx1 else -cl; dy = cl if cy == zy1 else -cl
        cv2.line(frame, (cx,cy), (cx+dx,cy), ZC, 2, cv2.LINE_AA)
        cv2.line(frame, (cx,cy), (cx,cy+dy), ZC, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (ZC[0]//3, ZC[1]//3, ZC[2]//3), 1)
    cv2.putText(frame, f"{nz} in zone", (zx1+8, zy1+22), FN, 0.45, WH, 1, cv2.LINE_AA)
    if dz.dragging:
        cv2.putText(frame, "DRAG TO RESIZE ZONE", (zx1+8, zy2-10), FN, 0.35, ZC, 1, cv2.LINE_AA)
    for tid, t in tracks.items():
        x1,y1,x2,y2 = t['box']; iz = t['in_zone']; d = t['dwell']
        name = t.get('name', 'unknown'); is_recognized = name != 'unknown'
        col = GD if t['counted'] else (GI if iz else GO)
        mask = t.get('mask')
        if mask is not None and len(mask) >= 3:
            pts = mask.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], True, col, 2, cv2.LINE_AA)
        else:
            c = 14
            for bx,by in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
                cv2.line(frame, (bx,by), (bx+(c if bx==x1 else -c), by), col, 2, cv2.LINE_AA)
                cv2.line(frame, (bx,by), (bx, by+(c if by==y1 else -c)), col, 2, cv2.LINE_AA)
        if is_recognized:
            conf_pct = int(t.get('confidence', 0) * 100)
            if t['counted']: lt = f"{name} ({conf_pct}%) {d:.0f}s COUNTED"
            elif iz: lt = f"{name} ({conf_pct}%) {d:.0f}s"
            else: lt = f"{name} ({conf_pct}%)"
            (tw2, th2), _ = cv2.getTextSize(lt, FN, 0.38, 1)
            tag_y = max(y1-6, 16)
            cv2.rectangle(frame, (x1+2, tag_y-th2-4), (x1+6+tw2, tag_y+4), (0,0,0), -1)
            cv2.putText(frame, lt, (x1+4, tag_y), FN, 0.38, FC, 1, cv2.LINE_AA)
        else:
            if t['counted']: lt = f"#{tid} {d:.0f}s COUNTED"
            elif iz: lt = f"#{tid} {d:.0f}s {min(d/DWELL_SECS*100,100):.0f}%"
            else: lt = f"#{tid}"
            cv2.putText(frame, lt, (x1+4, max(y1-6, 16)), FN, 0.38, col, 1, cv2.LINE_AA)
        if iz and not t['counted']:
            ac = ((x1+x2)//2, y2+16); p = min(d/DWELL_SECS, 1.0)
            cv2.ellipse(frame, ac, (14,14), -90, 0, 360, (40,40,40), 2, cv2.LINE_AA)
            cv2.ellipse(frame, ac, (14,14), -90, 0, int(360*p), col, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, fh-30), (fw, fh), (0,0,0), -1)
    cv2.putText(frame, f"{datetime.now():%H:%M:%S}", (8, fh-10), FN, 0.44, WH, 1, cv2.LINE_AA)
    txr(frame, f"FPS {fps:.0f}", fw-8, fh-10, 0.38, T2)
    canvas[0:HDR, 0:LEFT] = hdr
    tx(canvas, f"{datetime.now():%a %d %b %Y}", LEFT-240, 35, 0.40, T3)
    cy_start = HDR + PAD; aw, ah = LEFT - PAD*2, H - cy_start - PAD
    sc = min(aw/fw, ah/fh); nw, nh = int(fw*sc), int(fh*sc)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    fx, fy = (LEFT-nw)//2, cy_start + (ah-nh)//2
    canvas[fy:fy+nh, fx:fx+nw] = resized
    dz.set_cam_rect(fx, fy, nw, nh, fw, fh); dz.draw_handles(canvas)

# ── Render side panel (original + attendance) ──
def render_side(canvas, an, tl, btn, mx, my, attendance=None, face_rec=None, enroll_btn=None):
    sx = LEFT; cw = SIDE - PAD*2; x1, x2 = sx+PAD, W-PAD
    cv2.rectangle(canvas, (sx,0), (W,H), BG, -1)
    cv2.line(canvas, (sx,0), (sx,H), BD, 1)
    cv2.rectangle(canvas, (sx,0), (W,HDR), HBG, -1)
    cv2.line(canvas, (sx,HDR), (W,HDR), BD, 1)
    tx(canvas, "ANALYTICS", sx+PAD, 36, 0.60, WH, 1, FD)
    txr(canvas, f"{datetime.now():%H:%M:%S}", W-60, 36, 0.45, CY)
    cr = CLOSE_R; hov = cr[0]<=mx<=cr[2] and cr[1]<=my<=cr[3]
    xc = RS if hov else T3
    cv2.line(canvas, (cr[0]+10,cr[1]+10), (cr[2]-10,cr[3]-10), xc, 2, cv2.LINE_AA)
    cv2.line(canvas, (cr[2]-10,cr[1]+10), (cr[0]+10,cr[3]-10), xc, 2, cv2.LINE_AA)
    y = HDR + PAD; avg = an.average(); st, sc = tl.status(); bh, bc = tl.peak()
    has_face = face_rec and face_rec.enabled
    if has_face:
        gap, mc = 6, 4; mw = (cw-gap*(mc-1))//mc; mh = 70
        att_count = attendance.total_present() if attendance else 0
        metrics1 = [("VISITORS", str(an.total()), WH, CY), ("AVG DWELL", fmts(avg), CY, CY),
                     ("STATUS", st, sc, sc), ("PRESENT", str(att_count), FC, FC)]
    else:
        gap, mc = 8, 3; mw = (cw-gap*(mc-1))//mc; mh = 70
        metrics1 = [("VISITORS", str(an.total()), WH, CY), ("AVG DWELL", fmts(avg), CY, CY),
                     ("STATUS", st, sc, sc)]
    for i, (t, v, vc, ac) in enumerate(metrics1):
        mx2 = x1+i*(mw+gap); crd(canvas, mx2, y, mx2+mw, y+mh, SF)
        cv2.line(canvas, (mx2+4,y+12), (mx2+4,y+mh-12), ac, 2, cv2.LINE_AA)
        tx(canvas, t, mx2+14, y+22, 0.32, T3); tx(canvas, v, mx2+14, y+mh-14, 0.65, vc, 1, FD)
    y += mh+PAD
    gap2, mc2r = 8, 3; mw2 = (cw-gap2*(mc2r-1))//mc2r
    for i, (t, v, vc, ac) in enumerate([("LONGEST", fmts(an.longest()), GR, GR),
        ("SHORTEST", fmts(an.shortest()), RS, RS), ("BUSIEST", f"{bh} ({bc})" if bh else "--", CY2, CY2)]):
        mx2 = x1+i*(mw2+gap2); crd(canvas, mx2, y, mx2+mw2, y+mh, SF)
        cv2.line(canvas, (mx2+4,y+12), (mx2+4,y+mh-12), ac, 2, cv2.LINE_AA)
        tx(canvas, t, mx2+14, y+22, 0.32, T3); tx(canvas, v, mx2+14, y+mh-14, 0.65, vc, 1, FD)
    y += mh+PAD
    if has_face and attendance:
        tx(canvas, "ATTENDANCE LOG", x1, y+14, 0.38, FC)
        txr(canvas, f"{attendance.total_present()} people", x2, y+14, 0.32, T2)
        y += 22; ah2 = 120; crd(canvas, x1, y, x2, y+ah2, SF)
        recent = attendance.get_recent(4)
        for i, (name, rec) in enumerate(recent):
            ry = y + 8 + i * 26
            if ry + 20 > y + ah2: break
            cv2.circle(canvas, (x1+16, ry+8), 4, FC, -1, cv2.LINE_AA)
            tx(canvas, name, x1+28, ry+14, 0.36, WH)
            tx(canvas, f"In: {rec['first_seen']}", x1+180, ry+14, 0.30, T2)
            tx(canvas, f"Last: {rec['last_seen']}", x1+300, ry+14, 0.30, T2)
            tx(canvas, f"{rec['visits']}x", x1+430, ry+14, 0.30, CY)
        if not recent: txc(canvas, "No faces recognized yet", (x1+x2)//2, y+ah2//2+6, 0.38, T3)
        y += ah2 + PAD
    # Hourly chart
    tx(canvas, "HOURLY FOOTFALL", x1, y+14, 0.38, T2)
    y += 22; ch = 110 if has_face else 130; crd(canvas, x1, y, x2, y+ch, SF)
    nh2 = datetime.now().hour; hrs = [(nh2-11+i)%24 for i in range(12)]
    cts = [tl.hourly.get(f"{h:02d}:00",0) for h in hrs]
    mc2 = max(cts) if any(c>0 for c in cts) else 1
    bw = (cw-20)//12; ct2 = y+10; cb2 = y+ch-22; bh2 = cb2-ct2
    for gi in range(4): cv2.line(canvas, (x1+10, ct2+bh2*gi//3), (x2-10, ct2+bh2*gi//3), (30,30,30), 1)
    for i,(h,c) in enumerate(zip(hrs, cts)):
        bx = x1+10+i*bw
        if c > 0:
            bht = max(int(c/mc2*bh2*0.85), 4); pk = c == max(cts) and c > 0
            rr(canvas, bx+4, cb2-bht, bx+bw-4, cb2, CY if pk else SF2, r=3)
            txc(canvas, str(c), bx+bw//2, max(cb2-bht-5, ct2+12), 0.30, WH if pk else T2)
        txc(canvas, f"{h:02d}", bx+bw//2, cb2+16, 0.28, T3)
    y += ch+PAD
    # Dwell distribution
    tx(canvas, "DWELL DISTRIBUTION", x1, y+14, 0.38, T2)
    y += 22; dh = 90 if has_face else 120; crd(canvas, x1, y, x2, y+dh, SF)
    dist = an.dist(); bks = list(dist.items())
    mdv = max(v for _,v in bks) if any(v>0 for _,v in bks) else 1
    dcs = [RS, GO, GI, CY, GD]; dbw = cw//len(bks)
    bt, bb = y+14, y+dh-34; bhh = bb-bt
    for i,(lt,vl) in enumerate(bks):
        bx = x1+i*dbw
        if vl > 0:
            bph = max(int(vl/mdv*bhh*0.85), 4)
            rr(canvas, bx+8, bb-bph, bx+dbw-8, bb, dcs[i], r=3)
            txc(canvas, str(vl), bx+dbw//2, bb-bph-6, 0.34, WH)
        txc(canvas, lt, bx+dbw//2, y+dh-10, 0.32, T2)
    y += dh+PAD
    # Visit log
    tx(canvas, "VISIT LOG", x1, y+14, 0.40, T2)
    txr(canvas, os.path.basename(an.csv.path), x2, y+14, 0.30, T3)
    y += 22; hh = 26; crd(canvas, x1, y, x2, y+hh, SF2)
    if has_face:
        for ht, hx in [("NAME",10),("ENTRY",120),("DWELL",200),("STATUS",280),("PERIOD",380)]:
            tx(canvas, ht, x1+hx, y+18, 0.30, CY)
    else:
        for ht, hx in [("ID",10),("ENTRY",60),("DWELL",160),("STATUS",240),("PERIOD",360)]:
            tx(canvas, ht, x1+hx, y+18, 0.30, CY)
    y += hh+2; rh = 28; mr = (H-y-60)//rh; vs = list(an.vlog)[:mr]
    for i, v in enumerate(vs):
        ry = y+i*rh
        cv2.rectangle(canvas, (x1,ry), (x2,ry+rh-2), SF if i%2==0 else (12,12,12), -1)
        d = v['dwell']; st2,sc2 = ("LONG",CY2) if d>=60 else (("COUNTED",GI) if d>=20 else ("SHORT",RS))
        try:
            hv = int(v['entry'].split(":")[0])
            tod = "Morning" if hv<12 else ("Afternoon" if hv<17 else "Evening")
        except: tod = ""
        vname = v.get('name', 'unknown')
        if has_face:
            name_display = vname if vname != 'unknown' else f"#{v['id']}"
            name_col = FC if vname != 'unknown' else T1
            cv2.circle(canvas, (x1+282, ry+rh//2), 3, sc2, -1, cv2.LINE_AA)
            for rt,rx,rc in [(name_display,10,name_col),(v['entry'],120,T2),
                             (fmts(d),200,T1),(st2,294,sc2),(tod,380,T3)]:
                tx(canvas, rt, x1+rx, ry+19, 0.32, rc)
        else:
            cv2.circle(canvas, (x1+242, ry+rh//2), 3, sc2, -1, cv2.LINE_AA)
            for rt,rx,rc in [(f"#{v['id']}",10,T1),(v['entry'],60,T2),
                             (fmts(d),160,T1),(st2,254,sc2),(tod,360,T3)]:
                tx(canvas, rt, x1+rx, ry+19, 0.32, rc)
    if not vs: txc(canvas, "No visits yet — stand in zone for 20s+", (x1+x2)//2, y+40, 0.42, T3)
    btn.pos(W-btn.W-PAD, H-btn.H-PAD); btn.draw(canvas)
    if enroll_btn:
        enroll_btn.pos(W-btn.W-enroll_btn.W-PAD*2-8, H-enroll_btn.H-PAD); enroll_btn.draw(canvas)

class Btn:
    W, H = 140, 38
    def __init__(self, label="RESET SESSION", accent=RS):
        self.hov = False; self.r = (0,0,self.W,self.H); self.label = label; self.accent = accent
    def pos(self, x, y): self.r = (x, y, x+self.W, y+self.H)
    def hover(self, mx, my):
        x1,y1,x2,y2 = self.r; self.hov = x1<=mx<=x2 and y1<=my<=y2
    def hit(self, mx, my):
        x1,y1,x2,y2 = self.r; return x1<=mx<=x2 and y1<=my<=y2
    def draw(self, c):
        x1,y1,x2,y2 = self.r
        rr(c, x1, y1, x2, y2, SF2 if self.hov else SF, r=8, bd=self.accent if self.hov else BD)
        t = self.label; (tw,th),_ = cv2.getTextSize(t, FN, 0.42, 1)
        cv2.putText(c, t, (x1+(self.W-tw)//2, y1+(self.H+th)//2), FN, 0.42,
                    self.accent if self.hov else T2, 1, cv2.LINE_AA)

# ══════════════════════════════════════════════════════════════
# CAMERA — exactly the original code
# ══════════════════════════════════════════════════════════════

class CamThread:
    """Reads camera in a background thread so V4L2 buffer never times out.
    Uses lock-free frame swap to avoid GIL contention with YOLO inference."""
    def __init__(self, cap):
        self._cap = cap
        self._latest = [None]  # single-element list as atomic swap target
        self._alive = True
        for _ in range(10):
            ok, f = self._cap.read()
            if ok and f is not None:
                self._latest[0] = f; break
            time.sleep(0.05)
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
    def _run(self):
        while self._alive:
            ok, f = self._cap.read()
            if ok and f is not None:
                self._latest[0] = f  # atomic reference swap, no lock needed
            else:
                time.sleep(0.01)
    def read(self):
        f = self._latest[0]
        if f is not None:
            return True, f.copy()
        return False, None
    def isOpened(self):
        return self._cap.isOpened() and self._latest[0] is not None
    def get(self, p):
        return self._cap.get(p)
    def release(self):
        self._alive = False
        self._t.join(timeout=2)
        try: self._cap.release()
        except: pass

def open_cam(src):
    if src is None: src = '/dev/video0'
    if src.startswith(("rtsp://","http://","https://")):
        c = cv2.VideoCapture(src)
    elif src.startswith("/dev/") or src.isdigit():
        d = int(src) if src.isdigit() else src
        c = cv2.VideoCapture(d, cv2.CAP_V4L2)
        c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        c.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        c = cv2.VideoCapture(src)
    return CamThread(c), src

# ══════════════════════════════════════════════════════════════
# MAIN — original main loop, untouched camera logic
# ══════════════════════════════════════════════════════════════

def main():
    _quit = [False]
    def _sig(*_): _quit[0] = True
    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    setup_log()
    p = argparse.ArgumentParser()
    p.add_argument("--source", "-s", default=None)
    p.add_argument("--model", "-m", default=MODEL_PATH)
    p.add_argument("--no-face", action="store_true")
    p.add_argument("--face-threshold", type=float, default=FACE_THRESHOLD)
    p.add_argument("--enroll", action="store_true")
    args = p.parse_args()

    face_rec = FaceRecognizer(FACES_DIR, FACE_DB_PATH, threshold=args.face_threshold)
    if not args.no_face:
        log.info("Initializing face recognition...")
        face_rec.init()
    if args.enroll:
        log.info("Enrollment complete."); return

    if not os.path.exists(args.model): log.error("No model: %s", args.model); sys.exit(1)
    if not torch.cuda.is_available(): log.error("No CUDA"); sys.exit(1)

    WIN = "SENTINEL IQ"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, W, H)
    cv2.moveWindow(WIN, 0, 0)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    dz = DragZone(ZONE_X1, ZONE_Y1, ZONE_X2, ZONE_Y2)
    mx, my, clicked, close = [0], [0], [False], [False]
    def on_mouse(ev, x, y, fl, p):
        mx[0], my[0] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN: dz.on_down(x, y)
        elif ev == cv2.EVENT_MOUSEMOVE:
            if dz.dragging: dz.on_move(x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            if dz.dragging: dz.on_up()
            else:
                cr = CLOSE_R
                if cr[0]<=x<=cr[2] and cr[1]<=y<=cr[3]: close[0] = True
                else: clicked[0] = True
    cv2.setMouseCallback(WIN, on_mouse)

    splash = np.zeros((H, W, 3), dtype=np.uint8)
    txc(splash, "SENTINEL IQ", W//2, H//2-20, 1.3, WH, 2, FD)
    txc(splash, "Loading...", W//2, H//2+30, 0.5, T2)
    if face_rec.enabled:
        txc(splash, f"Face recognition: {len(face_rec.db_names)} people enrolled", W//2, H//2+65, 0.45, FC)
    cv2.imshow(WIN, splash); cv2.waitKey(1)

    log.info("GPU: %s", torch.cuda.get_device_name(0))
    model = YOLO(args.model)
    log.info("Model loaded: %s", args.model)

    cap, cam = open_cam(args.source)
    if not cap.isOpened(): log.error("No camera: %s", cam); sys.exit(1)
    atexit.register(lambda: cap.release())
    log.info("Camera: %s %dx%d", cam, int(cap.get(3)), int(cap.get(4)))

    hdr = make_header()
    csvl = CSVLog(); tl = Timeline(); an = Analytics(csvl, tl)
    sv, sh = csvl.load()
    if sv: an.restore(sv, sh); log.info("Restored %d visits", len(sv))

    attendance = AttendanceLog()
    zt = ZoneTracker(face_rec=face_rec, attendance=attendance)
    btn = Btn()
    enroll_btn = Btn(label="ENROLL FACE", accent=EN) if face_rec.enabled else None
    enroll_ui = EnrollUI(face_rec) if face_rec.enabled else None
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    prev_t = time.time(); fps = 0.0; fails = 0; frame_num = 0
    save_interval = 60
    log.info("Running — Q/Esc quit | R reset | E enroll face | X close")
    log.info("Tracker: ByteTrack (YOLO built-in)")
    if face_rec.enabled:
        log.info("Face recognition: ON (%d enrolled, threshold=%.2f)",
                 len(face_rec.db_names), face_rec.threshold)

    # ── MAIN LOOP ──
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            fails += 1
            if fails > 300: log.error("Camera lost"); break
            time.sleep(0.01); continue
        fails = 0
        now = time.time(); dt = max(now-prev_t, 1e-4); prev_t = now
        fps = 0.1*(1.0/dt) + 0.9*fps
        fh, fw = frame.shape[:2]
        zone = dz.zone_px(fw, fh)

        res = model.track(source=frame, conf=CONF, imgsz=IMG_SIZE,
                          device="cuda:0", classes=[0], persist=True,
                          tracker="bytetrack.yaml", verbose=False)

        track_ids = []; boxes = []; masks_xy = []
        if res and res[0].boxes is not None and res[0].boxes.id is not None:
            seg_masks = res[0].masks
            for idx, box in enumerate(res[0].boxes):
                track_ids.append(int(box.id[0]))
                boxes.append(tuple(map(int, box.xyxy[0].tolist())))
                if seg_masks is not None and idx < len(seg_masks.xy):
                    masks_xy.append(seg_masks.xy[idx])
                else: masks_xy.append(None)

        tracks = zt.update(track_ids, boxes, zone, now, an,
                          frame=frame, frame_num=frame_num, masks=masks_xy)
        nz = zt.in_zone_count(tracks)

        canvas[:] = 0
        render_cam(canvas, hdr, frame, tracks, dz, nz, fps)
        btn.hover(mx[0], my[0])
        if enroll_btn: enroll_btn.hover(mx[0], my[0])
        render_side(canvas, an, tl, btn, mx[0], my[0],
                   attendance=attendance, face_rec=face_rec, enroll_btn=enroll_btn)
        if enroll_ui and enroll_ui.active:
            enroll_ui.draw(canvas)
        cv2.imshow(WIN, canvas)
        key = cv2.waitKey(1) & 0xFF

        if enroll_ui and enroll_ui.active:
            enroll_ui.handle_key(key)
        else:
            if key == ord('q') or key == 27 or close[0] or _quit[0]: break
            if key == ord('r'):
                zt.reset(); an.reset(); attendance.reset(); log.info("Reset")
            if key == ord('e') and enroll_ui:
                enroll_ui.start(frame)
            if clicked[0]:
                if btn.hit(mx[0], my[0]):
                    zt.reset(); an.reset(); attendance.reset(); log.info("Reset")
                elif enroll_btn and enroll_btn.hit(mx[0], my[0]) and enroll_ui:
                    enroll_ui.start(frame)
                clicked[0] = False

        frame_num += 1
        if frame_num % save_interval == 0: attendance.save()

    cap.release(); cv2.destroyAllWindows(); cv2.waitKey(1)
    attendance.save()
    bh, bc = tl.peak()
    log.info("=" * 40)
    log.info("VISITORS: %d | AVG: %s | LONGEST: %s", an.total(), fmts(an.average()), fmts(an.longest()))
    if bh: log.info("BUSIEST: %s (%s)", bh, bc)
    if attendance.total_present() > 0:
        log.info("ATTENDANCE: %d people recognized", attendance.total_present())
        for name, rec in attendance.get_recent(10):
            log.info("  %s — arrived %s, last seen %s, %d visits",
                     name, rec["first_seen"], rec["last_seen"], rec["visits"])
    log.info("CSV: %s", csvl.path)
    log.info("Attendance: %s", attendance.path)
    log.info("=" * 40)

if __name__ == "__main__":
    main()
