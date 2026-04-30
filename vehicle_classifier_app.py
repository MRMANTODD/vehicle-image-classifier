"""
Vehicle Classifier — Desktop GUI App
--------------------------------------
Supports both the generic ImageNet model AND your custom trained model.

Requirements:
    py -3.12 -m pip install opencv-python tensorflow numpy Pillow

Run:
    py -3.12 vehicle_classifier_app.py
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tkinter as tk
from tkinter import filedialog
import threading
import sys


def resource_path(filename):
    """Find bundled files when running as a PyInstaller .exe."""
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, filename)
    return os.path.join(os.path.abspath("."), filename)

try:
    from PIL import Image, ImageTk
except ImportError:
    print("Pillow not found. Run: py -3.12 -m pip install Pillow")
    sys.exit(1)

try:
    import cv2
    import numpy as np
except ImportError:
    print("OpenCV/NumPy not found. Run: py -3.12 -m pip install opencv-python numpy")
    sys.exit(1)

# ── Custom model config ───────────────────────────────────────────────────────
def _find_model():
    for name in ("vehicle_model.keras", "vehicle_model.h5"):
        path = resource_path(name)
        if os.path.exists(path):
            return path
    return None

_model_path = _find_model()
USE_CUSTOM_MODEL    = _model_path is not None
CUSTOM_MODEL_PATH   = _model_path or resource_path("vehicle_model.keras")
CUSTOM_CLASSES_PATH = resource_path("class_names.txt")

# ── Colours & Fonts ───────────────────────────────────────────────────────────
BG         = "#0f1117"
CARD       = "#1a1d27"
ACCENT     = "#4f8ef7"
ACCENT2    = "#7c3aed"
TEXT       = "#e8eaf0"
TEXT_MUTED = "#6b7280"
SUCCESS    = "#10b981"
WARNING    = "#f59e0b"
DANGER     = "#ef4444"
BORDER     = "#2a2d3a"

FONT_TITLE  = ("Segoe UI", 22, "bold")
FONT_SUB    = ("Segoe UI", 11)
FONT_LABEL  = ("Segoe UI", 10)
FONT_RESULT = ("Segoe UI", 16, "bold")
FONT_CONF   = ("Segoe UI", 13)
FONT_BTN    = ("Segoe UI", 12, "bold")
FONT_SMALL  = ("Segoe UI", 9)
FONT_BADGE  = ("Segoe UI", 8, "bold")

VEHICLE_KEYWORDS = [
    "car", "truck", "bus", "van", "vehicle", "automobile", "cab", "taxi",
    "ambulance", "jeep", "pickup", "sedan", "convertible", "limousine",
    "motorcycle", "motor scooter", "moped", "bicycle", "bike", "trailer",
    "tractor", "bulldozer", "fire engine", "police", "school bus", "minibus",
    "trolleybus", "racing car", "racer", "sports car", "estate car",
    "beach wagon", "moving van", "tow truck", "garbage truck", "go-kart",
]


def is_vehicle(label: str) -> bool:
    label_lower = label.lower().replace("_", " ")
    return any(kw in label_lower for kw in VEHICLE_KEYWORDS)


def vehicle_icon(label: str) -> str:
    label = label.lower()
    if any(k in label for k in ["motorcycle", "scooter", "moped"]):
        return "🏍️"
    if any(k in label for k in ["bus", "minibus", "trolley"]):
        return "🚌"
    if any(k in label for k in ["truck", "pickup", "tow", "garbage", "fire"]):
        return "🚛"
    if "ambulance" in label:
        return "🚑"
    if "police" in label:
        return "🚔"
    if any(k in label for k in ["taxi", "cab"]):
        return "🚕"
    if any(k in label for k in ["sport", "racer", "racing", "corvette", "mustang"]):
        return "🏎️"
    if any(k in label for k in ["van", "minivan", "suv", "rav4", "cr-v", "wrangler"]):
        return "🚐"
    if any(k in label for k in ["tesla", "electric"]):
        return "⚡"
    return "🚗"


class VehicleClassifierApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Vehicle Classifier")
        self.geometry("820x720")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(660, 620)

        self.model         = None
        self.preprocess_fn = None
        self.decode_fn     = None
        self.class_names   = None
        self.model_loaded  = False
        self.using_custom  = False
        self.image_path    = None
        self._photo        = None

        self._build_ui()
        self._load_model_async()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Header
        header = tk.Frame(self, bg=BG, pady=20)
        header.pack(fill="x", padx=32)

        title_row = tk.Frame(header, bg=BG)
        title_row.pack(fill="x")
        tk.Label(title_row, text="Vehicle Classifier",
                 font=FONT_TITLE, bg=BG, fg=TEXT).pack(side="left")

        self.model_badge = tk.Label(title_row, text="  GENERIC MODEL  ",
                                    font=FONT_BADGE, bg=WARNING, fg="#412402",
                                    padx=6, pady=3)
        self.model_badge.pack(side="left", padx=(12, 0), pady=(6, 0))

        tk.Label(header, text="Upload a photo and let AI identify the vehicle",
                 font=FONT_SUB, bg=BG, fg=TEXT_MUTED).pack(anchor="w", pady=(6, 0))

        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=32)

        # Upload zone
        upload_card = tk.Frame(self, bg=CARD)
        upload_card.pack(fill="x", padx=32, pady=16)
        drop = tk.Frame(upload_card, bg=CARD, pady=18, padx=20)
        drop.pack(fill="both")

        tk.Label(drop, text="📁", font=("Segoe UI Emoji", 26),
                 bg=CARD, fg=ACCENT).pack()
        self.upload_label = tk.Label(drop, text="Click to choose an image",
                                     font=FONT_SUB, bg=CARD, fg=TEXT)
        self.upload_label.pack(pady=(6, 2))
        tk.Label(drop, text="JPG, PNG, BMP, WEBP supported",
                 font=FONT_SMALL, bg=CARD, fg=TEXT_MUTED).pack()
        tk.Button(drop, text="Browse Files", font=FONT_BTN,
                  bg=ACCENT, fg="white", activebackground="#3b78e7",
                  activeforeground="white", relief="flat",
                  padx=20, pady=7, cursor="hand2",
                  command=self._browse_file).pack(pady=(12, 0))

        # Analyze button
        self.analyze_btn = tk.Button(
            self, text="⚡  Analyze Vehicle",
            font=FONT_BTN, bg=ACCENT2, fg="white",
            activebackground="#6d28d9", activeforeground="white",
            relief="flat", pady=14, cursor="hand2",
            state="disabled", command=self._analyze
        )
        self.analyze_btn.pack(fill="x", padx=32, pady=(0, 16))

        # Middle: preview + results
        middle = tk.Frame(self, bg=BG)
        middle.pack(fill="both", expand=True, padx=32, pady=(0, 12))
        middle.columnconfigure(0, weight=2)
        middle.columnconfigure(1, weight=3)

        # Preview
        preview_card = tk.Frame(middle, bg=CARD)
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(preview_card, text="PREVIEW", font=FONT_SMALL,
                 bg=CARD, fg=TEXT_MUTED).pack(anchor="w", padx=16, pady=(12, 4))
        self.preview_label = tk.Label(preview_card, bg=CARD, fg=TEXT_MUTED,
                                      text="No image\nselected",
                                      font=FONT_LABEL, width=22, height=11)
        self.preview_label.pack(padx=16, pady=(0, 16))

        # Result
        result_card = tk.Frame(middle, bg=CARD)
        result_card.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        tk.Label(result_card, text="RESULT", font=FONT_SMALL,
                 bg=CARD, fg=TEXT_MUTED).pack(anchor="w", padx=16, pady=(12, 4))

        self.result_icon = tk.Label(result_card, text="—",
                                    font=("Segoe UI Emoji", 34),
                                    bg=CARD, fg=TEXT_MUTED)
        self.result_icon.pack(pady=(10, 4))

        self.result_label = tk.Label(result_card, text="Waiting for image",
                                     font=FONT_RESULT, bg=CARD, fg=TEXT_MUTED,
                                     wraplength=310, justify="center")
        self.result_label.pack(padx=16)

        self.confidence_label = tk.Label(result_card, text="",
                                         font=FONT_CONF, bg=CARD, fg=TEXT_MUTED)
        self.confidence_label.pack(pady=(4, 0))

        # Confidence bar
        bar_frame = tk.Frame(result_card, bg=CARD)
        bar_frame.pack(fill="x", padx=24, pady=(8, 0))
        self.bar_bg = tk.Frame(bar_frame, bg=BORDER, height=8)
        self.bar_bg.pack(fill="x")
        self.bar_bg.pack_propagate(False)
        self.bar_fill = tk.Frame(self.bar_bg, bg=ACCENT, height=8, width=0)
        self.bar_fill.place(x=0, y=0, relheight=1, width=0)

        tk.Label(result_card, text="TOP PREDICTIONS", font=FONT_SMALL,
                 bg=CARD, fg=TEXT_MUTED).pack(anchor="w", padx=16, pady=(16, 4))
        self.pred_frame = tk.Frame(result_card, bg=CARD)
        self.pred_frame.pack(fill="x", padx=16, pady=(0, 16))

        # Status bar
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        status_row = tk.Frame(self, bg=BG, pady=7)
        status_row.pack(fill="x", padx=32)
        self.status_dot = tk.Label(status_row, text="●", font=FONT_SMALL,
                                   bg=BG, fg=WARNING)
        self.status_dot.pack(side="left")
        self.status_var = tk.StringVar(value="Loading AI model...")
        tk.Label(status_row, textvariable=self.status_var,
                 font=FONT_SMALL, bg=BG, fg=TEXT_MUTED).pack(side="left", padx=6)

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model_async(self):
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            import tensorflow as tf

            if USE_CUSTOM_MODEL and os.path.exists(CUSTOM_MODEL_PATH):
                # Load custom trained model
                self.model = tf.keras.models.load_model(CUSTOM_MODEL_PATH)
                with open(CUSTOM_CLASSES_PATH, "r") as f:
                    self.class_names = [l.strip() for l in f.readlines()]
                self.using_custom  = True
                # Auto-detect which preprocess to use based on model
                try:
                    self.preprocess_fn = tf.keras.applications.efficientnet.preprocess_input
                except AttributeError:
                    # Fallback for older TF or if EfficientNet not available
                    self.preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
                self.after(0, lambda: self.model_badge.config(
                    text="  CUSTOM MODEL  ", bg=SUCCESS, fg="#173404"))
            else:
                # Fall back to generic ImageNet model
                from tensorflow.keras.applications import MobileNetV2
                from tensorflow.keras.applications.mobilenet_v2 import (
                    preprocess_input, decode_predictions)
                self.model         = MobileNetV2(weights="imagenet")
                self.preprocess_fn = preprocess_input
                self.decode_fn     = decode_predictions
                self.using_custom  = False

            self.model_loaded = True
            self.after(0, self._on_model_ready)

        except Exception as e:
            self.after(0, lambda: self._set_status(f"Model error: {e}", "error"))

    def _on_model_ready(self):
        mode = "Custom model" if self.using_custom else "Generic model"
        self._set_status(f"{mode} ready — choose an image to begin", "ready")
        if self.image_path:
            self.analyze_btn.config(state="normal")

    # ── File browsing ─────────────────────────────────────────────────────────

    def _browse_file(self):
        path = filedialog.askopenfilename(
            title="Select a vehicle image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tiff"),
                       ("All files", "*.*")]
        )
        if path:
            self.image_path = path
            self._show_preview(path)
            self.upload_label.config(text=os.path.basename(path))
            self._reset_result()
            if self.model_loaded:
                self.analyze_btn.config(state="normal")
                self._set_status("Image loaded — click Analyze", "ready")
            else:
                self._set_status("Image loaded — waiting for model...", "loading")

    def _show_preview(self, path):
        try:
            img = Image.open(path)
            img.thumbnail((210, 170), Image.LANCZOS)
            self._photo = ImageTk.PhotoImage(img)
            self.preview_label.config(image=self._photo, text="", width=0, height=0)
        except Exception:
            self.preview_label.config(image="", text="Preview\nunavailable")

    # ── Inference ─────────────────────────────────────────────────────────────

    def _analyze(self):
        if not self.image_path or not self.model_loaded:
            return
        self.analyze_btn.config(state="disabled", text="⏳  Analyzing...")
        self._set_status("Analyzing image...", "loading")
        self.result_label.config(text="Analyzing...", fg=TEXT_MUTED)
        self.result_icon.config(text="⏳")
        threading.Thread(target=self._run_inference, daemon=True).start()

    def _run_inference(self):
        try:
            img_bgr = cv2.imread(self.image_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            # Get expected input size from the model
            expected_size = self.model.input_shape[1:3]  # (height, width)
            img_res = cv2.resize(img_rgb, (expected_size[1], expected_size[0]))
            img_arr = np.expand_dims(img_res.astype("float32"), axis=0)
            img_pre = self.preprocess_fn(img_arr)
            preds   = self.model.predict(img_pre, verbose=0)

            if self.using_custom:
                results = self._decode_custom(preds)
            else:
                results = self._decode_generic(preds)

            self.after(0, lambda: self._show_results(results))

        except Exception as e:
            self.after(0, lambda: self._set_status(f"Error: {e}", "error"))
            self.after(0, lambda: self.analyze_btn.config(
                state="normal", text="⚡  Analyze Vehicle"))

    def _decode_custom(self, preds):
        """Decode predictions from the custom trained model."""
        scores = preds[0]
        top_indices = np.argsort(scores)[::-1][:5]
        return [(self.class_names[i], float(scores[i])) for i in top_indices]

    def _decode_generic(self, preds):
        """Decode predictions from the generic ImageNet model."""
        decoded = self.decode_fn(preds, top=5)[0]
        return [(lbl.replace("_", " "), float(conf)) for _, lbl, conf in decoded]

    # ── Display results ───────────────────────────────────────────────────────

    def _show_results(self, predictions):
        if self.using_custom:
            # Custom model — all results are vehicles, just show best
            best_label, best_conf = predictions[0]
            conf_pct = best_conf * 100
            color = SUCCESS if conf_pct >= 60 else WARNING
            self.result_label.config(text=best_label, fg=color)
            self.result_icon.config(text=vehicle_icon(best_label))
            self.confidence_label.config(text=f"{conf_pct:.1f}% confidence", fg=color)
            self._set_bar(best_conf, color)
            self._set_status("Vehicle identified!", "ready")
            all_preds = predictions
            highlight_all = True
        else:
            # Generic model — filter for vehicles
            vehicle_preds = [(lbl, conf) for lbl, conf in predictions
                             if is_vehicle(lbl)]
            all_preds = predictions
            highlight_all = False

            if vehicle_preds:
                best_label, best_conf = vehicle_preds[0]
                conf_pct = best_conf * 100
                color = SUCCESS if conf_pct >= 60 else WARNING
                self.result_label.config(text=best_label.title(), fg=color)
                self.result_icon.config(text=vehicle_icon(best_label))
                self.confidence_label.config(
                    text=f"{conf_pct:.1f}% confidence", fg=color)
                self._set_bar(best_conf, color)
                self._set_status("Vehicle identified!", "ready")
            else:
                self.result_label.config(text="No vehicle detected", fg=DANGER)
                self.result_icon.config(text="❓")
                self.confidence_label.config(
                    text="Try a clearer image", fg=TEXT_MUTED)
                self._set_bar(0, BORDER)
                self._set_status("No vehicle found in image", "ready")

        # Prediction list
        for w in self.pred_frame.winfo_children():
            w.destroy()
        for label, conf in all_preds[:5]:
            row = tk.Frame(self.pred_frame, bg=CARD)
            row.pack(fill="x", pady=2)
            dot_color = SUCCESS if (highlight_all or is_vehicle(label)) else TEXT_MUTED
            tk.Label(row, text="●", font=FONT_SMALL,
                     bg=CARD, fg=dot_color).pack(side="left")
            tk.Label(row, text=label.title(), font=FONT_LABEL,
                     bg=CARD, fg=TEXT).pack(side="left", padx=6)
            tk.Label(row, text=f"{conf*100:.1f}%", font=FONT_LABEL,
                     bg=CARD, fg=TEXT_MUTED).pack(side="right")

        self.analyze_btn.config(state="normal", text="⚡  Analyze Again")

    def _reset_result(self):
        self.result_label.config(text="Ready to analyze", fg=TEXT_MUTED)
        self.result_icon.config(text="—")
        self.confidence_label.config(text="")
        self._set_bar(0, BORDER)
        for w in self.pred_frame.winfo_children():
            w.destroy()
        self.analyze_btn.config(text="⚡  Analyze Vehicle")

    def _set_bar(self, fraction, color):
        self.bar_bg.update_idletasks()
        total_w = self.bar_bg.winfo_width()
        fill_w  = int(total_w * max(0, min(1, fraction)))
        self.bar_fill.config(bg=color)
        self.bar_fill.place(x=0, y=0, relheight=1, width=fill_w)

    def _set_status(self, msg, state="ready"):
        self.status_var.set(msg)
        colors = {"ready": SUCCESS, "loading": WARNING, "error": DANGER}
        self.status_dot.config(fg=colors.get(state, TEXT_MUTED))


if __name__ == "__main__":
    app = VehicleClassifierApp()
    app.mainloop()
