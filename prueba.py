# yolo_viewer.py
# Requisitos: pip install ultralytics pillow opencv-python

import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import os
import numpy as np

# === Ajusta estas dos cosas si quieres ===
MODEL_PATH = r"runs\detect\train8\weights\best.pt"  # tu .pt
CONF = 0.25                                         # umbral de confianza

# Solo queremos estas clases (deben coincidir con data.yaml del modelo)
CLASSES_PERMITIDAS = {"hoja", "raiz", "tallo"}

# Colores por clase (BGR para OpenCV)
PALETTE = {
    "hoja":  (60, 180, 75),    # verde
    "raiz":  (208, 224, 64),   # amarillo
    "tallo": (0, 165, 255),    # naranja-azul
}

class YOLOViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLO - Visor (hoja/raiz/tallo)")
        self.root.geometry("1100x700")

        self.photos = []   # mantener referencias a PhotoImage
        self.paths = []    # rutas de imágenes cargadas
        self.results_cache = {}  # cache de resultados por ruta

        # Modelo
        try:
            self.model = YOLO(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Error cargando modelo", str(e))
            raise

        # UI
        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=10)

        ttk.Button(top, text="📂 Cargar imágenes", command=self.load_images).pack(side="left")
        ttk.Button(top, text="⚙️ Detectar (solo hoja/raiz/tallo)", command=self.run_inference).pack(side="left", padx=6)

        self.status = tk.Label(top, text="", fg="#555")
        self.status.pack(side="left", padx=12)

        wrap = tk.Frame(root)
        wrap.pack(fill="both", expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(wrap)
        self.vsb = tk.Scrollbar(wrap, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.grid = tk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.grid, anchor="nw")
        self.grid.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

    def load_images(self):
        paths = filedialog.askopenfilenames(
            title="Selecciona imágenes",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp")]
        )
        if not paths:
            return
        self.paths = list(paths)
        self.results_cache.clear()
        self.status.config(text=f"{len(self.paths)} imagen(es) seleccionada(s).")
        self.show_thumbs(self.paths, title="Seleccionadas (sin detección)")

    def show_thumbs(self, paths, title=""):
        # limpiar grid
        for w in self.grid.winfo_children():
            w.destroy()
        self.photos.clear()

        if title:
            tk.Label(self.grid, text=title, font=("Arial", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0,8))

        row = 1
        col = 0
        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                img.thumbnail((360, 360))
                ph = ImageTk.PhotoImage(img)
                self.photos.append(ph)

                frame = tk.Frame(self.grid, bd=1, relief="solid")
                frame.grid(row=row, column=col, padx=6, pady=6)
                tk.Label(frame, image=ph).pack()
                tk.Label(frame, text=os.path.basename(p), wraplength=340).pack(pady=3)

                col += 1
                if col == 3:
                    col = 0
                    row += 1
            except Exception as e:
                print("Error con", p, e)

    def dibujar_cajas_filtradas(self, bgr_img, result):
        """
        Dibuja solo las cajas de las clases permitidas en la imagen BGR.
        """
        names = result.names  # dict o lista: id -> nombre
        if result.boxes is None or len(result.boxes) == 0:
            return bgr_img, {}

        # Contador por clase
        counts = {}

        # Iterar cajas
        boxes = result.boxes
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for i in range(len(cls_ids)):
            cid = cls_ids[i]
            nm = names[cid] if isinstance(names, list) else names.get(cid, str(cid))
            if nm not in CLASSES_PERMITIDAS:
                continue

            x1, y1, x2, y2 = map(int, xyxy[i])
            conf = float(confs[i])
            color = PALETTE.get(nm, (255, 255, 255))

            # bbox
            cv2.rectangle(bgr_img, (x1, y1), (x2, y2), color, 2)

            # etiqueta
            label = f"{nm} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_text = max(y1, th + 4)
            cv2.rectangle(bgr_img, (x1, y_text - th - 4), (x1 + tw + 4, y_text + baseline - 2), color, -1)
            cv2.putText(bgr_img, label, (x1 + 2, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

            counts[nm] = counts.get(nm, 0) + 1

        return bgr_img, counts

    def run_inference(self):
        if not self.paths:
            messagebox.showwarning("Sin imágenes", "Primero carga imágenes.")
            return

        self.status.config(text="Detectando...")
        self.root.update_idletasks()

        outs = []
        for p in self.paths:
            try:
                # Solo inferimos una vez por imagen
                res = self.model.predict(source=p, conf=CONF, imgsz=640, verbose=False)[0]
                im_bgr = cv2.imread(p)  # imagen original en BGR
                if im_bgr is None:
                    continue
                im_out = im_bgr.copy()
                im_out, counts = self.dibujar_cajas_filtradas(im_out, res)

                # Convertir a RGB para PIL/Tkinter
                im_rgb = cv2.cvtColor(im_out, cv2.COLOR_BGR2RGB)
                outs.append((p, im_rgb, counts))
                self.results_cache[p] = (res, counts)
            except Exception as e:
                print("Error inferencia", p, e)

        # Mostrar resultados
        for w in self.grid.winfo_children():
            w.destroy()
        self.photos.clear()

        tk.Label(self.grid, text="Resultados (solo hoja/raiz/tallo)", font=("Arial", 12, "bold")).grid(row=0, column=0, sticky="w", pady=(0,8))

        row = 1
        col = 0
        for p, im_rgb, counts in outs:
            im_pil = Image.fromarray(im_rgb)
            im_pil.thumbnail((520, 520))
            ph = ImageTk.PhotoImage(im_pil)
            self.photos.append(ph)

            frame = tk.Frame(self.grid, bd=1, relief="solid")
            frame.grid(row=row, column=col, padx=6, pady=6)
            tk.Label(frame, image=ph).pack()

            info = ", ".join(f"{k}: {v}" for k, v in counts.items()) or "0 detecciones"
            tk.Label(frame, text=os.path.basename(p), font=("Arial", 10, "bold")).pack(pady=(4,0))
            tk.Label(frame, text=info).pack(pady=(0,6))

            col += 1
            if col == 2:
                col = 0
                row += 1

        self.status.config(text="Listo ✅")

if __name__ == "__main__":
    root = tk.Tk()
    app = YOLOViewer(root)
    root.mainloop()
    
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
import os
from glob import glob
from ultralytics import YOLO

# =============== Config inicial ===============
# Si quieres forzar una ruta, ponla acá. Si lo dejas vacío/None, intenta autodetectar el último best.pt
MODEL_PATH = None  # r"runs\detect\train8\weights\best.pt"
CONF_DEFAULT = 0.25

# Solo queremos estas clases
ALLOWED_CLASSES = ["hoja", "raiz", "tallo"]

# =========================
# Paleta & utilidades UI
# =========================

class Theme:
    BG = "#F8FAFC"          # fondo general (gris muy claro)
    CARD = "#FFFFFF"        # tarjetas
    BORDER = "#E2E8F0"      # borde sutil
    TEXT = "#0F172A"        # texto principal
    MUTED = "#475569"       # texto secundario
    ACCENT = "#2563EB"      # azul acento
    BAD = "#B91C1C"         # rojo infección
    GOOD = "#059669"        # verde sano
    BAD_SOFT = "#FEE2E2"    # fondo suave rojo
    GOOD_SOFT = "#DCFCE7"   # fondo suave verde

def tooltip(widget, text):
    tip = tk.Toplevel(widget)
    tip.withdraw()
    tip.overrideredirect(True)
    lbl = tk.Label(tip, text=text, bg="#111827", fg="white", padx=8, pady=4,
                   font=("Arial", 9), relief="solid", bd=0)
    lbl.pack()

    def enter(_):
        tip.deiconify()
        x = widget.winfo_rootx() + widget.winfo_width()//2
        y = widget.winfo_rooty() + widget.winfo_height() + 6
        tip.geometry(f"+{x}+{y}")
    def leave(_):
        tip.withdraw()
    widget.bind("<Enter>", enter)
    widget.bind("<Leave>", leave)

def make_card(parent):
    frame = tk.Frame(parent, bg=Theme.CARD, bd=0, highlightthickness=1, highlightbackground=Theme.BORDER)
    return frame

def stat_row(parent, emoji, label, value, value_fg=Theme.TEXT):
    row = tk.Frame(parent, bg=Theme.CARD)
    row.pack(anchor="w", pady=2)
    tk.Label(row, text=emoji, bg=Theme.CARD, fg=Theme.TEXT, font=("Segoe UI Emoji", 12)).pack(side="left")
    tk.Label(row, text=f" {label}: ", bg=Theme.CARD, fg=Theme.MUTED, font=("Arial", 11)).pack(side="left")
    tk.Label(row, text=value, bg=Theme.CARD, fg=value_fg, font=("Arial", 11, "bold")).pack(side="left")

# =========================
# Utilidades modelo YOLO
# =========================

def find_latest_best():
    """Busca el best.pt más reciente en runs/detect/*/weights/best.pt"""
    candidates = glob(os.path.join("runs", "detect", "train*", "weights", "best.pt"))
    if not candidates:
        return None
    # ordenar por mtime
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]

def load_model(path_hint=None):
    path = path_hint or MODEL_PATH
    if not path:
        path = find_latest_best()
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"No encontré el modelo.\n"
            f"- Ruta indicada: {path_hint or MODEL_PATH}\n"
            f"- Último en runs/detect: {path or 'Ninguno'}\n"
            f"Verifica que exista un best.pt."
        )
    model = YOLO(path)
    return model, path

def names_from_result_or_model(result, model):
    """Obtiene mapping id->name (list o dict) de forma robusta."""
    if hasattr(result, "names") and result.names:
        return result.names
    if hasattr(model, "names") and model.names:
        return model.names
    # fallback vacío
    return {}

# =========================
# Visión por computador existente
# =========================

def segmentar_hoja(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)
    L, a, b = cv2.split(lab)
    B, G, R = cv2.split(img_bgr)

    mask_green = cv2.inRange(hsv, np.array([35, 50, 40], np.uint8), np.array([90, 255, 255], np.uint8))
    mask_yellowish = cv2.inRange(hsv, np.array([20, 80, 40], np.uint8), np.array([34, 255, 255], np.uint8))
    mask_color = cv2.bitwise_or(mask_green, mask_yellowish)

    H, S, V = cv2.split(hsv)
    mask_bg_light = ((S < 55) & (V > 185)).astype(np.uint8) * 255
    mask_lab_neutral = ((L > 205) & (cv2.absdiff(a, 128) < 12) & (cv2.absdiff(b, 128) < 18)).astype(np.uint8) * 255
    mask_not_bg = cv2.bitwise_not(cv2.bitwise_or(mask_bg_light, mask_lab_neutral))
    mask_color = cv2.bitwise_and(mask_color, mask_not_bg)

    exg = cv2.addWeighted(G, 2.0, R, -1.0, 0)
    exg = cv2.addWeighted(exg, 1.0, B, -1.0, 0)
    _, mask_exg = cv2.threshold(exg, 5, 255, cv2.THRESH_BINARY)

    mask = cv2.bitwise_and(mask_color, mask_exg)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_ids = np.where(areas > max(700, 0.0015 * mask.size))[0] + 1
        refined_keep = []
        for k in keep_ids:
            comp = (labels == k)
            if np.mean(G[comp]) > np.mean(R[comp]):
                refined_keep.append(k)
        mask_filtered = np.zeros_like(mask)
        for k in refined_keep:
            mask_filtered[labels == k] = 255
        mask = mask_filtered

    if np.count_nonzero(mask) > 0:
        gc_mask = np.where(mask > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype('uint8')
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img_bgr, gc_mask, None, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_MASK)
            mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')
        except Exception:
            pass

    return mask

def detectar_lesiones(img_bgr, mask_hoja):
    img_leaf = cv2.bitwise_and(img_bgr, img_bgr, mask=mask_hoja)
    img_blur = cv2.GaussianBlur(img_leaf, (5, 5), 0)

    hsv = cv2.cvtColor(img_blur, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_blur, cv2.COLOR_BGR2Lab)
    L, a, b = cv2.split(lab)

    V = hsv[:, :, 2]
    V_masked = cv2.bitwise_and(V, V, mask=mask_hoja)
    vals = V_masked[mask_hoja > 0]
    thr_v = max(10, int(np.mean(vals) * 0.65)) if vals.size > 0 else 60
    mask_dark = cv2.threshold(V, thr_v, 255, cv2.THRESH_BINARY_INV)[1]
    mask_dark = cv2.bitwise_and(mask_dark, mask_dark, mask=mask_hoja)

    _, mask_b = cv2.threshold(b, 145, 255, cv2.THRESH_BINARY)
    _, mask_a = cv2.threshold(a, 145, 255, cv2.THRESH_BINARY)
    mask_b = cv2.bitwise_and(mask_b, mask_b, mask=mask_hoja)
    mask_a = cv2.bitwise_and(mask_a, mask_a, mask=mask_hoja)
    mask_brown_yellow = cv2.bitwise_and(mask_b, mask_a)

    mask_lesion = cv2.bitwise_or(mask_dark, mask_brown_yellow)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_lesion = cv2.morphologyEx(mask_lesion, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_lesion = cv2.morphologyEx(mask_lesion, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_lesion, connectivity=8)
    if num_labels > 1:
        mask_filtered = np.zeros_like(mask_lesion)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 100:
                mask_filtered[labels == i] = 255
        mask_lesion = mask_filtered
    return mask_lesion

def superponer_mascara(img_bgr, mask, color=(0, 0, 255), alpha=0.35):
    overlay = img_bgr.copy()
    overlay[mask > 0] = (overlay[mask > 0] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return overlay

# =============== NUEVO: YOLO filtrado a hoja/raiz/tallo ===============
def yolo_detectar_y_dibujar(img_bgr, model, conf=CONF_DEFAULT):
    """
    Corre YOLO sobre img_bgr (BGR) y devuelve:
      - img_rgb_det: imagen RGB con cajas/etiquetas SOLO de hoja/raiz/tallo
      - conteo_por_clase: dict {clase: #detecciones} solo en ALLOWED_CLASSES
    """
    results = model.predict(source=img_bgr, conf=conf, verbose=False)
    canvas = img_bgr.copy()
    conteo = {name: 0 for name in ALLOWED_CLASSES}

    if not results:
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), conteo

    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), conteo

    names = names_from_result_or_model(r, model)  # dict o lista

    boxes = r.boxes.xyxy.cpu().numpy().astype(int)
    clss  = r.boxes.cls.cpu().numpy().astype(int)
    confs = r.boxes.conf.cpu().numpy()

    # Colores por clase
    PALETTE = {
        "hoja":  (60, 180, 75),    # verde
        "raiz":  (208, 224, 64),   # amarillo
        "tallo": (0, 165, 255),    # naranja/azulado
    }

    for (x1, y1, x2, y2), cls_id, cf in zip(boxes, clss, confs):
        # Obtener nombre robusto
        if isinstance(names, dict):
            label_name = names.get(cls_id, str(cls_id))
        else:
            # lista
            label_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)

        if label_name not in ALLOWED_CLASSES:
            continue  # filtrar solo hoja/raiz/tallo

        conteo[label_name] = conteo.get(label_name, 0) + 1

        color = PALETTE.get(label_name, (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        txt = f"{label_name} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text = max(0, y1 - 8)
        cv2.rectangle(canvas, (x1, y_text - th - 6), (x1 + tw + 4, y_text + 2), color, -1)
        cv2.putText(canvas, txt, (x1 + 2, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), conteo

# =========================
# Pipeline imagen completa
# =========================

def procesar_imagen_cv(ruta):
    img_bgr = cv2.imread(ruta)
    if img_bgr is None:
        raise ValueError(f"No se pudo leer la imagen: {ruta}")

    h, w = img_bgr.shape[:2]
    max_side = 1400
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = img_bgr.shape[:2]

    mask_hoja = segmentar_hoja(img_bgr)
    area_hoja = int(np.count_nonzero(mask_hoja))

    if area_hoja == 0:
        mask_gc = np.zeros(img_bgr.shape[:2], np.uint8)
        rect = (int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.8))
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(img_bgr, mask_gc, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
            mask_hoja = np.where((mask_gc == 1) | (mask_gc == 3), 255, 0).astype("uint8")
            area_hoja = int(np.count_nonzero(mask_hoja))
        except Exception:
            pass

    mask_lesion = detectar_lesiones(img_bgr, mask_hoja)
    area_lesion = int(np.count_nonzero(mask_lesion))

    perc_afectada = (area_lesion / area_hoja * 100) if area_hoja > 0 else 0.0
    perc_sana = 100 - perc_afectada

    hoja_rgb = cv2.bitwise_and(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                               cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mask=mask_hoja)
    overlay_bgr = superponer_mascara(img_bgr, mask_lesion, color=(0, 0, 255), alpha=0.35)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    return original_rgb, hoja_rgb, overlay_rgb, perc_sana, perc_afectada, area_hoja, area_lesion, img_bgr

# =========================
# Interfaz
# =========================

class ImageUploaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Detección de infección en hojas de frijol")
        self.root.geometry("1280x860")
        self.root.configure(bg=Theme.BG)

        self.imagenes = []       # mantener referencias a PhotoImage
        self.rutas_imagenes = []
        self.conf_thr = tk.DoubleVar(value=CONF_DEFAULT)

        # Modelo
        try:
            self.model, self.model_path = load_model()
        except Exception as e:
            messagebox.showerror("Modelo", str(e))
            raise

        # Estilos ttk
        style = ttk.Style()
        style.theme_use("default")
        style.configure("TButton", font=("Arial", 11), padding=8)
        style.map("TButton",
                  foreground=[("active", Theme.TEXT)],
                  background=[("active", Theme.BORDER)])

        # ===== Header =====
        header = tk.Frame(self.root, bg=Theme.BG)
        header.pack(fill="x", padx=20, pady=(20, 8))

        tk.Label(header, text="Análisis de hojas de frijol",
                 bg=Theme.BG, fg=Theme.TEXT, font=("Arial", 20, "bold")).pack(anchor="w")
        tk.Label(header, text="Carga imágenes y estima el porcentaje de área afectada + detecciones YOLO (hoja/raiz/tallo)",
                 bg=Theme.BG, fg=Theme.MUTED, font=("Arial", 12)).pack(anchor="w", pady=(2, 0))

        # ===== Toolbar =====
        toolbar = tk.Frame(self.root, bg=Theme.BG)
        toolbar.pack(fill="x", padx=20, pady=(0, 10))

        self.btn_cargar = ttk.Button(toolbar, text="📂 Cargar imágenes", command=self.cargar_imagenes)
        self.btn_cargar.pack(side="left", padx=(0, 8))
        tooltip(self.btn_cargar, "Selecciona archivos de imagen")

        self.btn_procesar = ttk.Button(toolbar, text="⚙️ Procesar", command=self.procesar_imagenes)
        self.btn_procesar.pack(side="left", padx=8)
        tooltip(self.btn_procesar, "Ejecuta el análisis sobre las imágenes cargadas")

        self.btn_limpiar = ttk.Button(toolbar, text="🧹 Limpiar", command=self.limpiar)
        self.btn_limpiar.pack(side="left", padx=8)
        tooltip(self.btn_limpiar, "Limpia la galería y el estado")

        # Umbral de confianza + Cambiar modelo
        tk.Label(toolbar, text="Conf:", bg=Theme.BG, fg=Theme.MUTED).pack(side="left", padx=(12, 4))
        spin = ttk.Spinbox(toolbar, from_=0.05, to=0.95, increment=0.05, textvariable=self.conf_thr, width=5)
        spin.pack(side="left")

        ttk.Button(toolbar, text="🧠 Cambiar modelo…", command=self.cambiar_modelo).pack(side="left", padx=8)

        self.lbl_status = tk.Label(toolbar, text="", bg=Theme.BG, fg=Theme.MUTED, font=("Arial", 11))
        self.lbl_status.pack(side="left", padx=16)

        # ===== Ruta de modelo =====
        self.lbl_model = tk.Label(self.root, text=f"Modelo: {self.model_path}", bg=Theme.BG, fg=Theme.MUTED, font=("Arial", 10))
        self.lbl_model.pack(anchor="w", padx=20, pady=(0, 8))

        # ===== Lienzo scrollable =====
        self.frame_principal = tk.Frame(self.root, bg=Theme.BG)
        self.frame_principal.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.frame_principal, bg=Theme.BG, highlightthickness=0)
        self.scrollbar = tk.Scrollbar(self.frame_principal, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.marco_imagenes = tk.Frame(self.canvas, bg=Theme.BG)
        self.canvas.create_window((0, 0), window=self.marco_imagenes, anchor="nw")
        self.marco_imagenes.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))

        # ===== Galería inicial (minis) =====
        self.galeria = tk.Frame(self.marco_imagenes, bg=Theme.BG)
        self.galeria.pack(fill="x", padx=20, pady=10)

    # ---------- Acciones ----------
    def cambiar_modelo(self):
        path = filedialog.askopenfilename(
            title="Selecciona tu modelo (.pt)",
            filetypes=[("YOLO model", "*.pt")]
        )
        if not path:
            return
        try:
            model = YOLO(path)
            self.model = model
            self.model_path = path
            self.lbl_model.config(text=f"Modelo: {self.model_path}")
            self.lbl_status.config(text="Modelo cargado.")
        except Exception as e:
            messagebox.showerror("Error", f"No pude cargar el modelo.\n{e}")

    def cargar_imagenes(self):
        rutas = filedialog.askopenfilenames(
            title="Selecciona imágenes",
            filetypes=[("Imágenes", "*.jpg *.jpeg *.png *.bmp *.gif *.tif *.tiff *.webp")]
        )
        if rutas:
            self.rutas_imagenes = rutas
            self.mostrar_miniaturas()
            self.lbl_status.config(text=f"{len(rutas)} imagen(es) cargada(s).")

    def mostrar_miniaturas(self):
        for widget in self.galeria.winfo_children():
            widget.destroy()
        self.imagenes.clear()

        if not self.rutas_imagenes:
            return

        title = tk.Label(self.galeria, text="Imágenes seleccionadas", bg=Theme.BG, fg=Theme.TEXT, font=("Arial", 14, "bold"))
        title.grid(row=0, column=0, sticky="w", pady=(0, 8))

        grid = tk.Frame(self.galeria, bg=Theme.BG)
        grid.grid(row=1, column=0, sticky="w")

        for idx, ruta in enumerate(self.rutas_imagenes):
            try:
                img_pil = Image.open(ruta).convert("RGB")
                img_pil.thumbnail((120, 120))
                img = ImageTk.PhotoImage(img_pil)
                self.imagenes.append(img)

                cont = tk.Frame(grid, bg=Theme.CARD, bd=0, highlightthickness=1, highlightbackground=Theme.BORDER)
                cont.grid(row=idx // 8, column=idx % 8, padx=6, pady=6)
                tk.Label(cont, image=img, bg=Theme.CARD).pack(padx=6, pady=(6, 2))
                tk.Label(cont, text=os.path.basename(ruta), bg=Theme.CARD, fg=Theme.MUTED, font=("Arial", 9), wraplength=120, justify="center").pack(padx=6, pady=(0, 6))
            except Exception as e:
                print(f"Error con {ruta}: {e}")

    def procesar_imagenes(self):
        if not self.rutas_imagenes:
            messagebox.showerror("Error", "No hay imágenes para procesar.")
            return

        self.lbl_status.config(text="Procesando...")

        # Limpia resultados anteriores (pero deja la galería arriba)
        for w in self.marco_imagenes.pack_slaves():
            if w is not self.galeria:
                w.destroy()

        # Contenedor de resultados
        cont_res = tk.Frame(self.marco_imagenes, bg=Theme.BG)
        cont_res.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        for ruta in self.rutas_imagenes:
            try:
                (original_rgb, hoja_rgb, overlay_rgb,
                 perc_sana, perc_afectada, area_hoja, area_lesion, img_bgr) = procesar_imagen_cv(ruta)

                # YOLO (filtrado a hoja/raiz/tallo) – usa conf de la UI
                img_yolo_rgb, conteo = yolo_detectar_y_dibujar(img_bgr, self.model, conf=float(self.conf_thr.get()))

                def to_photo(arr_rgb, target_h=260):
                    im = Image.fromarray(arr_rgb)
                    w, h = im.size
                    scale = target_h / float(h)
                    im = im.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                    return ImageTk.PhotoImage(im)

                ph_orig    = to_photo(original_rgb)
                ph_hoja    = to_photo(hoja_rgb)
                ph_overlay = to_photo(overlay_rgb)
                ph_yolo    = to_photo(img_yolo_rgb)

                # ¡mantener referencias!
                self.imagenes.extend([ph_orig, ph_hoja, ph_overlay, ph_yolo])

                # Tarjeta por imagen
                card = make_card(cont_res)
                card.pack(fill="x", pady=12)

                # Header de la tarjeta
                head = tk.Frame(card, bg=Theme.CARD)
                head.pack(fill="x", padx=16, pady=(12, 4))
                tk.Label(head, text=os.path.basename(ruta), bg=Theme.CARD, fg=Theme.TEXT,
                         font=("Arial", 13, "bold")).pack(side="left")

                # Cuerpo de la tarjeta: 4 imágenes + stats
                body = tk.Frame(card, bg=Theme.CARD)
                body.pack(fill="x", padx=12, pady=8)

                # Columnas de imagen
                col_imgs = tk.Frame(body, bg=Theme.CARD)
                col_imgs.pack(side="left", padx=8)

                def col_imagen(parent, photo, titulo):
                    col = tk.Frame(parent, bg=Theme.CARD)
                    col.pack(side="left", padx=10)
                    tk.Label(col, text=titulo, bg=Theme.CARD, fg=Theme.MUTED, font=("Arial", 10, "bold")).pack(anchor="center", pady=(0, 6))
                    tk.Label(col, image=photo, bg=Theme.CARD).pack()

                col_imagen(col_imgs, ph_orig,    "Original")
                col_imagen(col_imgs, ph_hoja,    "Hoja segmentada")
                col_imagen(col_imgs, ph_overlay, "Zonas afectadas")
                col_imagen(col_imgs, ph_yolo,    "Detecciones YOLO")

                # Columna de estadísticas
                stats = tk.Frame(body, bg=Theme.CARD)
                stats.pack(side="left", padx=20, pady=(6, 0), fill="y")

                stat_row(stats, "🍃", "Área de hoja (px)", f"{area_hoja:,}", Theme.TEXT)
                stat_row(stats, "🧪", "Área afectada (px)", f"{area_lesion:,}", Theme.BAD)
                stat_row(stats, "✅", "Hoja sana (%)", f"{perc_sana:.2f}%", Theme.GOOD)
                stat_row(stats, "⚠️", "Infección (%)", f"{perc_afectada:.2f}%", Theme.BAD)

                # Conteos YOLO SOLO para hoja/raiz/tallo, en orden fijo
                for cls_name in ALLOWED_CLASSES:
                    stat_row(stats, "🔎", f"YOLO: {cls_name}", str(conteo.get(cls_name, 0)), Theme.MUTED)

                # Barra de progreso para infección
                pb_frame = tk.Frame(stats, bg=Theme.CARD)
                pb_frame.pack(anchor="w", pady=(8, 2))
                tk.Label(pb_frame, text="Nivel de infección", bg=Theme.CARD, fg=Theme.MUTED, font=("Arial", 10)).pack(anchor="w")
                pb = ttk.Progressbar(pb_frame, orient="horizontal", mode="determinate", length=260)
                pb.pack(anchor="w", pady=(3, 0))
                pb["value"] = max(0, min(100, perc_afectada))

                # Etiquetas suaves de estado
                chip_row = tk.Frame(stats, bg=Theme.CARD)
                chip_row.pack(anchor="w", pady=(10, 4))
                chip1 = tk.Label(chip_row, text=f"Sana {perc_sana:.1f}%", bg=Theme.GOOD_SOFT, fg=Theme.GOOD,
                                 font=("Arial", 10), padx=8, pady=3)
                chip1.pack(side="left", padx=(0, 6))
                chip2 = tk.Label(chip_row, text=f"Infección {perc_afectada:.1f}%", bg=Theme.BAD_SOFT, fg=Theme.BAD,
                                 font=("Arial", 10), padx=8, pady=3)
                chip2.pack(side="left")

            except Exception as e:
                messagebox.showerror("Error", f"Fallo al procesar {ruta}\n{e}")

        self.lbl_status.config(text="Procesamiento finalizado.")

    def limpiar(self):
        self.rutas_imagenes = []
        self.imagenes.clear()
        for widget in self.marco_imagenes.winfo_children():
            widget.destroy()
        self.galeria = tk.Frame(self.marco_imagenes, bg=Theme.BG)
        self.galeria.pack(fill="x", padx=20, pady=10)
        self.lbl_status.config(text="")

# =========================
# Run
# =========================

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageUploaderApp(root)
    root.mainloop()

