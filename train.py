from ultralytics import YOLO

# Cargar modelo base (elige YOLOv8 o YOLO11 según prefieras)
#model = YOLO("yolov11n.pt")
model = YOLO("yolo11n.pt")

# Ruta al YAML que está en la carpeta My-First-Project-2
DATA_YAML = r"C:\Users\Guerzen\Desktop\IA computacional\Proyecto\My-First-Project-2\data.yaml"

# Entrenamiento
model.train(
    data=DATA_YAML,
    epochs=300,       # más épocas para mejor convergencia
    imgsz=768,        # más resolución = mejor para objetos pequeños
    batch=8,         # ajusta según tu RAM/GPU (puedes bajar si da error)
    workers=0,        # correcto en Windows
    patience=80,      # parar si no mejora en 50 épocas 

        save_period=25,     # guarda un checkpoint cada 25 épocas
            device=0        # usa la NVIDIA


    

)
