import datetime
import os
import sys
from pathlib import Path
import cv2
from ultralytics import YOLO

# ---------------- CONFIGURACIÓN ----------------
DATA_YAML = "dataset/data.yaml"               
MODELO_BASE = "yolov8n.pt"              
EPOCHS = 50
IMGSZ = 640
NOMBRE_RUN = "plumas"
MODELO_ENTRENADO = Path("runs/detect") / NOMBRE_RUN / "weights" / "best.pt"
CAMARA = 1                          # 0 = webcam por defecto (o ruta a un video)
CONFIANZA = 0.7     

CAPTURAS_DIR = 'capturas'

def train(data=DATA_YAML, epochs=EPOCHS, imgsz=IMGSZ):
    modelo = YOLO(MODELO_BASE)
    modelo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        name=NOMBRE_RUN,
        exist_ok=True,   # sobrescribe la carpeta si ya existe
        # device=0,      # descomenta si tienes GPU NVIDIA
    )
    print(f"\nModelo guardado en: {MODELO_ENTRENADO}")
    return MODELO_ENTRENADO

def take_photos():

    camara = cv2.VideoCapture(0)

    if not camara.isOpened():
        print("Error: No se pudo conectar con la cámara.")
        return

    camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    while True:

        ret, frame = camara.read()

        if not ret:
            print("Error al capturar imagen.")
            break

        cv2.imshow("lapices", frame)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord('s'):

            nombre = datetime.now().strftime(
                "lapiz_%Y%m%d_%H%M%S_%f.jpg"
            )

            ruta = os.path.join(CAPTURAS_DIR, nombre)

            cv2.imwrite(ruta, frame)

            print(f"Imagen guardada: {ruta}")

        elif tecla == ord('q'):
            break

    camara.release()
    cv2.destroyAllWindows()

def detectar_tiempo_real(modelo_path=MODELO_ENTRENADO, fuente=CAMARA, conf=CONFIANZA):
    modelo = YOLO(str(modelo_path))
    cap = cv2.VideoCapture(fuente)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {fuente}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        resultados = modelo(frame, conf=conf, verbose=False)[0]

        for caja in resultados.boxes:
            x1, y1, x2, y2 = map(int, caja.xyxy[0])
            clase = modelo.names[int(caja.cls[0])]
            confianza = float(caja.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{clase} {confianza:.2f}", (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, f"Detecciones: {len(resultados.boxes)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Plumas - YOLO", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    accion = sys.argv[1] if len(sys.argv) > 1 else "detectar"
    if accion == "entrenar":
        train()
    elif accion == "detectar":
        detectar_tiempo_real()
    elif accion == "fotos":
        take_photos()
    else:
        print("Uso: python pluma_yolo.py [entrenar|detectar]")