from datetime import datetime
import os
from pathlib import Path
import cv2
import time
from ultralytics import YOLO

DATA_YAML = "dataset/data.yaml"               
MODELO_BASE = "yolov8n.pt"              
EPOCHS = 50
IMGSZ = 640
NOMBRE_RUN = "plumas"
MODELO_ENTRENADO = Path("runs/detect") / NOMBRE_RUN / "weights" / "best.pt"
CAMARA = 1                          
CONFIANZA = 0.7     

TRAIN_DIR = 'train'
VAL_DIR = 'val'

def take_photos(fuente=CAMARA):

    camara = cv2.VideoCapture(fuente)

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

        if tecla == ord('t'):

            nombre = datetime.now().strftime(
                "pen_%Y%m%d_%H%M%S_%f.jpg"
            )

            ruta = os.path.join(TRAIN_DIR, nombre)

            cv2.imwrite(ruta, frame)

            print(f"Imagen guardada: {ruta}")

        if tecla == ord('v'):
        
            nombre = datetime.now().strftime(
                "pen_%Y%m%d_%H%M%S_%f.jpg"
            )

            ruta = os.path.join(VAL_DIR, nombre)

            cv2.imwrite(ruta, frame)

            print(f"Imagen guardada: {ruta}")

        elif tecla == ord('q'):
            break

    camara.release()
    cv2.destroyAllWindows()

def train(data=DATA_YAML, epochs=EPOCHS, imgsz=IMGSZ):
    modelo = YOLO(MODELO_BASE)
    modelo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        name=NOMBRE_RUN,
        exist_ok=True,   
        #device=0,    
    )
    print(f"\nModelo guardado en: {MODELO_ENTRENADO}")
    return MODELO_ENTRENADO

def run(
    modelo_path=MODELO_ENTRENADO,
    fuente=CAMARA,
    conf=CONFIANZA,
    pen_count=12,
    width=1280,
    height=720
):
    modelo = YOLO(str(modelo_path))

    cap = cv2.VideoCapture(fuente)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {fuente}")

    prev_time = time.time()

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

            cv2.putText(
                frame,
                f"{clase} {confianza:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        count = len(resultados.boxes)

        # FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Detecciones: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        if count > pen_count:
            mensaje = f"PLUMAS DE MAS ({count - pen_count})"
            color = (0, 0, 255)

        elif count < pen_count:
            mensaje = f"FALTAN {pen_count - count} PLUMAS"
            color = (0, 0, 255)

        else:
            mensaje = "OK"
            color = (0, 255, 0)

        cv2.putText(
            frame,
            mensaje,
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.imshow("Plumas - YOLO", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

while True:
    print("Que quieres hacer? \n 1. tomar fotos \n 2. train \n 3. detectar")
    accion = input("")
    if accion == "1":
        take_photos()
        break;
    elif accion == "2":
        train()
        break;
    elif accion == "3":
        run()
        break;
    else:
        print("No selecionaste nada")