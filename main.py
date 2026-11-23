
import cv2
import os
from datetime import datetime

CAPTURAS_DIR = "capturas"
os.makedirs(CAPTURAS_DIR, exist_ok=True)


def iniciar_camara():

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

iniciar_camara()