from ultralytics import YOLO
import os

carpeta_actual = os.path.dirname(os.path.abspath(__file__))
ruta_modelo = os.path.join(carpeta_actual, "best2.pt")

modelo = YOLO(ruta_modelo)

ruta_imagen = os.path.join(carpeta_actual, "1221.png")
resultados = modelo(ruta_imagen)

for resultado in resultados:
    indice_ganador = resultado.probs.top1
    clase = resultado.names[indice_ganador]
    probabilidad = resultado.probs.top1conf.item()

    print(f"Clase detectada: {clase}")
    print(f"Probabilidad: {probabilidad:.2%}")