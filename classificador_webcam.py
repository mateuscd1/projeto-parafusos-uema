"""
Projeto II - CNNs for Tiny Objects
Classificador de cabeça de parafuso (Fenda, Phillips, Allen, Background)
em tempo real pela webcam, usando o modelo treinado no Teachable Machine.

Como usar:
    python classificador_webcam.py
    python classificador_webcam.py --camera 1          (outra webcam)
    python classificador_webcam.py --modelo pasta/keras_model.h5 --labels pasta/labels.txt

Teclas:
    R  -> inicia/para a gravação do vídeo de resultado (salvo em ./videos)
    S  -> salva um print da tela (./prints)
    Q ou ESC -> sair
"""

import argparse
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

# Reduz as mensagens do TensorFlow no terminal
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
# Usa o Keras 2 (pacote tf-keras), compatível com o .h5 do Teachable Machine,
# mesmo nas versões novas do TensorFlow que rodam no Python 3.12
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf  # noqa: E402

TAMANHO_ENTRADA = 224  # o Teachable Machine usa imagens 224x224

# Cor (BGR) usada para cada classe na tela
CORES = {
    "fenda": (0, 165, 255),     # laranja
    "phillips": (255, 120, 0),  # azul
    "allen": (0, 200, 0),       # verde
    "background": (160, 160, 160),
}


def carregar_modelo(caminho_modelo):
    """Carrega o keras_model.h5 exportado pelo Teachable Machine.

    Versões novas do TensorFlow (Keras 3) não aceitam o parâmetro 'groups'
    que o Teachable Machine grava na camada DepthwiseConv2D. Essa classe
    remove o parâmetro para o modelo carregar sem erro em qualquer versão.
    """

    class DepthwiseConv2DCompat(tf.keras.layers.DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    return tf.keras.models.load_model(
        caminho_modelo,
        compile=False,
        custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat},
    )


def carregar_labels(caminho_labels):
    """Lê o labels.txt (formato do Teachable Machine: '0 Fenda')."""
    nomes = []
    with open(caminho_labels, "r", encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if not linha:
                continue
            partes = linha.split(" ", 1)
            nomes.append(partes[1] if len(partes) == 2 and partes[0].isdigit() else linha)
    return nomes


def recorte_central_quadrado(frame):
    """Recorta o quadrado central do frame (igual ao Teachable Machine faz
    com a imagem da webcam durante a coleta das amostras)."""
    h, w = frame.shape[:2]
    lado = min(h, w)
    y0 = (h - lado) // 2
    x0 = (w - lado) // 2
    return frame[y0:y0 + lado, x0:x0 + lado], (x0, y0, lado)


def preprocessar(recorte_bgr):
    """Converte o recorte para o formato de entrada do modelo:
    RGB, 224x224, valores normalizados no intervalo [-1, 1]."""
    img = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (TAMANHO_ENTRADA, TAMANHO_ENTRADA), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 127.5 - 1.0
    return np.expand_dims(img, axis=0)  # formato (1, 224, 224, 3)


def cor_da_classe(nome):
    return CORES.get(nome.lower(), (255, 255, 255))


def desenhar_painel(frame, nomes, probs, classe_idx, fps, gravando, caixa):
    """Desenha a caixa da região analisada, a classe prevista e as barras
    de confiança de todas as classes."""
    x0, y0, lado = caixa
    nome = nomes[classe_idx]
    conf = probs[classe_idx]
    cor = cor_da_classe(nome)

    # Região que o modelo está analisando
    cv2.rectangle(frame, (x0, y0), (x0 + lado, y0 + lado), cor, 2)

    # Resultado principal
    texto = f"{nome}: {conf * 100:.1f}%"
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame, texto, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, cor, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 140, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # Barras de probabilidade de cada classe
    base_y = frame.shape[0] - 25 * len(nomes) - 10
    for i, (n, p) in enumerate(zip(nomes, probs)):
        y = base_y + i * 25
        cv2.rectangle(frame, (10, y), (10 + 200, y + 18), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, y), (10 + int(200 * p), y + 18), cor_da_classe(n), -1)
        cv2.putText(frame, f"{n} {p * 100:4.1f}%", (220, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    if gravando:
        cv2.circle(frame, (frame.shape[1] - 25, 75), 10, (0, 0, 255), -1)
        cv2.putText(frame, "REC", (frame.shape[1] - 80, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Classificador de parafusos pela webcam")
    parser.add_argument("--modelo", default="modelo/keras_model.h5")
    parser.add_argument("--labels", default="modelo/labels.txt")
    parser.add_argument("--camera", type=int, default=0, help="índice da webcam (0, 1, ...)")
    parser.add_argument("--suavizacao", type=int, default=5,
                        help="nº de frames para média das previsões (reduz a 'tremedeira')")
    args = parser.parse_args()

    print("Carregando modelo...")
    modelo = carregar_modelo(args.modelo)
    nomes = carregar_labels(args.labels)
    print("Classes:", nomes)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Não foi possível abrir a webcam {args.camera}.")

    historico = deque(maxlen=max(1, args.suavizacao))
    gravador = None
    t_anterior = time.time()
    fps = 0.0
    os.makedirs("videos", exist_ok=True)
    os.makedirs("prints", exist_ok=True)

    print("Pressione R para gravar, S para print, Q para sair.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Falha ao ler a webcam.")
            break

        recorte, caixa = recorte_central_quadrado(frame)
        probs = modelo.predict(preprocessar(recorte), verbose=0)[0]

        # Média das últimas previsões para estabilizar o resultado
        historico.append(probs)
        probs_med = np.mean(historico, axis=0)
        classe_idx = int(np.argmax(probs_med))

        agora = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(agora - t_anterior, 1e-6))
        t_anterior = agora

        desenhar_painel(frame, nomes, probs_med, classe_idx, fps, gravador is not None, caixa)

        if gravador is not None:
            gravador.write(frame)

        cv2.imshow("Classificador de Parafusos - Teachable Machine", frame)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla in (ord("q"), 27):
            break
        elif tecla == ord("r"):
            if gravador is None:
                nome_arq = datetime.now().strftime("videos/resultado_%Y%m%d_%H%M%S.mp4")
                h, w = frame.shape[:2]
                gravador = cv2.VideoWriter(nome_arq, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                print("Gravando em", nome_arq)
            else:
                gravador.release()
                gravador = None
                print("Gravação finalizada.")
        elif tecla == ord("s"):
            nome_arq = datetime.now().strftime("prints/print_%Y%m%d_%H%M%S.png")
            cv2.imwrite(nome_arq, frame)
            print("Print salvo em", nome_arq)

    if gravador is not None:
        gravador.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()