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
    1..4 -> salva o recorte central (224x224, sem o painel) em ./teste/<Classe>
            1 = 1ª classe do labels.txt, 2 = 2ª, ... (monta o conjunto de teste)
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
INTERVALO_CAPTURA = 0.25  # segundos mínimos entre capturas (segurar a tecla não gera fotos repetidas)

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


def abrir_camera(indice):
    """Abre a webcam. No Windows tenta primeiro o DirectShow: com o backend
    padrão (MSMF) algumas câmeras, como a Iriun Webcam, abrem mas não
    entregam nenhum frame."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if os.name == "nt" else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(indice, backend)
        if cap.isOpened():
            for _ in range(20):  # a câmera pode demorar alguns frames para "acordar"
                ok, _frame = cap.read()
                if ok:
                    return cap
        cap.release()
    return None


def proximo_indice(pasta):
    """Próximo número livre para nomear as imagens da pasta (0.jpg, 1.jpg, ...)."""
    numeros = [int(os.path.splitext(a)[0]) for a in os.listdir(pasta)
               if os.path.splitext(a)[0].isdigit()]
    return max(numeros, default=-1) + 1


def salvar_amostra_teste(recorte_bgr, pasta):
    """Salva o recorte central redimensionado para 224x224 (igual às amostras
    do Teachable Machine) e devolve o caminho do arquivo."""
    os.makedirs(pasta, exist_ok=True)
    img = cv2.resize(recorte_bgr, (TAMANHO_ENTRADA, TAMANHO_ENTRADA), interpolation=cv2.INTER_AREA)
    caminho = os.path.join(pasta, f"{proximo_indice(pasta)}.jpg")
    cv2.imwrite(caminho, img)
    return caminho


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
    parser.add_argument("--teste", default="teste",
                        help="pasta onde as teclas 1..4 salvam as amostras de teste")
    args = parser.parse_args()

    print("Carregando modelo...")
    modelo = carregar_modelo(args.modelo)
    nomes = carregar_labels(args.labels)
    print("Classes:", nomes)

    cap = abrir_camera(args.camera)
    if cap is None:
        raise SystemExit(
            f"Não foi possível ler a webcam {args.camera}. Confira se ela não está aberta "
            "em outro programa (navegador, Teams, OBS), se o app do celular está conectado "
            "(no caso da Iriun) ou tente outro índice com --camera 1.")

    historico = deque(maxlen=max(1, args.suavizacao))
    gravador = None
    t_anterior = time.time()
    fps = 0.0
    os.makedirs("videos", exist_ok=True)
    os.makedirs("prints", exist_ok=True)
    ultima_captura = 0.0
    capturas = {n: 0 for n in nomes}  # amostras salvas nesta execução
    aviso, aviso_ate = "", 0.0

    falhas_seguidas = 0
    print("Pressione R para gravar, S para print, Q para sair.")
    print("Teclas de captura do conjunto de teste:",
          ", ".join(f"{i + 1} = {n}" for i, n in enumerate(nomes[:9])))
    while True:
        ok, frame = cap.read()
        if not ok:
            falhas_seguidas += 1
            if falhas_seguidas >= 30:  # tolera falhas momentâneas (ex.: Wi-Fi da Iriun)
                print("Falha ao ler a webcam: a câmera parou de enviar imagens.")
                break
            continue
        falhas_seguidas = 0

        recorte, caixa = recorte_central_quadrado(frame)
        recorte_limpo = recorte.copy()  # o painel é desenhado por cima do frame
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

        # Aviso da última captura (fica fora do vídeo gravado)
        if time.time() < aviso_ate:
            cv2.putText(frame, aviso, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2, cv2.LINE_AA)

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
        elif ord("1") <= tecla <= ord("9") and tecla - ord("1") < len(nomes):
            if agora - ultima_captura >= INTERVALO_CAPTURA:
                classe = nomes[tecla - ord("1")]
                caminho = salvar_amostra_teste(recorte_limpo, os.path.join(args.teste, classe))
                capturas[classe] += 1
                ultima_captura = agora
                aviso = f"Teste/{classe}: {capturas[classe]} salvas nesta sessao"
                aviso_ate = agora + 1.5
                print("Amostra de teste salva em", caminho)

    if gravador is not None:
        gravador.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()