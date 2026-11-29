"""
Avaliação do modelo em um conjunto de TESTE (imagens que NÃO foram usadas
no treinamento). Gera acurácia, relatório por classe e matriz de confusão
para a seção "Resultados e Discussão" do relatório.

Estrutura esperada da pasta de teste (nomes iguais aos do labels.txt):
    teste/
        Fenda/       img1.jpg, img2.jpg, ...
        Phillips/    ...
        Allen/       ...
        Background/  ...

Uso:
    python avaliar_modelo.py --teste teste
"""

import argparse
import os

import cv2
import numpy as np

from classificador_webcam import carregar_labels, carregar_modelo, preprocessar, recorte_central_quadrado

EXTENSOES = (".jpg", ".jpeg", ".png", ".bmp")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="modelo/keras_model.h5")
    parser.add_argument("--labels", default="modelo/labels.txt")
    parser.add_argument("--teste", default="teste")
    args = parser.parse_args()

    modelo = carregar_modelo(args.modelo)
    nomes = carregar_labels(args.labels)
    n = len(nomes)
    matriz = np.zeros((n, n), dtype=int)  # linhas = real, colunas = previsto

    for idx_real, nome in enumerate(nomes):
        pasta = os.path.join(args.teste, nome)
        if not os.path.isdir(pasta):
            print(f"[aviso] pasta não encontrada: {pasta}")
            continue
        for arq in sorted(os.listdir(pasta)):
            if not arq.lower().endswith(EXTENSOES):
                continue
            img = cv2.imread(os.path.join(pasta, arq))
            if img is None:
                continue
            recorte, _ = recorte_central_quadrado(img)
            probs = modelo.predict(preprocessar(recorte), verbose=0)[0]
            matriz[idx_real, int(np.argmax(probs))] += 1

    total = matriz.sum()
    if total == 0:
        raise SystemExit("Nenhuma imagem de teste encontrada.")

    print(f"\nTotal de imagens de teste: {total}")
    print(f"Acurácia geral: {np.trace(matriz) / total * 100:.2f}%\n")

    print(f"{'Classe':<12}{'Precisão':>10}{'Recall':>10}{'F1':>10}{'Amostras':>10}")
    for i, nome in enumerate(nomes):
        tp = matriz[i, i]
        prec = tp / matriz[:, i].sum() if matriz[:, i].sum() else 0
        rec = tp / matriz[i, :].sum() if matriz[i, :].sum() else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        print(f"{nome:<12}{prec:>10.2f}{rec:>10.2f}{f1:>10.2f}{matriz[i, :].sum():>10}")

    print("\nMatriz de confusão (linhas = real, colunas = previsto):")
    print(" " * 12 + "".join(f"{nm[:10]:>11}" for nm in nomes))
    for i, nome in enumerate(nomes):
        print(f"{nome[:11]:<12}" + "".join(f"{v:>11}" for v in matriz[i]))

    # Salva a matriz de confusão como imagem para colocar no relatório
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(matriz, cmap="Blues")
        ax.set_xticks(range(n), nomes, rotation=30)
        ax.set_yticks(range(n), nomes)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real")
        ax.set_title("Matriz de confusão - conjunto de teste")
        for i in range(n):
            for j in range(n):
                cor = "white" if matriz[i, j] > matriz.max() / 2 else "black"
                ax.text(j, i, matriz[i, j], ha="center", va="center", color=cor)
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig("matriz_confusao.png", dpi=150)
        print("\nImagem salva: matriz_confusao.png")
    except ImportError:
        print("\n(matplotlib não instalado: imagem da matriz não foi gerada)")


if __name__ == "__main__":
    main()