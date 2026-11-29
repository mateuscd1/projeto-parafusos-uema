# Classificador de Pontas de Ferramenta com Teachable Machine

Projeto de Visão Computacional: classificação em tempo real, pela webcam, do
tipo de **ponta da ferramenta** (**Fenda**, **Phillips** e **Allen**) usando uma
CNN treinada no [Teachable Machine](https://teachablemachine.withgoogle.com/) e
executada em Python com TensorFlow/Keras e OpenCV.

> **Observação:** a proposta original era classificar a cabeça dos parafusos.
> Como eu não tinha esses parafusos e não consegui encontrá-los, o modelo foi
> treinado com a **ponta das ferramentas** correspondentes (chave de fenda,
> chave Phillips e chave Allen), que têm o mesmo formato de encaixe.

## Objetivo

Treinar uma rede neural convolucional capaz de reconhecer **objetos pequenos**
(a ponta de uma chave de fenda, Phillips ou Allen) e usá-la em tempo real pela webcam,
mostrando a classe prevista, a confiança de cada classe e o FPS. O projeto
inclui um script de avaliação que gera as métricas e a matriz de confusão em
um conjunto de teste separado.

## Classes

| Índice | Classe       | Descrição                                          |
|:------:|--------------|----------------------------------------------------|
| 0      | `Fenda`      | Chave de fenda: ponta chata, de lâmina reta        |
| 1      | `Phillips`   | Chave Phillips: ponta em cruz                      |
| 2      | `Allen`      | Chave Allen: ponta sextavada (chave em "L")        |
| 3      | `Background` | Sem ferramenta (só o fundo, mãos etc.)             |

A classe `Background` impede que o modelo "invente" uma ferramenta quando não
há nada na frente da câmera.

## Treinamento no Teachable Machine

1. Projeto do tipo **Image Project → Standard image model**.
2. Uma classe para cada categoria acima, com **mais de 1000 amostras por
   classe** capturadas pela webcam:

   | Classe     | Amostras |
   |------------|---------:|
   | Fenda      | 1005     |
   | Phillips   | 1006     |
   | Allen      | 1005     |
   | Background | 1003     |

3. Para o modelo generalizar, as amostras foram coletadas com **variação de
   iluminação** (luz natural, lâmpada, sombra), **variação de distância**
   (perto e longe da câmera), ângulos e posições diferentes dentro do quadro.
4. Treinamento com os parâmetros padrão do Teachable Machine (transfer
   learning sobre a MobileNet, entrada 224×224).
5. Exportação em **Tensorflow → Keras**, que gera `keras_model.h5` e
   `labels.txt` (copiados para a pasta `modelo/`).

## Estrutura das pastas

```
.
├── classificador_webcam.py   # classificação em tempo real pela webcam
├── avaliar_modelo.py         # métricas e matriz de confusão na pasta teste/
├── requirements.txt          # dependências do Python
├── modelo/
│   ├── keras_model.h5        # modelo exportado do Teachable Machine
│   └── labels.txt            # nomes das classes
├── dataset/                  # imagens usadas no treino (uma pasta por classe)
│   ├── Fenda/  Phillips/  Allen/  Background/
├── teste/                    # imagens NÃO usadas no treino (uma pasta por classe)
│   ├── Fenda/  Phillips/  Allen/  Background/
├── relatorio/                # relatório do projeto
└── videos/                   # vídeos gravados com a tecla R (fora do Git)
```

## Instalação

Requisitos: **Python 3.12** (o TensorFlow 2.18 não suporta o 3.13+) e uma webcam.

```powershell
# 1. Clonar o repositório
git clone https://github.com/<usuario>/classificador-parafusos-tm.git
cd classificador-parafusos-tm

# 2. Criar e ativar o ambiente virtual
python -m venv venv
venv\Scripts\activate          # Linux/macOS: source venv/bin/activate

# 3. Instalar as dependências (TensorFlow 2.18, tf-keras, OpenCV, matplotlib)
pip install -r requirements.txt
```

> O `.h5` do Teachable Machine foi gerado no Keras 2. Por isso o código define
> `TF_USE_LEGACY_KERAS=1` e usa o pacote `tf-keras`, além de remover o
> parâmetro `groups` da camada `DepthwiseConv2D`, que as versões novas não aceitam.

## Como rodar

### Classificador pela webcam

```powershell
python classificador_webcam.py
```

Opções:

```powershell
python classificador_webcam.py --camera 1          # usar outra webcam
python classificador_webcam.py --suavizacao 10     # média de mais frames (resultado mais estável)
python classificador_webcam.py --modelo modelo/keras_model.h5 --labels modelo/labels.txt
```

O modelo analisa o **quadrado central** da imagem (destacado na tela).
Posicione a ponta da ferramenta dentro dele.

### Teclas

| Tecla       | Ação                                                     |
|-------------|----------------------------------------------------------|
| `R`         | Inicia/para a gravação do vídeo (salvo em `videos/`)     |
| `S`         | Salva um print da tela (em `prints/`)                    |
| `Q` / `Esc` | Sai do programa                                          |

### Avaliação no conjunto de teste

Coloque imagens que **não foram usadas no treino** em `teste/<Classe>/` e rode:

```powershell
python avaliar_modelo.py --teste teste
```

O script mostra a acurácia, a precisão, o recall e o F1 de cada classe, além da
matriz de confusão, e salva a matriz em `matriz_confusao.png`.

## Vídeo de demonstração

🎥 **Link do vídeo:** _(adicionar aqui)_

## Resultados

### Conjunto de teste

| Classe     | Precisão | Recall | F1   | Amostras |
|------------|---------:|-------:|-----:|---------:|
| Fenda      |          |        |      |          |
| Phillips   |          |        |      |          |
| Allen      |          |        |      |          |
| Background |          |        |      |          |

**Acurácia geral:** _(preencher)_

![Matriz de confusão](matriz_confusao.png)

### Discussão

_(Comentar os acertos e erros: quais classes o modelo confunde, o efeito da
iluminação e da distância, as limitações e as possíveis melhorias.)_

## Tecnologias

- [Teachable Machine](https://teachablemachine.withgoogle.com/) (treinamento)
- Python 3.12, TensorFlow 2.18 + tf-keras
- OpenCV (webcam e interface)
- NumPy e Matplotlib (métricas e gráficos)
