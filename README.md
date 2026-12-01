# Classificador de Parafusos com Teachable Machine

Projeto de Visão Computacional: classificação em tempo real, pela webcam, do
tipo de cabeça de parafuso (**Fenda**, **Phillips** e **Allen**) usando uma CNN
treinada no [Teachable Machine](https://teachablemachine.withgoogle.com/) e
executada em Python com TensorFlow/Keras e OpenCV.

## Objetivo

Treinar uma rede neural convolucional capaz de reconhecer **objetos pequenos**
(o encaixe da cabeça de um parafuso) e usá-la em tempo real pela webcam,
mostrando a classe prevista, a confiança de cada classe e o FPS. O projeto
inclui um script de avaliação que gera as métricas e a matriz de confusão em
um conjunto de teste separado.

## Classes

| Índice | Classe       | Descrição                                          |
|:------:|--------------|----------------------------------------------------|
| 0      | `Fenda`      | Encaixe reto, de uma única ranhura                 |
| 1      | `Phillips`   | Encaixe em cruz                                    |
| 2      | `Allen`      | Encaixe sextavado interno                          |
| 3      | `Background` | Sem parafuso ou ferramenta (só o fundo, mãos etc.) |

A classe `Background` impede que o modelo "invente" um parafuso quando não há
nada na frente da câmera.

## Treinamento no Teachable Machine

1. Projeto do tipo **Image Project → Standard image model**.
2. Uma classe para cada categoria acima, com **mais de 1000 amostras por
   classe** capturadas pela webcam:

   | Classe     | Amostras |
   |------------|---------:|
   | Fenda      | 1007     |
   | Phillips   | 1018     |
   | Allen      | 1002     |
   | Background | 1005     |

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
└── videos/                   # vídeos gravados com a tecla R (fora do Git)
```

## Instalação

Requisitos: **Python 3.12** (o TensorFlow 2.18 não suporta o 3.13+) e uma webcam.

```powershell
# 1. Clonar o repositório
git clone https://github.com/mateuscd1/projeto-parafusos-uema.git
cd projeto-parafusos-uema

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
Posicione o parafuso dentro dele.

### Teclas

| Tecla       | Ação                                                     |
|-------------|----------------------------------------------------------|
| `R`         | Inicia/para a gravação do vídeo (salvo em `videos/`)     |
| `S`         | Salva um print da tela (em `prints/`)                    |
| `1` a `4`   | Salva o recorte central em `teste/<Classe>/` (1 = Fenda, 2 = Phillips, 3 = Allen, 4 = Background) |
| `Q` / `Esc` | Sai do programa                                          |

### Avaliação no conjunto de teste

Coloque imagens que **não foram usadas no treino** em `teste/<Classe>/` e rode:

```powershell
python avaliar_modelo.py --teste teste
```

O script mostra a acurácia, a precisão, o recall e o F1 de cada classe, além da
matriz de confusão, e salva a matriz em `matriz_confusao.png`.


## Resultados

### Conjunto de teste

O conjunto de teste tem **219 imagens que não foram usadas no treino**,
capturadas em outra sessão com as teclas `1` a `4` do classificador (recorte
central de 224×224, como no Teachable Machine), em cenários diferentes dos do
treino: outra mesa, folha branca, monitor ao fundo e parafusos mais longe da câmera.

| Classe     | Precisão | Recall | F1   | Amostras |
|------------|---------:|-------:|-----:|---------:|
| Fenda      | 0.66     | 0.94   | 0.78 | 52       |
| Phillips   | 0.77     | 0.98   | 0.86 | 50       |
| Allen      | 1.00     | 0.66   | 0.79 | 64       |
| Background | 0.92     | 0.68   | 0.78 | 53       |

**Acurácia geral:** 80,37% (176 de 219 imagens)

Matriz de confusão (linhas = classe real, colunas = classe prevista):

| Real / Previsto  | Fenda | Phillips | Allen | Background |
|------------------|------:|---------:|------:|-----------:|
| Fenda            | **49**| 3        | 0     | 0          |
| Phillips         | 0     | **49**   | 0     | 1          |
| Allen            | 10    | 10       | **42**| 2          |
| Background       | 15    | 2        | 0     | **36**     |

![Matriz de confusão](matriz_confusao.png)

### Discussão

**Acertos.** Fenda e Phillips têm recall alto (0,94 e 0,98): quando um desses
parafusos aparece com a cabeça visível, o modelo quase sempre acerta. Allen tem
precisão de 1,00, ou seja, toda vez que o modelo respondeu "Allen" ele estava
certo.

**Erros do Allen (22 imagens).** Quase todos os erros do Allen são imagens em
que o parafuso aparece **pequeno, longe da câmera, na borda do quadro ou de
lado**, de forma que o sextavado interno não aparece. Nessas condições sobra
apenas um cilindro metálico na mão, e o modelo chuta Fenda ou Phillips. É o
problema central de *tiny objects*: o detalhe que diferencia as classes (o
formato do encaixe) ocupa poucos pixels depois que a imagem é reduzida para
224×224. No treino, o Allen aparecia em geral maior e com a cabeça voltada para
a câmera.

**Erros do Background (17 imagens).** No treino, o Background era quase só a
parede branca e a mão. No teste apareceram cenas novas (folha branca sobre a
mesa, monitor, a borda escura da mesa e um objeto cilíndrico) e o modelo
classificou a maioria delas como **Fenda**. Ele aprendeu "parede lisa = fundo";
uma linha escura e fina, como a borda da mesa, lembra a ranhura reta da Fenda.
Por isso a precisão da Fenda cai para 0,66: ela virou a classe "de sobra" para
o que o modelo não conhece.

**Iluminação e distância.** Com o parafuso perto e bem iluminado, os acertos
são consistentes. A distância é o fator que mais derruba o desempenho, mais do
que a luz.

**Confiança dos erros.** O modelo erra quase com a mesma convicção com que
acerta: a confiança média foi de 94,6% nos acertos e de 83,9% nos erros, e 25
dos 43 erros tiveram confiança de 90% ou mais. Os fundos novos, em especial,
foram classificados como Fenda com 96% a 99,9% de confiança.

| Limiar de confiança | Imagens aceitas | Acurácia nas aceitas | Erros restantes |
|---------------------|----------------:|---------------------:|----------------:|
| Nenhum              | 219 (100%)      | 80,37%               | 43              |
| 70%                 | 201 (91,8%)     | 83,08%               | 34              |
| 90%                 | 172 (78,5%)     | 85,47%               | 25              |

**Zoom digital.** Recortar só o centro do quadrado antes de classificar, sem
retreinar o modelo, **piorou** a acurácia: 73,97% com 80% do lado e 76,26% com
60%. O Allen melhora um pouco, mas a Fenda cai bastante, porque os parafusos
ficam maiores do que em qualquer exemplo de treino.

**Tempo de inferência.** Na CPU (AMD Ryzen 5 5600GT), `model.predict()` leva
cerca de 104 ms por quadro (~10 FPS); chamar o modelo direto, `model(x)`, leva
cerca de 55 ms.

**Limitações.** O modelo depende de o encaixe estar visível e grande no
quadrado central, e o fundo do treino era pouco variado (sempre a mesma parede).

**Possíveis melhorias.**
- Coletar o Background em mais ambientes (mesa, papel, monitor, objetos
  quaisquer) para o modelo parar de usar a Fenda como classe "de sobra".
- Coletar mais amostras de Allen de longe, na borda do quadro e inclinado.
- Aplicar aumento de dados (rotação, escala, brilho) no treino.
- Usar zoom digital só se o modelo for retreinado com o mesmo recorte.
- Usar um limiar de confiança (~70%) para mostrar "incerto", sabendo que ele
  resolve só parte dos erros.
- Trocar `model.predict()` por `model(x)` para dobrar o FPS na CPU.

## Tecnologias

- [Teachable Machine](https://teachablemachine.withgoogle.com/) (treinamento)
- Python 3.12, TensorFlow 2.18 + tf-keras
- OpenCV (webcam e interface)
- NumPy e Matplotlib (métricas e gráficos)


## 

Desenvolvido por João Mateus, aluno de graduação de Engenharia de Computação.