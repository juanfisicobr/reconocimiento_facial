# Sistema de Reconhecimento Facial com TensorFlow (Friends)

Este repositório contém a solução para o desafio de projeto **"Criando um Sistema de Reconhecimento Facial do Zero"** da [DIO.me](https://www.dio.me/).

O objetivo principal é construir um pipeline completo capaz de **detectar** e **reconhecer** múltiplas faces simultaneamente em uma imagem, exibindo a caixa delimitadora, o rótulo da identidade e a pontuação de confiança.

---

## Resultado Obtido

Exemplo de inferência em uma imagem grupal do elenco da série *Friends* (fora do conjunto de referência):

![Resultado do Reconhecimento Facial](assets/resultado_friends1.png)

> *Todas as 6 identidades foram detectadas e classificadas corretamente: `rachel_green`, `ross_geller`, `chandler_bing`, `monica_geller`, `phoebe_buffay` e `joey_tribbiani`.*

---

## Arquitetura da Solução

O sistema foi implementado em duas etapas principais:

1. **Detecção Facial (`MTCNN`)**
   * Localiza as coordenadas $(x, y, w, h)$ de todos os rostos presentes na imagem.
   * Aplica uma margem adicional (~14%) ao redor de cada recorte para preservar traços faciais completos.
   * Filtra detecções com baixa confiança (`min_conf_det`).

2. **Extração de Embeddings e Reconhecimento (`FaceNet` + Similaridade do Cosseno)**
   * Cada recorte facial é redimensionado para $160 \times 160$ pixels e convertido em um vetor de características (*embedding*) normalizado via norma $L_2$ utilizando o modelo `keras-facenet`.
   * Durante a construção do banco de dados (`banco_friends.json`), é calculado um **protótipo médio** para cada personagem a partir de suas imagens de referência.
   * Na inferência, cada rosto detectado é comparado com o banco usando **similaridade do cosseno**:
     $$\text{similaridade}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
   * Caso a maior pontuação supere o limiar configurado (`umbral = 0.50`), o rótulo correspondente é atribuído; caso contrário, o rosto é marcado como `desconhecido`.

---

## Estrutura do Projeto

```text
├── notebooks/
│   └── reconocimiento_facial.ipynb   # Notebook completo executado no Google Colab
├── assets/
│   └── resultado_friends1.png        # Imagem de saída com as detecções
├── banco_friends.json                # Embeddings médios normalizados por personagem
└── README.md
```

### Estrutura esperada do Dataset
```text
friends_dataset/
├── chandler_bing/
├── joey_tribbiani/
├── monica_geller/
├── phoebe_buffay/
├── rachel_green/
├── ross_geller/
└── test/                             # Imagens grupais para validação
```

---

## 📦 Download do projeto

Você pode baixar o arquivo compactado com os recursos/código do projeto aqui:

[Baixar arquivo .zip](./assets/friends_dataset.zip)

---
## Como Executar

1. Abra o notebook `notebooks/reconocimiento_facial.ipynb` no **Google Colab**.
2. Faça o upload do arquivo `friends_dataset.zip` com as pastas dos personagens.
3. Execute as células em ordem para:
   * Descompactar o dataset;
   * Instalar as dependências:
     ```bash
     pip install tensorflow opencv-python mtcnn keras-facenet scikit-learn matplotlib
     ```
   * Gerar e salvar o arquivo `banco_friends.json`;
   * Executar a inferência e salvar a imagem de saída.

---

## Limitações e Melhorias Futuras

* **Variação de pose e iluminação**: perfis muito fechados ou oclusões severas (ex.: óculos escuros) podem reduzir a pontuação de similaridade.
* **Alinhamento facial**: utilizar os *keypoints* (olhos e nariz) retornados pelo MTCNN para alinhar os rostos antes da extração do embedding.
* **Classificador supervisionado**: em cenários com muitas variações visuais por identidade, treinar um `SVC` sobre os embeddings ou armazenar múltiplos protótipos por pessoa pode aumentar a robustez.

---

## Referências

* [Detecção Facial (Colab de referência - DIO)](https://colab.research.google.com/drive/1QnC7lV7oVFk5OZCm75fqbLAfD9qBy9bw?usp=sharing)
* [Detecção e Classificação de Objetos (Colab de referência - DIO)](https://colab.research.google.com/drive/1xdjyBiY75MAVRSjgmiqI7pbRLn58VrbE?usp=sharing)
