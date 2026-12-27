# Demonstração de rede neural

Desenhe um animal e veja uma rede neural densa classificá-lo no navegador: gato, cachorro, coelho, peixe, pássaro ou borboleta.

**Para usar:** abra https://jcaminha.github.io/demo-rede-neural/ ou baixe `index.html` e abra no navegador, sem internet nem instalação.

## O que a página mostra

- O desenho entrando na rede e as camadas se acendendo com as ativações reais.
- Os pesos, a soma ponderada, a ReLU e o softmax de cada neurônio.
- Como a rede foi treinada, o acerto por animal e os limites dela.

## A rede

Entrada de 28×28 pixels, camadas ocultas de 128 e 64 neurônios (ReLU) e 6 saídas (softmax), com 109.126 parâmetros. Foi treinada com 360 mil desenhos e acerta 86% de 30 mil desenhos que nunca viu.

## Refazer o treino

Requer Python 3 com NumPy e Node.js.

```sh
cd treino
./baixar.sh            # dados, cerca de 330 MB
python3 train.py 60    # treina em NumPy
python3 export.py      # reduz os pesos a int8
node check.js          # testa o código da página e escolhe os exemplos
python3 build.py       # gera ../index.html
```

Para mudar só a página, edite `treino/page.html` ou `treino/core.js` e rode `python3 build.py`.

## Licença e créditos

O código está sob a [licença MIT](LICENSE).

Dados de treino e exemplos: [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), Google, licença [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt-br), adaptados.
