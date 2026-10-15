# Fundamentos: o primeiro neurônio

## Modelo

Um neurônio artificial simples calcula uma soma ponderada das entradas, adiciona um viés e aplica uma função de ativação:

`z = x1*w1 + x2*w2 + b`

`prediction = sigmoid(z) = 1 / (1 + exp(-z))`

- **Entrada (`x`)**: informação recebida.
- **Peso (`w`)**: influência aprendida de cada entrada.
- **Viés (`b`)**: desloca a soma e permite mover o limiar.
- **Ativação**: converte a soma em uma saída não linear entre 0 e 1.

## Como o treino funciona

1. Inicializamos pesos e viés.
2. Fazemos uma previsão para cada exemplo.
3. Calculamos o erro entre previsão e resposta esperada.
4. Calculamos gradientes da perda em relação aos parâmetros.
5. Atualizamos os parâmetros na direção que reduz a perda.
6. Repetimos e verificamos exemplos que o modelo não viu durante cada atualização.

Nesta etapa usamos entropia cruzada binária e gradiente descendente em lote. O código mantém as operações explícitas para estudo.

## Por que AND e não XOR?

AND é linearmente separável, portanto um único neurônio consegue aprender uma fronteira de decisão adequada. XOR não é linearmente separável; precisamos de uma camada oculta ou de outra representação. Isso será demonstrado na etapa de redes multicamada.

## Experimentos

- Mude a taxa de aprendizado de `0.8` para `0.1` e `1.5`. Compare a rapidez e estabilidade.
- Altere o número de épocas e observe a perda.
- Inverta a ordem dos exemplos e compare os resultados.
- Tente adaptar a função de treino para XOR; anote a hipótese antes de executar.
