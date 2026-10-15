# Roadmap de aprendizagem

## Etapa 1 — Neurônio artificial (branch `feat/neuron-from-scratch`)

**Objetivo:** entender como entradas, pesos, viés e ativação geram uma previsão.

- [x] Implementar sigmoide e neurônio sem framework de IA.
- [x] Treinar o neurônio para a tabela verdade AND com descida do gradiente.
- [x] Testar matemática, validação e convergência.
- [ ] Exercício: altere a taxa de aprendizado e compare a convergência.
- [ ] Desafio: tente treinar XOR e observe por que um único neurônio não resolve o problema.

**Concluído quando:** testes passam e você consegue explicar `z = Σ(xᵢwᵢ) + b` e `ŷ = sigmoid(z)`.

## Etapa 2 — Rede neural multicamada (`feat/neural-network`)

Adicionar camadas, cálculo de perda e backpropagation. Treinar XOR e comparar com o neurônio simples.

## Etapa 3 — Algoritmos genéticos (`feat/genetic-algorithm`)

Criar população, avaliação de aptidão, seleção, cruzamento e mutação. Comparar várias sementes e medir a melhor aptidão por geração.

## Etapa 4 — Ambiente e Q-learning (`feat/rl-environment`)

Construir ambiente pequeno com estados, ações, recompensa, transições e término de episódio. Implementar baseline aleatório antes do agente.

## Etapa 5 — PPO (`feat/ppo-agent`)

Introduzir PyTorch e PPO somente depois de compreender a interação agente/ambiente e a função de recompensa. Medir sucesso em episódios não usados no treino.

## Etapa 6 — Simulador C++ e protocolo (`feat/cpp-simulator`)

Implementar simulação física simplificada e mensagens versionadas entre Python e C++ (primeiro JSON em processo; depois UDP local). Tratar timeouts, mensagens malformadas e encerramento.

## Etapa 7 — CopoBot (`feat/copobot-grasping`)

Aumentar a tarefa em estágios: localizar o copo → aproximar → alinhar → agarrar → levantar. Definir métricas e limites de segurança; não saltar diretamente para a tarefa completa.

## Critério de qualidade para todas as etapas

- Testes automatizados e exemplo executável.
- Baseline para comparação.
- Configuração e sementes registradas quando houver aleatoriedade.
- Documentação do que funcionou, do que falhou e dos próximos experimentos.
