# CopoBot AI Lab 🤖

Laboratório didático para estudar como sistemas de IA aprendem, evoluem e controlam um robô simulado — começando pela matemática e construindo cada camada.

> **Estado atual:** Etapa 1 — neurônio artificial e treino de uma porta lógica AND. A simulação física, o aprendizado por reforço e o canal Python/C++ serão construídos em etapas posteriores.

## O que você vai construir

1. **Fundamentos:** neurônio, função de ativação, pesos, viés e função de perda.
2. **Redes neurais:** camadas, propagação direta, gradiente e retropropagação.
3. **Evolução:** população, seleção, mutação e algoritmo genético.
4. **Aprendizado por reforço:** ambiente, observações, ações, recompensa e política.
5. **Agente PPO:** treinamento e avaliação em ambiente controlado.
6. **Simulador C++:** física simplificada e troca de mensagens com Python.
7. **CopoBot:** agente aprende, progressivamente, a aproximar-se de um copo, agarrá-lo e levantá-lo.

## Requisitos

- Python 3.11 ou superior
- Git
- Terminal (PowerShell, Git Bash ou terminal do VS Code)

A etapa inicial não exige NumPy, PyTorch, GPU ou conexão com a internet.

## Começar no Windows

```powershell
# Clone o repositório depois de criá-lo no GitHub
git clone <URL-DO-SEU-REPOSITORIO>
cd copobot-ai-lab

py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
python examples/neuron_and.py
```

Se o PowerShell bloquear a ativação, use o terminal Git Bash ou execute diretamente `.venv\Scripts\python.exe`. Não é necessário alterar permanentemente a política de execução do Windows.

## Executar a primeira experiência

```bash
python examples/neuron_and.py
```

O programa treina um neurônio para aproximar a tabela verdade de AND. Os valores previstos devem ficar próximos de `0, 0, 0, 1` para as entradas `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`. Como a saída da sigmoide é contínua, não espere necessariamente valores exatamente iguais a zero ou um.

## Estrutura

```text
docs/                  explicações e trilha de estudo
examples/              programas executáveis
src/copobot/           código do pacote
  neural_networks/     neurônios e redes
  evolution/           algoritmos evolutivos
  reinforcement_learning/ ambientes e agentes
  environments/        tarefas simuladas
  robotics/            controle e integração do robô
simulator/cpp/         futuro simulador C++
tests/                 testes automatizados
experiments/            configurações e resultados reproduzíveis
scripts/                ferramentas de apoio
.github/workflows/      CI
```

## Como estudar este projeto

Para cada etapa: (1) leia o objetivo; (2) tente resolver o exercício; (3) execute o exemplo; (4) rode os testes; (5) explique com suas palavras por que funcionou; (6) só então avance. Consulte [`docs/roadmap.md`](docs/roadmap.md) e [`docs/mental-map.md`](docs/mental-map.md).

## Estado e limites

O CopoBot é um projeto educacional. No início, as experiências são determinísticas e pequenas para facilitar a depuração. Nenhum modelo será tratado como inteligente só porque produziu uma saída: mediremos desempenho em testes separados e compararemos com uma referência simples.

## Licença

Este projeto usa a licença MIT. Consulte [`LICENSE`](LICENSE).
