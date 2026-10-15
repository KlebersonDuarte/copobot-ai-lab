# Como contribuir e estudar

## Fluxo de branches

- `main`: versão validada e utilizável.
- `develop`: integração das próximas etapas.
- `feat/<nome>`: uma funcionalidade por branch.
- `fix/<nome>`: correções isoladas.
- `docs/<nome>`: documentação sem mudança de comportamento.

Fluxo recomendado: atualizar `develop` → criar branch → implementar → testar → revisar diff → merge em `develop` → validar → merge em `main`.

## Conventional Commits

Formato: `tipo(escopo opcional): descrição curta`

- `feat:` nova funcionalidade
- `fix:` correção
- `test:` testes
- `docs:` documentação
- `refactor:` reorganização sem mudar comportamento
- `build:` dependências ou empacotamento
- `ci:` automação de integração contínua
- `chore:` manutenção

Exemplos: `feat(neuron): implement sigmoid activation`, `test(neuron): cover invalid inputs`. Prefira commits pequenos que expliquem uma decisão.

## Checklist antes do merge

1. Os testes passam (`python -m unittest discover -s tests -v` ou `pytest`).
2. O exemplo pode ser executado.
3. A documentação explica o porquê e como verificar.
4. Não há segredos, tokens, dados pessoais ou arquivos gerados no diff.
5. A mensagem do commit segue Conventional Commits.

## Princípio didático

Tente implementar antes de olhar a solução completa. Registre a hipótese, rode o teste, observe o resultado e só então compare com o código.
