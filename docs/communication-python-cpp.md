# Comunicação Python ↔ C++

São duas decisões diferentes:

- **JSON** é um formato textual para estruturar dados, por exemplo `{"version": 1, "observation": [0.2, 0.7]}`.
- **UDP** é um protocolo de transporte de datagramas; não define a estrutura do conteúdo e não garante entrega, ordem ou ausência de duplicatas.

O projeto começará testando a lógica sem rede. Quando houver um simulador C++, definiremos mensagens versionadas, validação, limites de tamanho, timeouts e comportamento quando o simulador não responder. A comunicação será local e didática; não exponha uma porta de controle de robô à internet.
