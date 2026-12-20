# <img src="assets/logo.svg" alt="logo" width="128" height="128" align="middle"> Space Invaders

Projeto de FAA: comparação de três agentes para o Space Invaders usando Cross-Entropy Method (CEM), algoritmo genético (GA) e Q-learning (RL).

O jogo usa o `ai-game-framework` e o servidor e visualizador do [template da disciplina](https://detiuaveiro.github.io/ai-space-invader-template/).

## Group Identification

| Número | Nome          | E-mail             |
| ------ | ------------- | ------------------ |
| 104179 | Eduardo Alves | eduardoalves@ua.pt |

- **Curso:** Mestrado em Engenharia de Computadores e Telemática
- **Unidade curricular:** FAA
- **Ano letivo:** 2026/2027
- **Data:** 17 de dezembro de 2026
- **Tema:** Space Invaders

[Instalação e execução](#instalação-e-execução) · [Arquitetura](#agent-architecture) · [Resultados](#avaliação-principal) · [Experiências complementares](#experiências-complementares) · [Reprodução](#reproduzir-as-experiências)

## Instalação e execução

O ambiente de referência é **CPython 3.11**. As versões fixadas em `requirements-evaluation.txt`, incluindo NumPy 2.4.6, websockets 17.4 e Matplotlib 3.11.2, exigem Python **3.11 ou superior**; Python 3.10 não consegue instalar este conjunto de dependências.

### Windows — PowerShell

Na pasta do projeto:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-evaluation.txt
.\.venv\Scripts\Activate.ps1
```

Se o comando `py` não estiver disponível, substituir apenas a primeira linha pelo caminho do executável Python 3.11 instalado. Por exemplo:

```powershell
& 'C:\Python311\python.exe' -m venv .venv
```

Depois de ativar o ambiente, escolher um agente:

```text
make cem
make evolutionary
make reinforcement
```

O GNU Make é instalado no ambiente virtual no Windows. Se a ativação do PowerShell estiver bloqueada, executar diretamente, por exemplo:

```powershell
.\.venv\Scripts\make.exe cem
```

### Linux — terminal

É necessário ter Python 3.11 com suporte a `venv` e GNU Make instalados. Na pasta do projeto:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-evaluation.txt
source .venv/bin/activate
```

O ambiente virtual deve ser criado no sistema onde será executado; não reutilizar um ambiente Windows em Linux, nem o inverso.

Os comandos são os mesmos:

```bash
make cem
make evolutionary
make reinforcement
```

Por omissão, cada comando inicia o servidor, espera um segundo e liga o agente quando o servidor estiver pronto. Abrir **http://localhost:8765/** para ver o jogo. `Ctrl+C` termina o agente e o servidor criados pelo comando. Executar um agente de cada vez na mesma porta.

O alvo `make current` continua disponível como alias de `make cem`. O executável Python e os parâmetros do jogo podem ser definidos no comando:

```text
make cem SEED=17 FPS=30 PORT=8765 DELAY=1
make cem PYTHON=python
```

Para usar o visualizador original no navegador, manter `PORT=8765`: a sua ligação WebSocket está fixada nessa porta. Alterar `PORT` configura o servidor e o agente, mas não atualiza o visualizador.

### Servidor e agentes separados

Os comandos do servidor e dos três agentes automáticos funcionam nos dois sistemas. Ativar o ambiente virtual em **ambos os terminais**, na raiz do projeto. Iniciar o servidor no primeiro:

```text
python -m server.server --seed 7 --fps 30
```

Noutro terminal, executar um agente:

```text
python -m agents.cem_agent live --params models/current.json
python -m agents.evolutionary_agent live --params models/evolutionary.json
python -m agents.reinforcement_agent live --params models/reinforcement.json
```

Os agentes de exemplo do professor também estão disponíveis:

```text
python -m agents.dummy_agent --seed 7 --uri ws://localhost:8765/ws
python -m agents.manual_agent
```

Em terminais com `termios`, o agente manual usa A/D e espaço. No Windows, A/D seguidos de Enter permitem mover o jogador. Para terminar o agente manual, usar Ctrl+C. As opções do servidor são:

| Opção          | Valor por omissão | Descrição                             |
| -------------- | ----------------- | ------------------------------------- |
| `--host`, `-H` | `0.0.0.0`         | Endereço de escuta                    |
| `--port`, `-p` | `8765`            | Porta HTTP e WebSocket `/ws`          |
| `--seed`, `-s` | Aleatória         | Seed do gerador do jogo               |
| `--fps`, `-f`  | `30`              | Atualizações da simulação por segundo |

Com uma seed fixa, o reset reinicia o gerador aleatório com essa seed. Reproduzir a mesma trajetória exige também a mesma sequência de ações e atualizações.

## Jogo e objetivo

O objetivo é maximizar a pontuação, completar ondas e preservar vidas. O tema permite comparar métodos de aprendizagem num ambiente local com episódios reproduzíveis. Os dados são gerados pelo próprio jogo; não é usado um dataset externo.

As regras do template são:

- O jogador move uma célula para oeste ou este e dispara com intervalo mínimo de 0,5 segundos.
- Uma colisão com um alien em mergulho custa uma vida e repõe a pontuação do último checkpoint.
- Um alien em mergulho que chega ao fundo custa 10 pontos, sem baixar do checkpoint.
- Completar uma onda dá 100 pontos, cria um checkpoint e inicia a onda seguinte.
- A velocidade de mergulho cresce de 8 até 14, com incrementos de 0,5 por onda e 0,01 por ponto.
- O intervalo entre mergulhos desce de 3 até 1 segundo, com reduções de 0,2 por onda e 0,005 por ponto.
- Há inicialmente um mergulho simultâneo, mais um a cada duas ondas, até três.
- A partir da terceira onda, a formação tem três filas e 15 aliens.

## Organização dos ficheiros

| Método             | Agente, treino e avaliação      | Gráficos                        | Modelo usado pelo Make      |
| ------------------ | ------------------------------- | ------------------------------- | --------------------------- |
| CEM                | `agents/cem_agent.py`           | `agents/cem_plots.py`           | `models/current.json`       |
| Algoritmo genético | `agents/evolutionary_agent.py`  | `agents/evolutionary_plots.py`  | `models/evolutionary.json`  |
| Q-learning         | `agents/reinforcement_agent.py` | `agents/reinforcement_plots.py` | `models/reinforcement.json` |

O módulo CEM também contém o launcher dos três agentes e a avaliação conjunta. Nos ficheiros de resultados, o identificador `current` corresponde ao CEM.

`server/` contém o jogo, servidor e visualizador originais. `tests/` contém os testes do template e dos agentes. `models/` guarda os modelos e históricos de treino; `results/` guarda medições, protocolos, traces e figuras.

## Agent Architecture

### Observações e ações

Os agentes recebem a posição do jogador, aliens, lasers, pontuação, onda, vidas e `valid_actions`. Usam as observações e o seu histórico para estimar movimento e perigo. Não consultam o estado interno do simulador ou do RNG do servidor.

As ações são `move WEST`, `move EAST`, `shoot` ou esperar. Na avaliação headless, aplica-se no máximo uma ação legal antes de avançar o jogo original em `1 / fps` segundos; todos os resultados publicados usam 30 FPS.

No jogo live, os agentes decidem a partir de observações distintas e ignoram repetições idênticas. O servidor envia normalmente uma atualização por tick. Esta deduplicação não é um limitador estrito de uma ação por tick quando chegam broadcasts adicionais do frontend.

```mermaid
flowchart LR
    O[Observação pública] --> P[Previsão e avaliação de perigo]
    P --> C[Controlador com parâmetros CEM]
    P --> G[Controlador com parâmetros GA]
    O --> S[Estado compacto com previsão e perigo]
    S --> Q[Tabela Q]
    C --> A[Ação legal ou esperar]
    G --> A
    Q --> A
    A --> J[Jogo]
    J --> O
    J --> R[Recompensa durante o treino]
    R --> Q
```

_Figura 1. CEM e GA ajustam o mesmo controlador preditivo. O encoder do Q-learning prepara um estado compacto com previsões de mira e informação de perigo. A política aprende valores das ações, e a recompensa atualiza a tabela durante o treino._

### CEM e algoritmo genético

O controlador prevê onde um laser poderá intercetar um alien, dá prioridade a ameaças e avalia colunas de fuga. CEM e GA ajustam os mesmos nove parâmetros:

| Parâmetro         | Intervalo | Efeito                                       |
| ----------------- | --------- | -------------------------------------------- |
| `aim_tolerance`   | 0,25–0,79 | Tolerância da interceção prevista            |
| `move_penalty`    | 0–0,30    | Custo de mudar de coluna                     |
| `danger_horizon`  | 0,12–0,60 | Horizonte de previsão do perigo, em segundos |
| `dodge_margin`    | 0,02–0,45 | Margem de segurança da fuga                  |
| `diver_priority`  | 0,50–4,00 | Peso dos aliens em mergulho                  |
| `covered_weight`  | 0–0,60    | Peso dos alvos já cobertos por lasers        |
| `lead_scale`      | 0,50–1,30 | Antecipação do movimento                     |
| `shoot_threshold` | 0,20–0,85 | Qualidade mínima para disparar               |
| `shot_bias`       | 0–0,60    | Preferência por aproveitar um tiro           |

Os vetores dos nove parâmetros de pesquisa são normalizados para [0,1] durante a otimização. Ambos partem dos parâmetros padrão, com dispersão inicial de 0,25.

O **CEM** amostra candidatos de uma distribuição gaussiana e atualiza-a com os melhores 25%. A suavização é 0,6 e o desvio mínimo é 0,025. O **GA** usa torneios de tamanho 3, crossover BLX-alpha de 0,5, mutação gaussiana por gene com probabilidade 1/9 e desvio de 10% do intervalo, e elitismo de dois indivíduos.

Os treinos publicados de cada método usam três seeds do otimizador, **42, 43 e 44**. Por réplica são quatro gerações de oito candidatos, jogos de treino nas seeds **0–5** e validação em **1000–1003**, com limite de 60 segundos. Incluindo a referência inicial e a validação, são **218 avaliações de episódios por réplica**, ou 654 por método. Os comandos de reprodução especificam estes valores, que podem diferir dos valores por omissão da CLI.

Esta comparação mantém a arquitetura, o espaço de pesquisa e o orçamento de avaliações. Quatro gerações e uma população de oito permitem repetir o estudo num portátil, mas cobrem apenas uma pequena parte do espaço de pesquisa.

### Q-learning

A política escolhe diretamente entre as quatro ações. O estado tabular representa qualidades previstas de tiro à esquerda, na coluna atual e à direita, direção do alvo, bordas e cobertura por lasers. Em perigo, usa uma descrição compacta da segurança e do mergulho. Os cálculos usam a dinâmica conhecida e o histórico público. Na escolha gulosa, seleciona a ação legal de maior valor Q. Nos estados ainda sem entrada na tabela, usa a primeira ação legal na ordem disparar, oeste, este, esperar, equivalente ao desempate entre valores Q iniciais iguais.

A atualização é:

```text
Q(s,a) ← Q(s,a) + alpha × [r + gamma × max_legal Q(s',a') − Q(s,a)]
```

O bootstrap é zero no game over e mantém-se quando o episódio termina pelo limite de tempo. Na avaliação e no jogo live, epsilon é zero e a tabela fica congelada.

O treino original usa **1000 episódios por seed**, seeds de treino **42, 43 e 44**, jogos sorteados do conjunto **0–999** e validação em **1000–1003**, inicialmente e a cada 100 episódios. No total são **3000 episódios**, **3 130 593 passos de treino** e **132 episódios de validação**.

Os parâmetros são `alpha=0.15`, `gamma=0.99` e epsilon a descer de 1 para 0,05 nos primeiros 85% dos episódios. A recompensa de treino é:

```text
r = delta_score / 10 − 15 × vidas_perdidas + 0.8 × (gamma × Phi_seguinte − Phi_atual)
Phi = 1.5 × qualidade_tiro_atual + 0.25 × min(2, distancia_seguranca)
```

No estado terminal, o potencial é zero. A escala da pontuação mantém as recompensas pequenas; a penalização por vida favorece a sobrevivência; o potencial acrescenta um sinal entre acertos. O desconto 0,99 privilegia consequências próximas, numa escala de cerca de 100 passos, ou 3,3 segundos. A discretização reduz a tabela, mas perde informação sobre configurações distintas dos aliens.

O GA corresponde à Aula 02, slides 56–57 (páginas 149–150 do PDF agregado). Q-learning consta da Aula 13 do [programa de FAA](https://github.com/detiuaveiro/faa#2-topics); essa aula não está no PDF fornecido. CEM enquadra-se na otimização sem derivadas permitida pelo enunciado.

## Avaliação principal

Comparam-se os três agentes com dois baselines: o **dummy aleatório** do professor e um **script simples** que dispara quando pode e segue o alien mais próximo.

Cada modelo é escolhido pela maior pontuação média em validação; os empates favorecem menos vidas perdidas e depois mais ondas. As seeds de teste não participam na seleção:

| Método     | Médias de validação das seeds de treino 42 / 43 / 44 | Modelo selecionado     |
| ---------- | ---------------------------------------------------- | ---------------------- |
| CEM        | 1467,5 / 1587,5 / 1582,5                             | Seed 43, geração 2     |
| GA         | 1342,5 / 1542,5 / 1580,0                             | Seed 44, geração 3     |
| Q-learning | 697,5 / 817,5 / 860,0                                | Seed 44, episódio 1000 |

O teste usa **30 seeds novas, 4000–4029**, a 30 FPS, até 60 segundos ou game over. São **150 episódios**. As métricas são a pontuação final `score`, ondas concluídas (`wave - 1`), vidas perdidas (`3 - lives`) e fração de episódios que atinge o limite.

A tabela apresenta **média ± desvio padrão amostral entre jogos**. As mesmas seeds emparelham as condições iniciais, embora as ações possam alterar os aliens disponíveis para escolhas aleatórias futuras.

| Agente          |        Pontuação | Ondas concluídas | Vidas perdidas | Atingiu 60 s |
| --------------- | ---------------: | ---------------: | -------------: | -----------: |
| Dummy aleatório |  225,33 ± 106,79 |      1,50 ± 0,63 |    3,00 ± 0,00 |           0% |
| Script simples  |  398,67 ± 105,23 |      2,17 ± 0,53 |    3,00 ± 0,00 |           0% |
| CEM             |  1555,00 ± 54,25 |      7,00 ± 0,00 |    0,00 ± 0,00 |         100% |
| GA              |  1551,00 ± 39,68 |      7,00 ± 0,00 |    0,00 ± 0,00 |         100% |
| Q-learning      | 1036,33 ± 125,79 |      4,97 ± 0,41 |    1,10 ± 0,92 |       96,67% |

![Comparação principal](results/comparison/figures/agent_comparison.png)

_Figura 2. Resultados dos 30 jogos por política. Os pontos são episódios; os marcadores e barras mostram média e desvio padrão entre jogos._

CEM e GA completam sete ondas sem perder vidas em todos os episódios, com quatro pontos de diferença entre médias. Q-learning supera os baselines e chega ao limite em 29 dos 30 jogos, mas perde mais vidas. A comparação mede os agentes obtidos: RL usa outra representação e mais dados de treino do que CEM e GA.

Dados: [episódios](results/comparison/episodes.csv), [resumo](results/comparison/summary.json), [manifesto](results/comparison/manifest.json).

### Aprendizagem e comportamento

![Treino CEM](results/comparison/figures/learning_curve.png)

_Figura 3. Treino CEM selecionado, seed 43. O eixo horizontal conta episódios avaliados, incluindo validação. As zonas sombreadas representam média ± desvio padrão amostral entre jogos. A geração 2 fornece o modelo escolhido, mesmo havendo uma média de treino posterior mais alta._

![Treino GA](results/evolutionary/figures/learning_curve.png)

_Figura 4. Treino GA selecionado, seed 44. As zonas sombreadas representam média ± desvio padrão amostral entre jogos. Com o mesmo orçamento de avaliações do CEM, a geração 3 dá a melhor validação._

![Treino Q-learning](results/reinforcement/figures/learning_curve.png)

_Figura 5. Treino Q-learning selecionado, seed 44. Os painéis mostram a pontuação do jogo, a soma não descontada das recompensas por episódio e epsilon. As estatísticas de treino resumem blocos de 100 episódios entre validações. As zonas sombreadas representam média ± desvio padrão amostral dos episódios de treino e dos jogos de validação, respetivamente. Os valores de treino no ponto inicial correspondem à inicialização. A validação oscila ao longo do treino, apesar da melhoria da pontuação média._

![Diagnóstico Q-learning](results/reinforcement/figures/episode_diagnostic.png)

_Figura 6. Episódio completo na primeira seed de teste, 4000: 810 pontos, quatro ondas concluídas e uma vida restante. As colisões aos 39,93 e 45,30 segundos causam rollback da pontuação._

As curvas mostram por que a seleção usa validação em vez do último modelo treinado. O diagnóstico mostra que o RL consegue progredir, mas ainda falha defensivamente. A representação compacta e a escolha aprendida das ações são diferenças importantes face ao controlador preditivo.

## Experiências complementares

O estudo segue o [protocolo](results/extended/protocol.json), que define as condições, seeds e orçamento das experiências complementares. Usa **30 novas seeds, 5000–5029**, para estudar três perguntas:

| Pergunta                                   | Avaliação                                          | Episódios |
| ------------------------------------------ | -------------------------------------------------- | --------: |
| O resultado depende da seed de treino?     | Três réplicas originais por método, a 60 s         |       270 |
| Os modelos funcionam em jogos mais longos? | Modelos originais selecionados, a 180 s            |        90 |
| Qual o efeito das escolhas do RL?          | Cinco condições, três treinos por condição, a 60 s |       450 |

São **810 episódios de teste**. Os modelos usados pelo Make mantêm-se os da avaliação principal.

### Variação entre treinos

Cada réplica de treino é avaliada nos mesmos 30 jogos de teste. O desvio na penúltima coluna é calculado **entre as três médias de pontuação no teste**, uma por réplica de treino.

| Método              | Seed 42 | Seed 43 | Seed 44 | Média ± DP entre treinos | Atingiu 60 s |
| ------------------- | ------: | ------: | ------: | -----------------------: | -----------: |
| CEM                 | 1464,00 | 1546,33 | 1556,67 |          1522,33 ± 50,78 |         100% |
| GA                  | 1323,33 | 1526,33 | 1557,00 |         1468,89 ± 126,98 |         100% |
| Q-learning original |  554,67 |  677,00 | 1064,67 |          765,44 ± 266,26 |       48,89% |

![Variação entre treinos](results/extended/figures/robustness.png)

_Figura 7. Uma média por réplica, com barras de desvio padrão entre os seus jogos. A distância entre marcadores revela variação entre treinos; 90 jogos não são 90 treinos independentes._

CEM e GA preservam todas as vidas nos **180 jogos somados dos dois métodos, 90 por método**, desta fase. A seed 42 do GA fica abaixo das outras duas. No RL, a seed 44 é muito melhor que as restantes: avaliar apenas o modelo selecionado esconderia esta instabilidade.

### Jogos de 180 segundos

Aqui há um único modelo por método e o desvio é calculado **entre 30 jogos**.

| Método              |         Pontuação | Ondas concluídas | Vidas perdidas | Atingiu 180 s |
| ------------------- | ----------------: | ---------------: | -------------: | ------------: |
| CEM                 |  4566,67 ± 125,35 |     20,53 ± 0,51 |    0,00 ± 0,00 |          100% |
| GA                  |  4598,33 ± 109,92 |     20,90 ± 0,31 |    0,00 ± 0,00 |          100% |
| Q-learning original | 2623,00 ± 1002,63 |     12,30 ± 4,33 |    2,30 ± 0,79 |           50% |

![Comparação de horizontes](results/extended/figures/horizon.png)

_Figura 8. Mesmos modelos e seeds com limites de 60 e 180 segundos. Os pontos e barras mostram média e desvio padrão entre jogos._

Nas mesmas seeds aos 60 segundos, os modelos selecionados obtêm 1546,33, 1557,00 e 1064,67 pontos. Mais tempo permite acumular mais pontos, pelo que a sobrevivência também conta: CEM e GA mantêm todas as vidas aos 180 segundos; o RL cai de 28/30 episódios completos aos 60 segundos para 15/30 aos 180, com duração média de 143,09 segundos.

No [trace RL da seed 5000](results/extended/traces/reinforcement_long_horizon_5000.csv), o agente chega ao limite com uma vida após colisões aos 124,93 e 130,33 segundos. A observação identifica a falha, mas não permite atribuí-la isoladamente a uma característica do agente.

### Diferença entre CEM e GA

As diferenças de pontuação são emparelhadas por seed de jogo. O intervalo bootstrap de 95% usa 10 000 reamostragens e seed estatística 20261128.

| Horizonte | Diferença média GA − CEM |         IC95% |
| --------- | -----------------------: | ------------: |
| 60 s      |                   +10,67 |  [−9,7; 31,3] |
| 180 s     |                   +31,67 | [−25,7; 87,0] |

![Diferenças emparelhadas](results/extended/figures/paired_comparison.png)

_Figura 9. Diferenças individuais e intervalo de confiança da média, condicionado aos dois modelos selecionados._

Os intervalos incluem zero. A evidência não permite declarar superioridade de pontuação de um destes modelos, nem prova equivalência. Esta análise mede incerteza entre jogos; a variação do processo de treino aparece separadamente na Figura 7.

### Ablações e taxa de aprendizagem do RL

Cada condição é treinada de raiz com seeds **42, 43 e 44**, 1000 episódios por réplica, jogos de treino **0–999** e validação em **20 seeds, 1100–1119**, no início e a cada 100 episódios. A referência completa é retreinada nas mesmas condições.

| Condição                      | Alteração face ao modelo completo                                                             |
| ----------------------------- | --------------------------------------------------------------------------------------------- |
| Completo                      | `alpha=0.15`, shaping 0,8, mira preditiva                                                     |
| Sem shaping                   | Coeficiente do potencial passa a zero; mantém pontuação e penalização por vida                |
| Sem previsão na representação | Usa a posição atual do alien nas características de mira; mantém defesa e potencial preditivo |
| Alpha 0,05                    | Apenas a taxa de aprendizagem muda para 0,05                                                  |
| Alpha 0,30                    | Apenas a taxa de aprendizagem muda para 0,30                                                  |

Gamma, calendário de exploração e orçamento de episódios mantêm-se. Na tabela de pontuações abaixo, o desvio é calculado **entre as três médias de teste**, uma por réplica de treino e cada uma sobre 30 jogos.

| Condição                      | Pontuação média ± DP entre treinos | Vidas perdidas, média | Atingiu 60 s |
| ----------------------------- | ---------------------------------: | --------------------: | -----------: |
| Completo, alpha 0,15          |                    820,11 ± 243,34 |                  1,40 |       67,78% |
| Sem shaping                   |                    740,67 ± 108,45 |                  1,48 |       82,22% |
| Sem previsão na representação |                    701,00 ± 125,71 |                  2,36 |       42,22% |
| Alpha 0,05                    |                     927,11 ± 55,18 |                  1,50 |       67,78% |
| Alpha 0,30                    |                     725,78 ± 76,11 |                  2,53 |       34,44% |

| Diferença de pontuação, variante − completo |   Média | IC95% bootstrap cruzado |
| ------------------------------------------- | ------: | ----------------------: |
| Sem shaping                                 |  −79,44 |         [−230,9; 127,6] |
| Sem previsão na representação               | −119,11 |         [−436,7; 121,4] |
| Alpha 0,05                                  | +107,00 |         [−154,7; 386,3] |
| Alpha 0,30                                  |  −94,33 |          [−272,7; 79,8] |

![Ablações RL](results/extended/figures/ablations.png)

_Figura 10. Médias das três réplicas por condição e desvio entre jogos de cada réplica. As barras não são os intervalos dos contrastes da tabela._

O bootstrap cruza separadamente seeds de treino e de jogo, mantendo os pares entre condições. São quatro contrastes exploratórios, sem correção para comparações múltiplas, e todos os intervalos incluem zero.

Alpha 0,05 tem a maior média e menor dispersão observada entre treinos, mas melhora duas réplicas e piora a terceira face a 0,15. Nas réplicas observadas, a condição sem shaping tem menor pontuação média e maior fração de jogos que atinge o limite. Estes resultados mostram efeitos diferentes conforme a métrica e a réplica; não estabelecem uma taxa ótima ou a necessidade do shaping.

A referência RL desta fase tem média 820,11, diferente dos 765,44 da tabela de réplicas originais. A validação mudou de seeds e tamanho e selecionou episódios 700/400/1000, em vez de 500/600/1000. Por isso, as ablações são comparadas com a nova referência completa, e não com os modelos antigos.

### Custo e dados

Os 15 treinos somam **15 000 episódios**, **15 843 358 passos de treino** e **3300 episódios de validação**.

| Condição                      | Passos, três réplicas | Tempo de parede por réplica |
| ----------------------------- | --------------------: | --------------------------: |
| Completo                      |             3 130 593 |               159,7–198,7 s |
| Sem shaping                   |             3 106 640 |               156,0–196,5 s |
| Sem previsão na representação |             3 241 575 |               147,2–208,3 s |
| Alpha 0,05                    |             3 411 727 |               156,9–195,7 s |
| Alpha 0,30                    |             2 952 823 |               109,6–136,7 s |

Igual número de episódios não implica igual número de passos: as políticas terminam jogos em momentos diferentes. Os tempos foram medidos com trabalhadores a partilhar a máquina.

Dados: [episódios](results/extended/episodes.csv), [estatísticas](results/extended/statistics.json), [treinos](results/extended/training_summary.json), [manifesto](results/extended/manifest.json) e [verificação](results/extended/verification.json).

## Reproduzir as experiências

Os comandos desta secção usam `python` com o ambiente virtual ativado, em Windows ou Linux. Os intervalos excluem o extremo superior: `0:6` significa 0 a 5. Usar pastas novas para cada reprodução.

### Treino e comparação principal

```text
python -m agents.cem_agent train --generations 4 --population 8 --train-seeds 0:6 --validation-seeds 1000:1004 --seconds 60 --seed 42 --output models/reproduction_cem_seed42.json
python -m agents.evolutionary_agent train --generations 4 --population 8 --train-seeds 0:6 --validation-seeds 1000:1004 --seconds 60 --seed 42 --output models/reproduction_evolutionary_seed42.json
python -m agents.reinforcement_agent train --episodes 1000 --train-seeds 0:1000 --validation-seeds 1000:1004 --seconds 60 --seed 42 --validate-every 100 --alpha 0.15 --gamma 0.99 --output models/reproduction_reinforcement_seed42.json
```

Repetir com seeds 43 e 44 para obter as outras réplicas, alterando também `--output` para nomes terminados em `seed43.json` e `seed44.json`. Os ficheiros `models/current_selection.json`, `models/evolutionary_selection.json` e `models/reinforcement_selection.json` registam a seleção publicada pela validação. Cada treino produz o JSON do modelo, um `.history.csv` e um `.manifest.json`.

Usar checkpoints completos para a verificação automática da separação entre treino, validação e teste. O comando `compare` e os comandos `evaluate` de CEM e GA verificam as seeds de treino e de validação guardadas nos checkpoints ao avaliar políticas treinadas. Com ficheiros que contêm apenas os parâmetros da política, a separação das seeds deve ser assegurada pelo utilizador.

Para repetir o teste com os modelos publicados:

```text
python -m agents.cem_agent compare --current-params models/current.json --evolutionary-params models/evolutionary.json --reinforcement-params models/reinforcement.json --seeds 4000:4030 --seconds 60 --output results/reproduction_comparison --trace-dir results/reproduction_comparison/traces
```

### Estudo complementar e gráficos

```text
python -m agents.cem_agent study --protocol results/extended/protocol.json --output results/reproduction_extended --model-output models/reproduction_extended --workers 3
```

O estudo aceita `--stage train`, `evaluate`, `analyze` ou `all`, por omissão. O protocolo define as condições, seeds e modelos; os trabalhadores executam episódios independentes.

Os três scripts de gráficos leem os CSVs e históricos existentes:

```text
python -m agents.cem_plots --results results/comparison/episodes.csv --history models/current.history.csv --output results/comparison/figures
python -m agents.evolutionary_plots --history models/evolutionary.history.csv --output results/evolutionary/figures
python -m agents.reinforcement_plots --history models/reinforcement.history.csv --trace results/comparison/traces/reinforcement_4000.csv --output results/reinforcement/figures
python -m agents.cem_plots --study results/extended --output results/extended/figures
python -m agents.evolutionary_plots --study results/extended --output results/extended/figures
python -m agents.reinforcement_plots --study results/extended --output results/extended/figures
```

### Testes e reprodutibilidade

```text
python -m unittest discover -s tests
```

A suíte verifica ações legais, operadores genéticos, atualizações de Q-learning, estados terminais e truncados, modelos congelados, separação de seeds, estatísticas e ciclo de vida do launcher.

Na revisão atual, em Windows com CPython 3.11.3, **85 testes passaram**. A validação anterior em Ubuntu 20.04, através de WSL, com CPython 3.11.18, teve **77 testes aprovados e dois testes específicos de Windows ignorados**. Nessa validação anterior, os três comandos Make foram executados com agentes reais em ambos os sistemas, incluindo paragem e libertação das portas.

Os hashes de estados com números de vírgula flutuante podem diferir entre plataformas. A regressão compara a política atual com a fonte arquivada no mesmo ambiente e verifica também as métricas guardadas.

Oito trajetórias da comparação principal e oito do estudo complementar foram repetidas com os mesmos hashes e métricas. Os registos estão em [compatibility.json](results/extended/compatibility.json) e [verification.json](results/extended/verification.json). As estatísticas foram recalculadas e os hashes dos 24 modelos avaliados foram verificados.

O CEM foi renomeado de `agent.py` para `cem_agent.py`. Os manifestos da comparação principal e do estudo complementar conservam os caminhos e hashes das fontes usadas em cada execução. Essas fontes estão arquivadas em [comparação principal](results/comparison/source_archive.json) e [estudo complementar](results/extended/source_archive.json).

## Conclusões e limites

CEM e GA obtêm resultados próximos com a mesma arquitetura e mantêm todas as vidas nos ensaios selecionados de 180 segundos. Q-learning supera os baselines, mas varia mais entre treinos e perde fiabilidade em jogos mais longos.

As ablações ajudam a avaliar escolhas concretas, embora três treinos por condição ainda produzam intervalos amplos. As limitações principais são:

- Quatro seeds de validação na seleção original; o estudo RL complementar usa 20.
- Estado RL agregado, taxa constante e treino finito, sem garantia de convergência para o jogo completo.
- Orçamentos e representações diferentes entre RL e os dois otimizadores.
- Avaliação limitada aos horizontes de 60 e 180 segundos.
- Latência e entrega de observações no jogo live diferentes da avaliação com passo fixo.

Os próximos passos são aumentar o número de treinos, testar a discretização e a descrição de perigo, estudar gamma e confirmar as hipóteses com novas seeds reservadas.
