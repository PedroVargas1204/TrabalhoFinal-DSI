# Modelo de recomendação e decisões de design

Este documento descreve como o sistema recomenda, por que cada peça foi
escolhida e como o modelo foi avaliado. Para instalar e usar a API, veja o
[README](../README.md).

## Sumário

1. [Visão geral da arquitetura](#1-visão-geral-da-arquitetura)
2. [Dados](#2-dados)
3. [O modelo híbrido](#3-o-modelo-híbrido)
4. [Decisões de design](#4-decisões-de-design)
5. [Avaliação](#5-avaliação)
6. [Limitações e próximos passos](#6-limitações-e-próximos-passos)

---

## 1. Visão geral da arquitetura

```
             HTTP (JSON)                          
 Cliente ───────────────► FastAPI (app/main.py, app/routers/*)
                              │                     │
                   lê/grava   │                     │ consulta / re-treina
                              ▼                     ▼
                   app/crud.py (SQLAlchemy)   RecommenderService (thread-safe)
                              │                     │
                              ▼                     ▼
                   SQLite (volume Docker)     RecommenderEngine (em memória)
                                               ├── ContentModel      (TF-IDF)
                                               ├── CollaborativeModel (SVD + fold-in)
                                               └── PopularityModel   (nota ponderada)
```

O código está em três camadas que não se misturam:

| Camada | Pasta | Responsabilidade |
|---|---|---|
| HTTP | `app/routers/`, `app/schemas.py` | Validação de entrada, códigos de status, documentação Swagger |
| Dados | `app/crud.py`, `app/models.py` | Toda consulta e escrita no banco; erros de domínio (404, 409, 422) |
| Modelo | `app/recommender/` | Matemática pura: recebe listas e DataFrames, devolve pontuações. Não conhece banco nem FastAPI |

Isso permite testar o modelo isoladamente (testes unitários) e reutilizá-lo no
script de avaliação offline sem subir a API.

**Ciclo de vida.** Na inicialização, a API cria as tabelas, popula o banco com o
MovieLens se ele estiver vazio e treina o modelo (cerca de 0,3 s). A cada pedido
de recomendação, as notas e preferências do usuário são lidas do banco e
projetadas no modelo já treinado, então mudanças valem na hora.

## 2. Dados

[MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/) (GroupLens, 2018):

| | |
|---|---|
| Notas | 100.836 (escala 0,5 a 5,0, em passos de 0,5) |
| Filmes | 9.742, com título, ano e gêneros (19 gêneros) |
| Usuários | 610, todos com pelo menos 20 notas |
| Tags | 3.683 aplicações de tags livres feitas por usuários |
| Esparsidade | ~98,3% da matriz usuário × filme está vazia |

Pré-processamento (`app/dataset.py`): o ano é extraído do título; as tags são
normalizadas (minúsculas, sem espaços extras), agregadas por filme e limitadas
às 20 mais frequentes; o marcador `(no genres listed)` é tratado como ausência
de gênero.

## 3. O modelo híbrido

### 3.1 Filtragem baseada em conteúdo (`content.py`)

Cada filme vira um vetor esparso com três blocos:

| Bloco | Representação | Peso |
|---|---|---|
| Gêneros | TF-IDF (gêneros raros como *Film-Noir* pesam mais que *Drama*) | 1,0 |
| Tags | TF-IDF sublinear | 0,6 |
| Década | one-hot (`1990s`, `2000s`…) | 0,3 |

O vetor é normalizado (L2), então o produto interno entre dois filmes é a
similaridade do cosseno.

O **perfil do usuário** é a média dos vetores dos filmes que ele avaliou,
ponderada por `nota − média do usuário` (nota acima da média puxa o perfil
para perto do filme; abaixo, afasta). Somamos o vetor dos gêneros favoritos
declarados e subtraímos o dos gêneros rejeitados (peso 0,5 cada). A pontuação
de um filme é o cosseno entre o perfil e o vetor do filme.

### 3.2 Filtragem colaborativa (`collaborative.py`)

Fatoração de matrizes com **SVD truncado** (`sklearn.decomposition.TruncatedSVD`,
20 fatores latentes):

1. Montamos a matriz esparsa usuário × filme com as notas **centralizadas pela
   média do usuário**: um 4 de quem dá 5 para tudo vale menos que um 4 de quem
   é exigente.
2. A média do usuário é **encolhida** para a média global:
   `média = (soma + λ·média_global) / (n + λ)`, com λ = 3. Sem isso, um usuário
   com uma única nota teria desvio zero e nenhum sinal.
3. O SVD aprende `V` (20 × filmes), os vetores latentes dos filmes, com linhas
   ortonormais.

**Fold-in.** Para recomendar, projetamos as notas centralizadas do usuário no
espaço latente e reconstruímos:

```
z  = r_centralizado · Vᵀ        (perfil latente do usuário, 20 números)
r̂  = média_do_usuário + z · V   (nota prevista para todos os filmes)
```

Como só os vetores dos filmes vêm do treino, **um usuário novo ou uma nota nova
funcionam sem re-treinar**: basta refazer essa projeção, o que leva poucos
milissegundos.

### 3.3 Popularidade ponderada (`popularity.py`)

Combina, com o mesmo peso, a **nota ponderada do IMDb**
`v/(v+m)·R + m/(v+m)·C` (que impede um filme com uma única nota 5 de liderar) e
o **volume** `log(1 + v)`, ambos escalados para [0, 1]. `m` é o percentil 75 do
número de notas por filme.

### 3.4 Combinação (`engine.py`)

```
α     = n / (n + K)                     n = nº de notas do usuário, K = 10
score = (1 − p)·[α·colaborativo + (1 − α)·conteúdo] + p·popularidade       p = 0,5
```

* Cada componente é levado para [0, 1] (min-max) entre os candidatos antes da
  soma, porque as escalas são diferentes.
* **Peso adaptativo:** com 2 notas, α ≈ 0,17 e o conteúdo domina; com 50 notas,
  α ≈ 0,83 e a colaborativa domina.
* **Fallback:** sem notas e sem gêneros favoritos, só a popularidade é usada.
  Se a estratégia pedida não tem sinal (ex.: `collaborative` para quem não tem
  notas), a resposta cai para popularidade.
* **Filtros:** itens já avaliados nunca são recomendados; gêneros rejeitados
  são excluídos; o parâmetro `genre` restringe a um gênero.

A API também expõe cada componente isolado (`strategy=collaborative|content|popular`)
para comparação.

### 3.5 Explicações

Cada recomendação traz um campo `reason`, escolhido nesta ordem:

1. "Porque você gostou de *X*": o filme bem avaliado pelo usuário (nota ≥ 4)
   mais parecido com o recomendado, se a similaridade (média de conteúdo e
   fatores latentes) passar de 0,25;
2. "Combina com seus gêneros favoritos: …";
3. "Usuários com gosto parecido com o seu avaliaram bem" / "Parecido com o perfil…";
4. "Popular e bem avaliado entre os usuários".

A resposta também traz a pontuação de cada componente (`components`) e a nota
prevista pela colaborativa (`predicted_rating`), o que torna o ranking auditável.

### 3.6 Itens parecidos

`GET /items/{id}/similar` usa a média do cosseno de conteúdo e do cosseno entre
vetores latentes. O cosseno latente é atenuado por `v/(v+10)`, porque filmes com
pouquíssimas notas têm vetores ruidosos que geram similaridades altas por acaso.

## 4. Decisões de design

**SVD com fold-in em vez de KNN ou ALS.** O requisito de "adicionar usuários" e
"atualizar preferências" pede um modelo que reaja sem re-treino. KNN
usuário-usuário reage, mas compara o usuário com todos os outros a cada pedido
e sofre com a esparsidade de 98%. ALS e SVD tradicionais precisariam de
re-treino para cada usuário novo. O fold-in resolve com uma multiplicação de
matrizes, e o treino completo leva cerca de 0,3 s, então o re-treino sob demanda
(`POST /model/retrain`) também é barato. Usa só scikit-learn, sem dependências
de compilação.

**Peso da popularidade = 0,5 (e não o valor com maior NDCG).** A busca em grade
(seção 5.2) mostra que aumentar `p` sempre melhora um pouco o NDCG offline, mas
a cobertura do catálogo despenca: com `p = 0,7`, o sistema recomenda apenas 1,2%
dos filmes, ou seja, vira um ranking de populares para todo mundo. Paramos em
0,5, onde o NDCG com histórico completo é praticamente o máximo e a
recomendação ainda é personalizada. O valor é configurável por variável de
ambiente (`RECSYS_POPULARITY_WEIGHT`).

**Normalização min-max e não por ranking.** Testamos converter cada componente
para percentil antes de combinar: o NDCG caiu de 0,19 para 0,14, porque o
ranking apaga a diferença entre "muito melhor" e "um pouco melhor".

**Média do usuário encolhida.** Resolve o caso de usuários com poucas notas
(inclusive uma só) e também é usada para ponderar o perfil de conteúdo.

**Gêneros rejeitados como filtro rígido.** Um usuário que diz "não quero terror"
espera não ver terror, e não apenas vê-lo menos. Já os gêneros favoritos são um
sinal suave, para não prender o usuário em uma bolha.

**Validação de gêneros contra o catálogo.** `"sci-fi"` vira `"Sci-Fi"`; um gênero
inexistente retorna 422 com a lista dos válidos. Isso evita preferências que
nunca casariam com nenhum filme.

**SQLite.** Um único container, sem serviço extra para administrar, e o volume
Docker garante persistência. O modo WAL deixa leituras concorrentes com
escritas. Como o acesso é via SQLAlchemy, trocar por PostgreSQL é mudar
`RECSYS_DATABASE_URL` e instalar o driver.

**Modelo em memória com troca atômica.** O re-treino constrói um motor novo fora
do lock e o substitui de uma vez, então nenhuma consulta vê um modelo pela
metade. Itens novos entram no modelo na hora (com vetor de conteúdo e vetor
latente zero) e passam a ter sinal colaborativo após receberem notas e um
re-treino.

**Dataset versionado no repositório.** A licença do MovieLens permite
redistribuição. Com os CSVs no repositório (3 MB), o build do Docker não depende
de rede para dados e os resultados são reprodutíveis.
`scripts/download_data.py` continua disponível para baixar de novo.

**Imagem Docker em múltiplos estágios.** O estágio `builder` instala as
dependências num virtualenv; o `runtime` copia só o virtualenv e o código e roda
como usuário sem privilégios, com `HEALTHCHECK`; o estágio `test` roda o pytest
dentro do mesmo ambiente da produção.

## 5. Avaliação

### 5.1 Protocolo

`scripts/evaluate.py`:

* 20% das notas de cada usuário vão para teste (sorteio com seed fixa); o
  modelo é treinado com o restante;
* para cada usuário, pedimos o top-10 entre os filmes que ele não avaliou no
  treino; são relevantes os filmes do teste com nota ≥ 4;
* métricas: Precision@10, Recall@10, NDCG@10 (considera a posição dos acertos),
  HitRate@10 (fração de usuários com pelo menos um acerto) e cobertura do
  catálogo (fração de filmes que aparecem em alguma recomendação);
* cenário **cold start**: o perfil usa só 5 notas sorteadas do treino, simulando
  alguém que acabou de se cadastrar.

### 5.2 Escolha de hiperparâmetros

Busca em grade num split de validação (seed 7), diferente do split usado no
relatório (seed 42):

| Fatores | K | p | NDCG@10 completo | NDCG@10 cold start | Cobertura completo | Cobertura cold start |
|---|---|---|---|---|---|---|
| 20 | 10 | 0,1 | 0,1850 | 0,0437 | 5,2% | 21,9% |
| 20 | 10 | 0,3 | 0,1885 | 0,0657 | 3,6% | 8,9% |
| **20** | **10** | **0,5** | **0,1915** | **0,0813** | **2,4%** | **3,8%** |
| 20 | 10 | 0,7 | 0,1910 | 0,0901 | 1,2% | 1,2% |
| 50 | 10 | 0,5 | 0,1917 | 0,0794 | 2,8% | 3,9% |
| 100 | 10 | 0,5 | 0,1580 | 0,0749 | 3,1% | 4,2% |

Com 100 fatores o SVD começa a modelar ruído (*overfitting*) e o NDCG cai. 20 e
50 fatores empatam; ficamos com 20, que é mais rápido. O valor de K (5, 10 ou
20) muda pouco o resultado.

### 5.3 Resultados (seed 42)

| Cenário | Estratégia | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Cobertura |
|---|---|---|---|---|---|---|
| Histórico completo | **hybrid** | **0,1396** | **0,1151** | **0,1878** | **0,6057** | 2,5% |
| Histórico completo | collaborative | 0,1248 | 0,1019 | 0,1719 | 0,5738 | 4,9% |
| Histórico completo | content | 0,0044 | 0,0036 | 0,0044 | 0,0336 | 33,4% |
| Histórico completo | popular | 0,1154 | 0,0966 | 0,1548 | 0,5319 | 0,6% |
| Cold start (5 notas) | hybrid | 0,0530 | 0,0611 | 0,0744 | 0,3792 | 3,6% |
| Cold start (5 notas) | collaborative | 0,0480 | 0,0539 | 0,0655 | 0,3557 | 5,2% |
| Cold start (5 notas) | content | 0,0029 | 0,0038 | 0,0044 | 0,0268 | 36,0% |
| Cold start (5 notas) | **popular** | **0,0678** | **0,0733** | **0,0876** | **0,4581** | 0,1% |

(Tabela gerada automaticamente em [avaliacao.md](avaliacao.md).)

### 5.4 Análise

* **Com histórico, o híbrido é a melhor estratégia em todas as métricas de
  acerto:** NDCG 21% maior que a popularidade e 9% maior que a colaborativa
  sozinha. 61% dos usuários recebem pelo menos um filme que de fato avaliaram
  bem entre os 10 recomendados.
* **No cold start com 5 notas, a popularidade ainda vence no NDCG**, mas
  recomenda os mesmos ~10 filmes para todos (cobertura de 0,1%). Esse é um
  resultado conhecido da literatura: em avaliação offline, os filmes do conjunto
  de teste já são enviesados para os populares (as pessoas assistem e avaliam o
  que é popular), o que favorece essa estratégia. O híbrido fica a 15% dela no
  NDCG e personaliza de verdade.
* **O conteúdo sozinho acerta pouco**, porque tende a sugerir filmes obscuros que
  combinam no papel e que quase ninguém avaliou (daí a cobertura alta). Mesmo
  assim ele é essencial no sistema: é o que permite recomendar a partir de
  gêneros favoritos declarados, recomendar itens recém-cadastrados (que ainda não
  têm notas) e gerar as explicações.

## 6. Limitações e próximos passos

* **Um processo só.** O modelo vive na memória do processo; com vários workers
  do uvicorn, um item criado em um worker não apareceria nos outros até o
  re-treino. Para escalar, o caminho seria salvar os artefatos do modelo num
  armazenamento compartilhado e sinalizar re-treinos (ou mover o modelo para
  um serviço separado).
* **Re-treino manual.** Hoje é via `POST /model/retrain`. Um agendamento
  periódico ou um gatilho a cada N notas novas seria simples de adicionar.
* **Sem feedback implícito.** Só notas explícitas são usadas; cliques e
  visualizações poderiam alimentar um modelo de feedback implícito (ex.: ALS
  implícito ou BPR).
* **Diversidade.** O ranking otimiza relevância; uma etapa de re-ranqueamento
  (ex.: MMR) poderia reduzir sequências de filmes muito parecidos.
* **Autenticação.** A API não tem login; qualquer cliente pode alterar qualquer
  usuário. Em produção, cada usuário só deveria editar as próprias preferências.
