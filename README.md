# Recomendador de Filmes

**Autor:** Pedro Vargas  
**Disciplina:** Desenvolvimento de Sistemas de IA

Sistema de recomendação de filmes **híbrido** (filtragem colaborativa + filtragem
por conteúdo + popularidade), exposto por uma API **FastAPI** e empacotado com
**Docker**. Treinado com o dataset **MovieLens** (100 mil notas, 9,7 mil filmes,
610 usuários).

**Destaques**

* **Peso adaptativo:** para quem tem poucas notas, o conteúdo (gêneros, tags,
  década e gêneros favoritos) pesa mais; conforme o usuário avalia, a filtragem
  colaborativa assume.
* **Sem re-treino para mudanças do usuário:** usuários novos, notas novas e
  preferências alteradas valem na próxima recomendação (*fold-in* no SVD).
* **Recomendações explicadas:** cada item vem com o motivo ("Porque você gostou
  de *Matrix*"), a pontuação de cada componente e a nota prevista.
* **Avaliado com métricas:** o híbrido tem NDCG@10 21% maior que a popularidade
  e 9% maior que a colaborativa pura ([detalhes](docs/modelo.md#5-avaliação)).
* **72 testes** unitários e de integração, rodando também dentro do Docker.

---

## Sumário

* [Como executar](#como-executar)
* [Usando a API](#usando-a-api)
* [Testes](#testes)
* [Configuração](#configuração)
* [Estrutura do projeto](#estrutura-do-projeto)
* [O modelo em resumo](#o-modelo-em-resumo)
* [Divisão de tarefas sugerida](#divisão-de-tarefas-sugerida)
* [Dados e licença](#dados-e-licença)

Documentação detalhada do modelo, das decisões de design e da avaliação:
**[docs/modelo.md](docs/modelo.md)**.

---

## Como executar

### Opção 1: Docker (recomendado)

Pré-requisito: [Docker](https://docs.docker.com/get-docker/) com Docker Compose.

```bash
docker compose up --build
```

Na primeira execução, a API cria o banco SQLite, importa o MovieLens e treina o
modelo (alguns segundos). Depois disso:

* Swagger UI: <http://localhost:8000/docs>
* ReDoc: <http://localhost:8000/redoc>
* Saúde: <http://localhost:8000/health>

O banco fica no volume `recsys-storage`, então os dados sobrevivem a
`docker compose down`. Para começar do zero: `docker compose down -v`.

Rodar os testes dentro do Docker:

```bash
docker compose --profile test run --rm --build tests
```

Para usar outra porta: `API_PORT=8080 docker compose up --build`.

### Opção 2: Local (Linux / macOS)

Pré-requisito: Python 3.12 ou superior.

```bash
./scripts/setup.sh     # cria .venv e instala as dependências
./scripts/run.sh       # sobe a API em http://localhost:8000
./scripts/test.sh      # lint + testes
```

### Opção 3: Local (Windows / PowerShell)

```powershell
.\scripts\setup.ps1
.\scripts\run.ps1
.\scripts\test.ps1
```

> Se o PowerShell bloquear os scripts: `Set-ExecutionPolicy -Scope Process Bypass`.

### Atalhos com `make`

`make help` lista tudo. Os principais: `make setup`, `make run`, `make test`,
`make evaluate`, `make docker-up`, `make docker-test`.

---

## Usando a API

### Endpoints

| Método | Rota | Descrição |
|---|---|---|
| `POST` | `/users` | Cadastra usuário (gêneros favoritos/rejeitados e notas iniciais opcionais) |
| `GET` | `/users` | Lista usuários (paginado) |
| `GET` | `/users/{id}` | Consulta um usuário |
| `PUT` | `/users/{id}/preferences` | **Atualiza preferências:** gêneros favoritos, rejeitados e/ou notas |
| `GET` | `/users/{id}/ratings` | Lista as notas do usuário |
| `PUT` | `/users/{id}/ratings/{item_id}` | Cria ou atualiza uma nota |
| `DELETE` | `/users/{id}/ratings/{item_id}` | Remove uma nota |
| `GET` | `/users/{id}/recommendations` | **Recomendações** (`n`, `strategy`, `genre`) |
| `POST` | `/items` | Cadastra item (filme) |
| `GET` | `/items` | Lista e busca itens (`search`, `genre`, `sort=id\|title\|popularity`) |
| `GET` | `/items/{id}` | Consulta um item, com nº de notas e média |
| `GET` | `/items/{id}/similar` | Itens parecidos ("quem viu este também viu") |
| `GET` | `/genres` | Gêneros do catálogo |
| `GET` | `/model` | Estado e hiperparâmetros do modelo |
| `POST` | `/model/retrain` | Re-treina o modelo com os dados atuais |
| `GET` | `/health` | Verificação de saúde |

Estratégias de recomendação (`strategy`): `hybrid` (padrão), `collaborative`,
`content` e `popular`.

### Exemplo de fluxo

```bash
# 1. Quais gêneros existem?
curl http://localhost:8000/genres

# 2. Cadastrar uma usuária que gosta de ficção científica e não quer romance
curl -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{"name": "Ana", "favorite_genres": ["Sci-Fi", "Thriller"], "disliked_genres": ["Romance"]}'
# -> {"id": 611, ...}

# 3. Primeiras recomendações (só com os gêneros declarados)
curl "http://localhost:8000/users/611/recommendations?n=5"

# 4. Ela avalia alguns filmes (Matrix, O Exterminador do Futuro, Alien)
curl -X PUT http://localhost:8000/users/611/preferences \
  -H "Content-Type: application/json" \
  -d '{"ratings": [{"item_id": 2571, "rating": 5}, {"item_id": 1240, "rating": 4.5}, {"item_id": 1214, "rating": 5}]}'

# 5. As recomendações mudam na hora, agora com explicações e nota prevista
curl "http://localhost:8000/users/611/recommendations?n=5"
```

No passo 3, sem nenhuma nota, vêm *Limitless*, *Matrix*, *Ex Machina*, *Blade
Runner* e *Gattaca* ("Combina com seus gêneros favoritos: Sci-Fi, Thriller").
Depois das três notas, o primeiro item da resposta do passo 5 é:

```json
{
  "user_id": 611,
  "strategy": "hybrid",
  "genre": null,
  "n_ratings": 3,
  "results": [
    {
      "item": {"id": 589, "title": "Terminator 2: Judgment Day (1991)", "year": 1991, "genres": ["Action", "Sci-Fi"], "...": "..."},
      "score": 0.8418,
      "predicted_rating": 4.22,
      "components": {"collaborative": 0.9962, "content": 0.7628, "popularity": 0.8668},
      "reason": "Porque você gostou de 'Terminator, The (1984)'"
    }
  ]
}
```

seguido de *Blade Runner*, *Star Wars*, *Jurassic Park* e *O Império Contra-Ataca*.

Outras possibilidades: `?genre=Comedy` restringe a um gênero; `?strategy=content`
mostra só o componente de conteúdo; `GET /items/2571/similar` lista filmes
parecidos com *Matrix*.

### Erros

| Código | Quando |
|---|---|
| `404` | Usuário ou item não existe; remoção de nota inexistente |
| `409` | Item duplicado (mesmo título e ano); gênero favorito e rejeitado ao mesmo tempo |
| `422` | Dados inválidos: nota fora de 0,5–5,0 ou fora de passos de 0,5, gênero desconhecido (a resposta lista os válidos), parâmetros inválidos |

---

## Testes

```bash
./scripts/test.sh                 # ruff + pytest (72 testes, ~3 s)
pytest tests/unit                 # só os unitários (modelo, sem banco)
pytest tests/integration          # só os de integração (API completa)
```

* **Unitários** (`tests/unit`): cada componente do modelo, a combinação
  híbrida, filtros, fallback, explicações, leitura do dataset.
* **Integração** (`tests/integration`): sobem a API inteira com `TestClient`,
  um SQLite temporário e um mini-MovieLens (`tests/fixtures/movielens`) com três
  grupos de gosto bem definidos (animação, ficção científica, romance), o que
  torna o comportamento esperado previsível. Cobrem todos os endpoints, os
  códigos de erro, a persistência entre reinícios e o fato de que notas novas
  mudam as recomendações sem re-treino.

Avaliação offline do modelo (métricas de ranking no MovieLens completo):

```bash
python -m scripts.evaluate                  # tabela com as 4 estratégias
python -m scripts.evaluate --tune           # busca de hiperparâmetros (~5 min)
```

---

## Configuração

Tudo é opcional e pode ser definido por variável de ambiente ou num arquivo
`.env` (veja `.env.example`).

| Variável | Padrão | Descrição |
|---|---|---|
| `RECSYS_DATABASE_URL` | `sqlite:///./storage/recomendador.db` | Banco (qualquer URL do SQLAlchemy) |
| `RECSYS_DATA_DIR` | `data/ml-latest-small` | Pasta com os CSVs do MovieLens |
| `RECSYS_SEED_ON_STARTUP` | `true` | Importa o MovieLens se o banco estiver vazio |
| `RECSYS_CF_COMPONENTS` | `20` | Nº de fatores latentes do SVD |
| `RECSYS_HYBRID_K` | `10` | Nº de notas a partir do qual a colaborativa pesa mais que o conteúdo |
| `RECSYS_POPULARITY_WEIGHT` | `0.5` | Peso da popularidade no híbrido |
| `RECSYS_PREFERENCE_WEIGHT` | `0.5` | Peso dos gêneros favoritos/rejeitados no perfil de conteúdo |
| `RECSYS_MEAN_SHRINKAGE` | `3` | Encolhimento da média do usuário para a média global |

---

## Estrutura do projeto

```
├── app/
│   ├── main.py              # criação da app, ciclo de vida, tratamento de erros
│   ├── config.py            # configurações (variáveis RECSYS_*)
│   ├── database.py          # conexão SQLite / SQLAlchemy
│   ├── models.py            # tabelas: items, users, ratings
│   ├── schemas.py           # modelos Pydantic (entrada/saída, Swagger)
│   ├── crud.py              # acesso a dados e regras de validação
│   ├── dataset.py           # leitura dos CSVs do MovieLens
│   ├── seed.py              # importação inicial para o banco
│   ├── dependencies.py      # injeção de dependências do FastAPI
│   ├── routers/             # users, items, recommendations, model
│   └── recommender/         # o modelo (não depende de banco nem de FastAPI)
│       ├── content.py       #   filtragem por conteúdo (TF-IDF)
│       ├── collaborative.py #   filtragem colaborativa (SVD + fold-in)
│       ├── popularity.py    #   popularidade ponderada
│       ├── engine.py        #   combinação híbrida, filtros, explicações
│       └── service.py       #   camada thread-safe usada pela API
├── data/ml-latest-small/    # dataset MovieLens (com a licença original)
├── docs/
│   ├── modelo.md            # modelo, decisões de design e avaliação
│   └── avaliacao.md         # resultados gerados pelo script de avaliação
├── scripts/                 # setup/run/test (.sh e .ps1), evaluate.py, download_data.py
├── tests/                   # unit/, integration/, fixtures/
├── Dockerfile               # multi-stage: builder, test, runtime
├── docker-compose.yml       # serviço api + serviço tests (profile "test")
├── Makefile
├── requirements.txt         # dependências de execução (versões fixadas)
└── requirements-dev.txt     # + pytest, httpx2, ruff
```

---

## O modelo em resumo

```
α     = n / (n + K)                        n = nº de notas do usuário
score = (1 − p)·[α·colaborativo + (1 − α)·conteúdo] + p·popularidade
```

| Componente | Técnica | Papel |
|---|---|---|
| Colaborativo | SVD truncado (20 fatores) sobre notas centralizadas, com *fold-in* | Captura "gostos parecidos"; domina quando o usuário tem histórico |
| Conteúdo | TF-IDF de gêneros, tags e década; perfil = média ponderada dos filmes avaliados + gêneros favoritos | Resolve o cold start, itens novos e gera explicações |
| Popularidade | Nota ponderada (fórmula do IMDb) + volume de notas | Ponto de partida sem histórico; evita sugestões obscuras |

Resultados (top-10, 20% das notas de cada usuário como teste):

| Estratégia | NDCG@10 | Precision@10 | HitRate@10 |
|---|---|---|---|
| **Híbrido** | **0,188** | **0,140** | **60,6%** |
| Colaborativo | 0,172 | 0,125 | 57,4% |
| Popularidade | 0,155 | 0,115 | 53,2% |
| Conteúdo | 0,004 | 0,004 | 3,4% |

A explicação de cada decisão (por que SVD com fold-in, por que o peso de
popularidade é 0,5, o que acontece no cold start etc.) está em
[docs/modelo.md](docs/modelo.md).

---

## Divisão de tarefas sugerida

Para grupos de até 3 pessoas, o projeto se divide em partes com pouca
dependência entre si, porque o modelo não conhece a API e vice-versa:

| Pessoa | Responsabilidade | Arquivos |
|---|---|---|
| 1 | Modelo de recomendação e avaliação offline | `app/recommender/`, `scripts/evaluate.py`, `tests/unit/` |
| 2 | API, banco de dados e validações | `app/routers/`, `app/crud.py`, `app/models.py`, `app/schemas.py`, `tests/integration/` |
| 3 | Docker, scripts e documentação | `Dockerfile`, `docker-compose.yml`, `scripts/`, `README.md`, `docs/` |

O contrato entre as partes é pequeno: `UserProfile` e `ItemRecord` entram no
modelo, `Recommendation` sai (`app/recommender/types.py`).

---

## Dados e licença

Este projeto usa o dataset **MovieLens `ml-latest-small`**, do GroupLens Research
(Universidade de Minnesota), redistribuído em `data/ml-latest-small/` nas
mesmas condições da licença original (veja o `README.txt` dessa pasta): uso
para pesquisa e ensino, sem fins comerciais.

> F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets:
> History and Context.* ACM Transactions on Interactive Intelligent Systems
> (TiiS) 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>

Para baixar o dataset de novo: `python scripts/download_data.py --force`.
