# Resultados da avaliação offline

Arquivo gerado por `python -m scripts.evaluate --output docs/avaliacao.md`. A análise está em [modelo.md](modelo.md#5-avaliação).

* Dataset: `ml-latest-small` (100836 notas)
* Split: 80% treino / 20% teste por nota, seed 42; relevante = nota >= 4.0
* Configuração: `EngineConfig(cf_components=20, hybrid_k=10.0, popularity_weight=0.5, preference_weight=0.5, mean_shrinkage=3.0, reason_threshold=0.25)`

| Cenário | Estratégia | Precision@10 | Recall@10 | NDCG@10 | HitRate@10 | Cobertura |
|---|---|---|---|---|---|---|
| Histórico completo | hybrid | 0.1396 | 0.1151 | 0.1878 | 0.6057 | 2.5% |
| Histórico completo | collaborative | 0.1248 | 0.1019 | 0.1719 | 0.5738 | 4.9% |
| Histórico completo | content | 0.0044 | 0.0036 | 0.0044 | 0.0336 | 33.4% |
| Histórico completo | popular | 0.1154 | 0.0966 | 0.1548 | 0.5319 | 0.6% |
| Cold start (5 notas) | hybrid | 0.0530 | 0.0611 | 0.0744 | 0.3792 | 3.6% |
| Cold start (5 notas) | collaborative | 0.0480 | 0.0539 | 0.0655 | 0.3557 | 5.2% |
| Cold start (5 notas) | content | 0.0029 | 0.0038 | 0.0044 | 0.0268 | 36.0% |
| Cold start (5 notas) | popular | 0.0678 | 0.0733 | 0.0876 | 0.4581 | 0.1% |
