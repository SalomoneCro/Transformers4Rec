# Transformers4Rec

Repositorio de tesis para recomendación secuencial de accionables usando aprendizaje supervisado y RL offline con Transformers.

## Estado del proyecto

Modelos implementados:
- `Popularity` (baseline global)
- `Behavior Cloning (MLP)` en `src/models/behavior_cloning_train.py`
- `Trajectory Transformer` en `src/models/trajectory_transformer_train.py`
- `Decision Transformer` en `src/models/decision_transformer_train.py`
- `Grid Search` para `TT/DT` en `src/models/grid_search_tt_dt.py`

Pipeline reproducible:
- Split temporal persistido (`train/val/test`)
- Artefactos de preprocesamiento persistidos (mapeo de acciones, scaler, columnas de estado)
- Métricas consistentes entre modelos: `HR@K`, `NDCG@K`, `MRR`

## Estructura relevante

```text
src/
  data/
    data_transform2torch.py
    generate_temporal_splits.py
    save_preprocessing_artifacts.py
  models/
    behavior_cloning_train.py
    trajectory_transformer_train.py
    decision_transformer_train.py
    grid_search_tt_dt.py
data/
  raw/
  processed/
models/
papers/
```

## Requisitos

Instalar dependencias (sugerido en entorno virtual `Tenv` ya existente):

```bash
pip install -r requirements.txt
```

## Flujo recomendado

### 1) (Opcional) Regenerar dataset tensorizado

```bash
python src/data/data_transform2torch.py
```

Genera `data/processed/tensor_dataset.pt` con:
- `states`
- `actions`
- `rtgs`
- `timesteps`
- `attention_mask`

### 2) Generar artefactos de preprocesamiento

```bash
python src/data/save_preprocessing_artifacts.py
```

Genera `data/processed/preprocessing_artifacts.json` con:
- `action_to_id` / `id_to_action`
- parámetros de `StandardScaler`
- columnas finales del estado

### 3) Generar split temporal persistido + tensores train/val/test

```bash
python src/data/generate_temporal_splits.py
```

Este script:
- hace split temporal usando `trajectorys_df.csv`
- guarda:
  - `data/processed/splits_temporal.json`
  - `data/processed/tensor_dataset_train.pt`
  - `data/processed/tensor_dataset_val.pt`
  - `data/processed/tensor_dataset_test.pt`

### 3b) Generar dataset tokenizado para Trajectory Transformer (paper-near)

```bash
python src/data/build_tt_dataset.py
```

Este script:
- reutiliza el mismo `splits_temporal.json` para mantener comparabilidad con BC/DT
- ajusta discretización solo con `train`
- guarda:
  - `data/processed/tt_discretizer.pt`
  - `data/processed/tt_dataset_train.pt`
  - `data/processed/tt_dataset_val.pt`
  - `data/processed/tt_dataset_test.pt`

### 4) Entrenar baseline BC

```bash
python src/models/behavior_cloning_train.py
```

- Usa los splits persistidos ya generados
- Entrena BC y guarda `models/modelo_baseline_bc.pth`
- Reporta métricas en test para BC y Popularity

### 5) Entrenar Trajectory Transformer

```bash
python src/models/trajectory_transformer_train.py
```

- Usa `tt_dataset_{train,val,test}.pt` y `tt_discretizer.pt`
- Entrena TT token-level autoregresivo sobre trayectoria discretizada
- Early stopping por `val_loss` (señal suave)
- Selección de checkpoint final por métrica de acción en `val` (configurable en `CONFIG`)
- Guarda `models/modelo_trajectory_transformer_tokens.pth`
- Puede evaluar `TT-planner` con beam search para ranking de acción inmediata (`HR@K`, `NDCG@K`, `MRR`)

### 6) Entrenar Decision Transformer

```bash
python src/models/decision_transformer_train.py
```

- Usa los mismos splits persistidos, `rtgs` y `timesteps`
- Implementa la secuencia paper-style `(R_t, s_t, a_t)` con embeddings de timestep
- Early stopping por `val_loss` y selección de checkpoint por métrica de acción en `val` (configurable)
- Guarda `models/modelo_decision_transformer.pth`
- Puede testear en modo `teacher_forced`, `manual_target_return` o ambos desde `CONFIG["test_eval_mode"]`
- En `manual_target_return`, el valor inicial se fija con `CONFIG["manual_test_target_return"]`
- En modo `both`, el bloque `teacher_forced` imprime un resumen del `rtg` real observado en test para contextualizar la comparación
- Expone inferencia paper-style mediante `DecisionTransformer.get_action(...)`, donde el `target return` debe fijarse manualmente

## Grid Search TT/DT

```bash
python src/models/grid_search_tt_dt.py
```

Características:
- Selección de modelo(s): `tt`, `dt` o ambos
- Espacios de búsqueda separados para `dt` y `tt` (`search_space_dt`, `search_space_tt`)
- Espacio numérico: `min`, `max`, `steps`, `dtype`
- Espacio categórico: `values`
- Progreso impreso por trial (`% modelo` y `% total`)
- Filtrado automático de combinaciones inválidas (por ejemplo `d_model % num_heads != 0`)
- Early stopping por trial (por `val_loss`)
- Selección de checkpoint por métrica de acción en `val` (configurable por modelo)

Salidas:
- `data/processed/grid_search/grid_search_results_<timestamp>.csv`
- `data/processed/grid_search/grid_search_best_<timestamp>.json`

## Métricas

Todas las evaluaciones usan:
- `HR@K`
- `NDCG@K`
- `MRR`

Con el mismo esquema de datos y split para asegurar comparabilidad entre BC, TT y DT.

Nota para `Decision Transformer`:
- Las métricas del script siguen siendo offline y teacher-forced con el `rtg` observado del dataset.
- La inferencia paper-style no usa el `rtg` futuro real: requiere fijar un `target return` inicial y actualizarlo online con la recompensa observada.
- El modo `manual_target_return` sigue evaluando sobre trayectorias logueadas: cambia la condición de retorno, pero no hace rollout cerrado de política.
- Si `CONFIG["manual_test_target_return"] = None`, el script usa como valor inicial una sugerencia basada en el cuantil `CONFIG["target_return_hint_quantile"]` calculado sobre train.

Nota para `Trajectory Transformer`:
- El entrenamiento es token-level de trayectoria completa (paper-near), no clasificación directa de acción.
- La evaluación `TT-planner` rankea acciones inmediatas inducidas por planning con beam search.
- La selección de checkpoint puede usar métrica planner en `val`, manteniendo `early stopping` por `val_loss`.

## Configuración

Todos los scripts principales usan panel `CONFIG` dentro del archivo (sin CLI obligatorio):
- épocas
- learning rate
- arquitectura
- early stopping
- top-k
- paths

## Nota de versionado

Por defecto, artefactos grandes generados (`.pth`, splits `.pt`, resultados de grid search) están ignorados por `.gitignore` para mantener el repositorio liviano y enfocado en código/documentación.
