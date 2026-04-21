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
    generate_seller_group_splits.py
    build_dt_dataset.py
    build_tt_dataset.py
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

### 1) (Opcional) Regenerar dataset tensorizado legacy

```bash
python src/data/data_transform2torch.py
```

Genera `data/processed/tensor_dataset.pt` con:
- `states`
- `actions`
- `rtgs`
- `timesteps`
- `attention_mask`

Uso actual:
- `Behavior Cloning` sigue usando este artefacto legacy
- `Decision Transformer` y `Trajectory Transformer` ahora construyen sus propios datasets a partir de trayectorias completas

### 2) Generar artefactos de preprocesamiento

```bash
python src/data/save_preprocessing_artifacts.py
```

Genera `data/processed/preprocessing_artifacts.json` con:
- `action_to_id` / `id_to_action`
- parámetros de `StandardScaler`
- columnas finales del estado

### 3) Generar split temporal persistido + artefactos base train/val/test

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

### 3b) Generar split por grupos de sellers para benchmark por cohortes

```bash
python src/data/generate_seller_group_splits.py
```

Reglas duras usadas por defecto:
- `pro`: `MeliPro` + `CrownJewels`
- `new`: `Newbie` + `Starter/Newbie`
- `growth`: `Emerging` + `Core`
- `mostly`: `Stall` + `Churn` + `HobbySeller` + `Seasonal` + `NKOB` + `unknown`

Este script:
- toma `CLUSTER_SELLER` desde el raw y asigna el grupo usando el primer snapshot temporal del seller
- arma un test aleatorio del `20%` dentro de cada grupo
- usa el `80%` restante para `train` + `val`
- por defecto resuelve paths relativos al root del repo, para poder correrlo en otra máquina aunque cambie la carpeta del checkout
- guarda:
  - `data/processed/splits_seller_groups.json`
  - `data/processed/splits_seller_group_pro.json`
  - `data/processed/splits_seller_group_new.json`
  - `data/processed/splits_seller_group_growth.json`
  - `data/processed/splits_seller_group_mostly.json`
  - `data/processed/seller_group_assignments.csv`

### 3c) Generar dataset de trayectorias completas para Decision Transformer (paper-style)

```bash
python src/data/build_dt_dataset.py
```

Este script:
- por defecto reutiliza `splits_seller_groups.json`
- por defecto resuelve paths relativos al root del repo
- preserva trayectorias completas por split
- guarda:
  - `data/processed/dt_dataset_train.pt`
  - `data/processed/dt_dataset_val.pt`
  - `data/processed/dt_dataset_test_pro.pt`
  - `data/processed/dt_dataset_test_new.pt`
  - `data/processed/dt_dataset_test_growth.pt`
  - `data/processed/dt_dataset_test_mostly.pt`

### 3d) Generar dataset tokenizado para Trajectory Transformer (paper-near)

```bash
python src/data/build_tt_dataset.py
```

Este script:
- por defecto reutiliza `splits_seller_groups.json`
- por defecto resuelve paths relativos al root del repo
- ajusta discretización solo con `train`
- guarda:
  - `data/processed/tt_discretizer.pt`
  - `data/processed/tt_dataset_train.pt`
  - `data/processed/tt_dataset_val.pt`
  - `data/processed/tt_dataset_test_pro.pt`
  - `data/processed/tt_dataset_test_new.pt`
  - `data/processed/tt_dataset_test_growth.pt`
  - `data/processed/tt_dataset_test_mostly.pt`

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

- Usa `tt_dataset_train.pt`, `tt_dataset_val.pt`, `tt_dataset_test_*.pt` y `tt_discretizer.pt`
- Detecta automáticamente `train`, `val` y todos los `test_*` definidos en `splits_seller_groups.json`
- Por defecto resuelve `splits_seller_groups.json` relativo al root del repo
- Entrena TT token-level autoregresivo sobre trayectoria discretizada
- Early stopping por `val_loss` (señal suave)
- Selección de checkpoint final por métrica de acción en `val` (configurable en `CONFIG`)
- Guarda `models/modelo_trajectory_transformer_tokens.pth`
- Si hay GPU Nvidia disponible, usa `cuda` automáticamente por defecto
- Expone knobs de runtime en `CONFIG`: `device`, `amp_enabled`, `amp_dtype`, `loader_num_workers`, `loader_pin_memory`, `allow_tf32`
- Puede evaluar `TT-planner` con beam search para ranking de acción inmediata (`HR@K`, `NDCG@K`, `MRR`)

### 6) Entrenar Decision Transformer

```bash
python src/models/decision_transformer_train.py
```

- Usa `dt_dataset_train.pt`, `dt_dataset_val.pt` y `dt_dataset_test_*.pt`, construidos a partir de trayectorias completas y los mismos splits que TT
- Detecta automáticamente `train`, `val` y todos los `test_*` definidos en `splits_seller_groups.json`
- Por defecto resuelve `splits_seller_groups.json` relativo al root del repo
- Implementa la secuencia paper-style `(R_t, s_t, a_t)` con embeddings de timestep
- Entrena sobre subsecuencias de longitud `K = CONFIG["max_context_len"]` dentro de cada split
- Early stopping por `val_loss` y selección de checkpoint por métrica de acción en `val` (configurable)
- Guarda `models/modelo_decision_transformer.pth`
- Si hay GPU Nvidia disponible, usa `cuda` automáticamente por defecto
- Expone knobs de runtime en `CONFIG`: `device`, `amp_enabled`, `amp_dtype`, `loader_num_workers`, `loader_pin_memory`, `allow_tf32`
- Puede testear en modo `teacher_forced`, `manual_target_return` o ambos desde `CONFIG["test_eval_mode"]`
- En `manual_target_return`, el valor inicial se fija con `CONFIG["manual_test_target_return"]`
- La evaluación recorre trayectorias completas por defecto; `CONFIG["eval_max_steps_per_traj"] = None` evalúa todos los pasos y permite recortar costo si se cambia a un entero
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
- El entrenamiento usa subsecuencias tipo paper sobre trayectorias completas, no un único tensor truncado por trayectoria.
- Las métricas del script siguen siendo offline y teacher-forced con el `rtg` observado del dataset.
- La inferencia paper-style no usa el `rtg` futuro real: requiere fijar un `target return` inicial y actualizarlo online con la recompensa observada.
- El modo `manual_target_return` sigue evaluando sobre trayectorias logueadas: cambia la condición de retorno, pero no hace rollout cerrado de política.
- La evaluación recorre un punto real de decisión por paso de trayectoria; puede limitarse con `CONFIG["eval_max_steps_per_traj"]` si se quiere acercar el costo a TT.
- Si `CONFIG["manual_test_target_return"] = None`, el script usa como valor inicial una sugerencia basada en el cuantil `CONFIG["target_return_hint_quantile"]` calculado sobre train.

Nota para `Trajectory Transformer`:
- El entrenamiento es token-level de trayectoria completa (paper-near), no clasificación directa de acción.
- La evaluación `TT-planner` rankea acciones inmediatas inducidas por planning con beam search.
- La selección de checkpoint puede usar métrica planner en `val`, manteniendo `early stopping` por `val_loss`.
- Cuando hay múltiples `test_*`, el script evalúa y reporta cada cohorte por separado.

## Configuración

Todos los scripts principales usan panel `CONFIG` dentro del archivo (sin CLI obligatorio):
- épocas
- learning rate
- arquitectura
- early stopping
- top-k
- paths
- runtime de GPU/AMP y `DataLoader`

## Nota de versionado

Por defecto, artefactos grandes generados (`.pth`, splits `.pt`, resultados de grid search) están ignorados por `.gitignore` para mantener el repositorio liviano y enfocado en código/documentación.
