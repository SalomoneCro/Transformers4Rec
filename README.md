# Transformers4Rec

Repositorio de tesis para recomendación secuencial de accionables usando aprendizaje supervisado y RL offline con Transformers.

## Estado del proyecto

Modelos implementados:
- `Popularity` (baseline global)
- `Behavior Cloning (MLP)` en `src/models/behavior_cloning_train.py`
- `Trajectory Transformer` en `src/models/trajectory_transformer_train.py`
- `Decision Transformer` en `src/models/decision_transformer_train.py`
- `Evaluación comparativa final` en `src/models/evaluate_model_comparison.py`
- `Grid Search` para `TT/DT` en `src/models/grid_search_tt_dt.py`

Pipeline reproducible:
- Split por grupos de sellers persistido (`train/val/test_pro/test_new/test_growth/test_mostly`)
- Artefactos de preprocesamiento persistidos (mapeo de acciones, scaler, columnas de estado)
- Métricas consistentes entre modelos y cohortes: `HR@K`, `NDCG@K`, `MRR`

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
    evaluate_model_comparison.py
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
- `Behavior Cloning` usa los tensores por grupo generados desde este artefacto base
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

- Usa `splits_seller_groups.json` y los artefactos `tensor_dataset_group_*`
- Entrena BC y guarda `models/modelo_baseline_bc.pth`
- Reporta métricas por `test_pro`, `test_new`, `test_growth`, `test_mostly` para BC y Popularity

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

Nota metodológica para `Trajectory Transformer`:
- El entrenamiento optimiza un objetivo `token-level` autoregresivo (predicción de tokens de la trayectoria).
- La evaluación final de recomendación usa `TT-planner` (beam search) para rankear acciones inmediatas.
- Por lo tanto, el objetivo de entrenamiento y el objetivo de evaluación no son idénticos: se usa una proxy en train y una métrica de decisión en test.
- Esta diferencia puede hacer que el testeo sea más lento que el entrenamiento, porque el planner realiza inferencia secuencial y combinatoria por paso.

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

### 7) Generar cuadros comparativos finales

```bash
python src/models/evaluate_model_comparison.py
```

Este script es el punto de entrada para obtener las tablas finales de comparación. No usa `grid_search`.
Para correrlo en una VM y generar tambien las imagenes de cada tabla, usar `scripts/run_full_model_comparison_vm.py`.

Modelos evaluados:
- `Popularity`
- `Behavior Cloning`
- `Decision Transformer`
- `Trajectory Transformer`

Conjuntos de testeo:
- `test_pro`
- `test_new`
- `test_growth`
- `test_mostly`

Métricas reportadas:
- `HR@5`
- `HR@10`
- `NDCG@5`
- `NDCG@10`
- `MRR`
- `Latencia` por modelo y por split (`segundos totales` y `ms/sample`)

Configuracion final de `Decision Transformer`:
- `CONFIG["dt_eval_modes"] = ["manual_target_return"]`
- `manual_target_return = p90 del RTG inicial observado en train * 1.25`
- el mismo `manual_target_return` se usa para `test_pro`, `test_new`, `test_growth` y `test_mostly`

Configuracion de prueba para `Trajectory Transformer`:
- `tt_planner_horizon_transitions = 2`
- `tt_planner_eval_action_candidates = 8`
- `tt_planner_eval_max_trajectories = 30`
- `tt_planner_eval_max_steps_per_traj = 3`

Artefactos requeridos antes de correr:
- `data/processed/splits_seller_groups.json`
- `data/processed/tensor_dataset_group_train.pt`
- `data/processed/tensor_dataset_group_val.pt`
- `data/processed/tensor_dataset_group_test_pro.pt`
- `data/processed/tensor_dataset_group_test_new.pt`
- `data/processed/tensor_dataset_group_test_growth.pt`
- `data/processed/tensor_dataset_group_test_mostly.pt`
- `data/processed/dt_dataset_train.pt`
- `data/processed/dt_dataset_val.pt`
- `data/processed/dt_dataset_test_pro.pt`
- `data/processed/dt_dataset_test_new.pt`
- `data/processed/dt_dataset_test_growth.pt`
- `data/processed/dt_dataset_test_mostly.pt`
- `data/processed/tt_dataset_train.pt`
- `data/processed/tt_dataset_val.pt`
- `data/processed/tt_dataset_test_pro.pt`
- `data/processed/tt_dataset_test_new.pt`
- `data/processed/tt_dataset_test_growth.pt`
- `data/processed/tt_dataset_test_mostly.pt`
- `data/processed/tt_discretizer.pt`
- `models/modelo_baseline_bc.pth`
- `models/modelo_decision_transformer.pth`
- `models/modelo_trajectory_transformer_tokens.pth`

Orden recomendado para regenerar todo desde datos procesados, si hiciera falta:

```bash
python src/data/generate_seller_group_splits.py
python src/data/build_dt_dataset.py
python src/data/build_tt_dataset.py
python src/models/behavior_cloning_train.py
python src/models/decision_transformer_train.py
python src/models/trajectory_transformer_train.py
python src/models/evaluate_model_comparison.py
```

Si los datasets y checkpoints anteriores ya existen, no hace falta reentrenar. Para la evaluacion final completa, el comando recomendado es:

```bash
python -u scripts/run_full_model_comparison_vm.py
```

Salidas principales:
- `data/processed/model_comparison/model_comparison_long.csv`
- `data/processed/model_comparison/comparison_pro.csv`
- `data/processed/model_comparison/comparison_new.csv`
- `data/processed/model_comparison/comparison_growth.csv`
- `data/processed/model_comparison/comparison_mostly.csv`
- `data/processed/model_comparison/comparison_metric_HR_at_5.csv`
- `data/processed/model_comparison/comparison_metric_HR_at_10.csv`
- `data/processed/model_comparison/comparison_metric_NDCG_at_5.csv`
- `data/processed/model_comparison/comparison_metric_NDCG_at_10.csv`
- `data/processed/model_comparison/comparison_metric_MRR.csv`
- `data/processed/model_comparison/model_latency_long.csv`
- `data/processed/model_comparison/model_latency_totals.csv`
- `data/processed/model_comparison/images/*.png`

Formato de las salidas:
- `model_comparison_long.csv`: una fila por combinación `test_split + model + eval_mode`. Es el formato más cómodo para análisis posterior en Python/R.
- `comparison_pro.csv`, `comparison_new.csv`, `comparison_growth.csv`, `comparison_mostly.csv`: una tabla por conjunto de testeo, con modelos como filas y métricas como columnas.
- `comparison_metric_*.csv`: una tabla por métrica, con modelos como filas y cohortes como columnas. Este formato sirve directamente para cuadros de tesis.
- `model_latency_long.csv`: latencia por `model + eval_mode + split`, incluyendo `latency_seconds` y `latency_ms_per_sample`.
- `model_latency_totals.csv`: latencia agregada por `model + eval_mode` sobre todos los splits evaluados.
- `images/*.png`: una imagen por cada tabla CSV generada.
- `manifest.json`: índice de archivos generados.

Configuración relevante en `src/models/evaluate_model_comparison.py`:
- `CONFIG["models"]`: permite evaluar un subconjunto de modelos.
- `CONFIG["topk"]`: controla los `K` reportados en `HR@K` y `NDCG@K`.
- `CONFIG["dt_eval_modes"]`: en la evaluacion final usa `manual_target_return`.
- `CONFIG["dt_target_return_hint_quantile"]`: cuantil del RTG inicial observado en train; por defecto `0.9`.
- `CONFIG["dt_target_return_multiplier"]`: multiplicador aplicado al cuantil anterior; por defecto `1.25`.
- `CONFIG["dt_eval_max_steps_per_traj"]`: permite limitar pasos evaluados por trayectoria para DT.
- `CONFIG["tt_planner_eval_max_trajectories"]`: permite limitar cantidad de trayectorias evaluadas por cohorte para TT-planner.
- `CONFIG["tt_planner_eval_max_steps_per_traj"]`: permite limitar pasos evaluados por trayectoria para TT-planner.
- `CONFIG["tt_planner_eval_action_candidates"]`: permite limitar acciones candidatas del planner para acelerar TT.

Nota sobre costo: `Trajectory Transformer` se evalúa como `TT-planner`, con beam search. Si se deja `tt_planner_eval_max_trajectories = None` y `tt_planner_eval_max_steps_per_traj = None`, evalúa todo el split y puede tardar bastante. Para una corrida rápida de prueba se puede fijar, por ejemplo, `50` trayectorias y `10` pasos por trayectoria.

Nota metodológica: todas las métricas son offline y comparan el ranking de acciones recomendado contra la acción observada en el log. No estiman reward contrafactual de acciones no tomadas.

### 7b) Ejecutar evaluacion completa dentro de la VM

Si ya copiaste el repo a la VM y ya entraste por SSH, correr estos comandos dentro de la consola de la VM.

Entrar a la carpeta del repo:

```bash
cd ~/Transformers4Rec
```

Crear entorno e instalar dependencias:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Ejecutar la evaluacion completa y dejarla corriendo aunque cierres la terminal:

```bash
nohup .venv/bin/python -u scripts/run_full_model_comparison_vm.py > vm_evaluation.log 2>&1 &
```

Ver progreso:

```bash
tail -f vm_evaluation.log
```

Cuando el log muestre `Listo.`, los resultados quedan en:
- `data/processed/model_comparison/`
- `data/processed/model_comparison/images/`

## Grid Search TT/DT

```bash
python src/models/grid_search_tt_dt.py
```

El grid search queda como herramienta auxiliar de exploración de hiperparámetros. No forma parte del flujo de generación de cuadros comparativos finales; para eso usar `src/models/evaluate_model_comparison.py`.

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

Con el mismo esquema de datos y split para asegurar comparabilidad entre Popularity, BC, DT y TT.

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
- El entrenamiento está orientado a `token loss`, mientras que la evaluación de recomendación usa `planning`.
- La evaluación con planner depende de parámetros como `horizon`, `beam_width` y cantidad de acciones candidatas.
- Si esos parámetros son altos o no se acotan, la latencia de evaluación puede superar ampliamente el tiempo de entrenamiento.

## Configuración

Todos los scripts principales usan panel `CONFIG` dentro del archivo (sin CLI obligatorio):
- épocas
- learning rate
- arquitectura
- early stopping
- top-k
- paths
- runtime de GPU/AMP y `DataLoader`

## Estructura tentativa del informe de tesis

Bloques sugeridos para una tesis escrita de `50-70` páginas A4 en LaTeX:

1) Introducción y problema
- Contexto de negocio y motivación.
- Definición del problema de recomendación secuencial.
- Objetivo general, objetivos específicos y contribuciones.

2) Enfoque clásico con RL
- Por qué el problema puede formularse como RL.
- Fundamentos matemáticos: MDP, política, retorno, value, Bellman.
- Marco de offline RL y supuestos.

3) Limitaciones del enfoque clásico
- Riesgos de extrapolación offline.
- Dificultades de evaluación y costo computacional.
- Brecha entre formulación teórica y uso práctico en este dominio.

4) Fundamentos de Transformers
- Self-attention y modelado autoregresivo.
- Por qué los Transformers son adecuados para secuencias de decisiones.

5) Adaptación al problema: DT y TT
- Decision Transformer y Trajectory Transformer.
- Intuición de cada variante, ventajas y tradeoffs.
- Baselines de comparación (`Popularity`, `Behavior Cloning`).

6) Datos, pipeline y protocolo experimental
- Descripción de datos y cohorts (`pro/new/growth/mostly`).
- Splits, artefactos, entrenamiento y evaluación reproducible.
- Métricas de calidad (`HR@K`, `NDCG@K`, `MRR`) y costo (`latencia`).

7) Resultados y discusión
- Resultados por modelo y por cohorte.
- Análisis de sensibilidad (ej. parámetros del planner TT).
- Interpretación técnica y de negocio.

8) Conclusiones, limitaciones y trabajo futuro
- Síntesis de hallazgos frente a los objetivos.
- Amenazas a la validez.
- Líneas de mejora (online eval, tuning, robustez, escalabilidad).

## Nota de versionado

Por defecto, artefactos grandes generados (`.pth`, splits `.pt`, resultados de grid search) están ignorados por `.gitignore` para mantener el repositorio liviano y enfocado en código/documentación.
