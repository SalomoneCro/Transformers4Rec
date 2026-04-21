# TT Transition Branch

Esta rama existe para migrar el `Trajectory Transformer` actual hacia una version fiel o cercana al paper, sin romper `main` ni contaminar la comparacion vigente con `Behavior Cloning` y `Decision Transformer`.

La motivacion principal es metodologica:

- el `TT` actual del repo no modela la trayectoria conjunta como en el paper;
- hoy funciona mas como un predictor autoregresivo de `a_t` condicionado en `s_t` y `a_{t-1}`;
- no discretiza `state`, `reward` ni `RTG`;
- no hace planning con `beam search`;
- por lo tanto, hoy no captura la ventaja planner del `Trajectory Transformer`.

El objetivo de esta transicion es separar dos cosas:

1. entrenamiento paper-faithful o paper-near para `Trajectory Transformer`;
2. evaluacion final centrada en recomendacion de proxima accion, comparable con `Decision Transformer`.

## Criterio metodologico

La comparacion final entre modelos se va a hacer sobre la misma tarea downstream:

- rankear la proxima accion;
- usando los mismos splits temporales;
- sobre las mismas trayectorias base;
- midiendo `HR@K`, `NDCG@K` y `MRR`.

La diferencia es que:

- `DT` rankea acciones a partir de logits sobre `a_t`;
- `TT-planner` inducira un ranking sobre la primera accion a partir de planning con `beam search`.

En otras palabras, `TT` va a elegir una accion inmediata segun la calidad de la mejor trayectoria futura que empiece con esa accion.

## Bloques de trabajo

### Bloque 1. Definir formato de datos TT reutilizando los mismos splits temporales del repo

Objetivo:

- mantener como fuente comun `data/processed/trajectorys_df.csv`;
- mantener comparabilidad con `data/processed/splits_temporal.json`;
- no tocar el pipeline de `DT` ni de `BC`.

Estado:

- completado.

### Bloque 2. Implementar pipeline TT de discretizacion y tokenizacion por trayectoria

Objetivo:

- leer trayectorias completas;
- calcular `RTG` por trayectoria;
- ajustar discretizacion solo con `train`;
- generar artefactos TT separados.

Estado:

- completado.

Implementacion actual:

- [build_tt_dataset.py](/Users/pedro/Desktop/Transformers4Rec/src/data/build_tt_dataset.py)
- [tt_dataset_utils.py](/Users/pedro/Desktop/Transformers4Rec/src/data/tt_dataset_utils.py)

Artefactos generados:

- `data/processed/tt_discretizer.pt`
- `data/processed/tt_dataset_train.pt`
- `data/processed/tt_dataset_val.pt`
- `data/processed/tt_dataset_test.pt`

Contrato actual del dataset TT:

- `observation_dim = 25`
- `action_dim = 47`
- `transition_dim = 28`
- `local_vocab_size = 100` (bins por slot)
- `global_vocab_size = 2801` (tokens reales de trayectoria, incluyendo `stop`)
- `stop_token_id = 2800`
- layout por transicion:
  - posiciones `0..24`: estado discretizado
  - posicion `25`: accion
  - posicion `26`: reward
  - posicion `27`: RTG

Cada transicion se tokeniza como:

```text
[s_t^1, s_t^2, ..., s_t^25, a_t, r_t, R_t]
```

La discretizacion se ajusta solo sobre `train` y luego se aplica a `val` y `test`.

### Bloque 3. Reescribir el modelo TT como decoder autoregresivo sobre tokens de trayectoria

Objetivo:

- reemplazar el modelo actual por un decoder-only causal tipo GPT;
- entrenar con `next-token loss` sobre secuencias de trayectoria tokenizadas;
- muestrear ventanas desde trayectorias completas.

Estado:

- completado.

Implementacion actual:

- [trajectory_transformer_train.py](/Users/pedro/Desktop/Transformers4Rec/src/models/trajectory_transformer_train.py)

Caracteristicas implementadas:

- consume `tt_dataset_{train,val,test}.pt`;
- construye ventanas autoregresivas de tokens (`input -> next-token target`);
- usa decoder causal tipo GPT (self-attention enmascarada);
- entrena con `CrossEntropyLoss(ignore_index=-100)`;
- guarda checkpoint con metadatos del contrato TT.

### Bloque 4. Implementar evaluacion TT-planner con beam search y ranking de primera accion

Objetivo:

- condicionar en el prefijo real observado;
- correr `beam search` a horizonte `H`;
- puntuar planes futuros;
- agrupar planes por primera accion;
- inducir un ranking de acciones;
- medir `HR@K`, `NDCG@K`, `MRR` igual que en `DT`.

Estado:

- completado.

Implementacion actual:

- [trajectory_transformer_train.py](/Users/pedro/Desktop/Transformers4Rec/src/models/trajectory_transformer_train.py)

Caracteristicas implementadas:

- planner por `beam search` sobre tokens de trayectoria;
- planning condicionado por prefijo real observado;
- score de plan basado en recompensa acumulada predicha + heuristica de valor (`RTG`) + regularizacion por log-prob;
- ranking de acciones inducido por el mejor plan cuya primera accion coincide;
- metricas de ranking de accion `HR@K`, `NDCG@K`, `MRR` comparables con DT.

Nota operativa:

- el planner quedo implementado pero desactivado por defecto (`CONFIG["planner_eval_enabled"]=False`) para evitar costos altos accidentales; se activa explicitamente cuando se quiere evaluar `TT-planner`.

### Bloque 5. Ajustar seleccion de checkpoint, metricas y compatibilidad con grid search/README

Objetivo:

- seleccionar checkpoints TT por metrica downstream de accion, no solo por loss de tokens;
- actualizar `grid_search_tt_dt.py`;
- actualizar la documentacion principal.

Estado:

- completado.

Avance implementado:

- `Decision Transformer` y `Trajectory Transformer` ahora mantienen `early stopping` por `val_loss`, pero seleccionan el checkpoint final por metrica de accion en `val` (configurable).
- esto reduce la inestabilidad del corte (senal suave) sin perder alineacion con el objetivo downstream de recomendacion.
- `grid_search_tt_dt.py` fue migrado al TT token-level/planner y ahora usa espacios de busqueda separados por modelo.
- `README.md` principal fue alineado al flujo nuevo de TT (`build_tt_dataset.py`, checkpoint token-level y evaluacion planner).

## Decisiones de diseno ya tomadas

- `DT` y `BC` siguen intactos durante esta transicion.
- `TT` usa su propio pipeline de datos, pero comparte exactamente los mismos splits temporales.
- La evaluacion final de `TT` va a estar centrada en accion inmediata, no en reconstruccion completa de trayectoria.
- El criterio correcto para `TT-planner` sera:
  - planear trayectorias futuras;
  - inducir score por primera accion;
  - rankear acciones con ese score.

## Limitacion metodologica a explicitar

La evaluacion seguira siendo offline y basada en logs. Entonces:

- mide ranking de acciones contra la accion observada;
- no estima de forma no sesgada el reward contrafactual real de una accion no logueada.

Eso no invalida la comparacion como benchmark de recomendacion, pero si hay que dejarlo explicito.

## Estado de la rama

Rama de trabajo:

- `TT_transition`

Estado actual:

- dataset TT separado implementado;
- artefactos TT generados y validados;
- entrenamiento token-level TT implementado;
- evaluacion `TT-planner` implementada;
- seleccion de checkpoint por metrica downstream en `val` implementada para DT y TT;
- `grid_search_tt_dt.py` alineado al TT nuevo;
- README principal alineado al flujo actualizado;
- bloques 1..5 completos en esta rama de transicion.

## Siguiente paso recomendado

Siguiente foco recomendado:

- estabilizar costos/tiempos de evaluacion planner para corridas largas;
- correr grid search completo con rangos finales de hiperparametros;
- preparar PR de merge a `main` con resultados comparativos finales.
