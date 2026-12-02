# Tic-Tac-Toe

- `src/`       código necesario para hacer las ejecuciones usando módulos
- `configs/`   un JSON por experimento conteniendo el detalle de cada ejecución
- `runs/<run_id>/`  outputs por ejecución de cada juego, conteniendo: config, transiciones, partidas, épocas, llamadas al LLM, modelo y figuras generales (`figs/`)
- `analisis/`  notebook de análisis con todos los experimentos y las figuras generales de cada ejecución en `analisis/figs/`
- `_deprecado/` código deprecado por juegos no usados o experimentos anteriores (ver `_deprecado/DEPRECADOS.md`)

Todos: oponente aleatorio, el agente juega con X y siempre mueve primero, 100 épocas × 100 partidas, semilla fija.
Evaluación greedy cada época en las mismas 100 partidas (semilla 123).
LLM: DeepInfra, Llama 3.1 8B, temperatura 0, respuesta categórica (GANA / EMPATE / PIERDE).

| ID | Agente | Recompensa | Cuándo se asigna |
|----|--------|-----------|------------------|
| T0 | Q-Learning tabular | Estándar: +1 gana, +0.3 bloquea, 0 otra o empate, −1 si el rival gana después | Cada jugada |
| T1 | Q-Learning tabular | Estándar: +1 gana / 0 empata / −1 pierde | Al final de la partida |
| T2 | Q-Learning tabular | LLM: +1 gana / 0 empata / −1 pierde | Al final de la partida |
| T3 | DQN | Estándar: +1 gana, +0.3 bloquea, 0 otra o empate, −1 si el rival gana después | Cada jugada |
| T4 | DQN | LLM: +1 gana / 0 empata / −1 pierde | Al final de la partida |
| T5 | DQN | Estándar: +1 gana / 0 empata / −1 pierde | Al final de la partida |

## Comparaciones

- **Réplica del LLM (T1 vs T2, T5 vs T4):** misma recompensa, calculada por código o por el LLM. Con la misma semilla todo es determinista, así que T2 y T4 serían idénticos a T1 y T5 si el LLM acertara siempre: cualquier diferencia viene de sus errores y fallbacks.
- **Cuándo evaluar (T0 vs T1, T3 vs T5):** recompensa por jugada con bono por bloquear vs. solo el resultado de la partida.
- **Agente (Q-Learning vs DQN):** mismas recompensas con tabla Q o con red neuronal.

## Validación de prompts

`src/validar_prompts.py` (resultados en `runs/validacion_prompts_*`) mide si el LLM replica la recompensa antes de entrenar, con 30 casos de respuesta conocida por categoría:

- Por partida (T2, T4): 94% de aciertos.
- Por jugada: 51% de aciertos; 0% en BLOQUEA y EMPATE. Por eso no se entrenó ningún experimento con el LLM evaluando cada jugada (ver `_deprecado/DEPRECADOS.md`).
