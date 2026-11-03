# Actor-crítico y pérdidas de PPO

Parte de Gabriel según la carta Gantt. Los archivos tienen firmas, formas de
tensores y docstrings; los cuerpos marcados con `TODO` los escribe el equipo.

| Archivo | Qué contiene |
|---|---|
| `src/rl_navigation/actor_critic.py` | Codificadores MLP/CNN, `Policy`, `Critic`, `ActorCriticAgent` |
| `src/rl_navigation/losses.py` | `policy_loss`, `value_loss`, `normalize`, `ppo_loss` |
| `tests/test_actor_critic.py` | Formas, contrato de `act()`, redes separadas, checkpoints |
| `tests/test_losses.py` | Ejemplos calculados a mano del recorte, KL y combinación |

Ya escritos (no son algoritmo): `make_encoder`, `Policy.distribution`,
`ActorCriticAgent.__init__`, `parameters`, `to_tensor`, `save` y `load`.

## Orden sugerido

1. `layer_init` y `MLPEncoder` → `Policy` y `Critic` → `act`, `evaluate_actions`, `value`.
   Con eso pasan las pruebas de CartPole de `test_actor_critic.py`.
2. `CNNEncoder` → pasan las pruebas parametrizadas con forma `(12, 64, 64)`.
3. `policy_loss`, `value_loss`, `normalize` → `ppo_loss`. Pasa `test_losses.py`.
4. En `agents.py`, que `make_agent` devuelva `ActorCriticAgent(shape, actions, config)`.

## Ejecutar las pruebas

```bash
cd "$HOME/projects/craftium-rl-project"
source /home/gabriel/rl-navigation/.venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
pytest tests/test_actor_critic.py tests/test_losses.py -q
```

Mientras falte un `TODO`, la prueba correspondiente falla con `NotImplementedError`.

## Ecuaciones (Schulman et al., 2017)

- Razón: `r = exp(log π_nuevo(a|s) − log π_viejo(a|s))`.
- Política: `L_π = −mean(min(r·A, clip(r, 1−ε, 1+ε)·A))`.
- Valor: `L_V = mean((V(s) − R)²)`; recorte de valor opcional (ver docstring).
- Total a minimizar: `L = L_π + c_v·L_V − c_e·mean(H[π(·|s)])`,
  con `c_v = value_coef`, `c_e = entropy_coef` y `ε = clip_epsilon` de `Config`.
- Diagnóstico: `approx_kl = mean((r − 1) − log r)` y `clip_fraction`.
  Si `approx_kl` supera `target_kl`, el bucle puede cortar las épocas restantes.

## Decisiones de diseño (para el informe)

- **Redes separadas** para política y crítico: `evaluate()` ya las espera así y
  PPG necesita una red de valor propia. Compartir el codificador CNN ahorra
  cómputo; si se prueba, va como variante.
- **Inicialización ortogonal**, cabeza de la política con 0.01 para empezar con
  una política casi uniforme (más exploración) y del crítico con 1.0.
- Las imágenes llegan en `uint8`; se normalizan dentro del codificador.

## Contrato con Kaori (rollouts y buffer) y Joaquín (GAE y bucle)

Propuesta, a confirmar con ellos:

- Durante el rollout: `actions, log_probs, values = agent.act(obs_batch)` con
  `obs_batch` de forma `(n_envs, *shape)`; guardar las tres salidas.
- Al cerrar el rollout: `last_values = agent.value(next_obs)` para el bootstrap de GAE.
- El buffer entrega minibatches como diccionario de tensores en `agent.device` con
  `obs`, `actions` (long), `log_probs`, `values`, `advantages` y `returns`, todos `(B, …)`.
- Bucle de actualización: `total, stats = ppo_loss(agent, batch, config)`;
  luego `optimizer.zero_grad()`, `total.backward()`,
  `nn.utils.clip_grad_norm_(agent.parameters(), config.max_grad_norm)`, `optimizer.step()`.
- Checkpoints con `agent.save(path, step=...)`: así los lee `rl-evaluate`.
