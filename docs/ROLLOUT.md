# Rollouts y buffer

## Flujo básico

```python
env = make_vector_env(config, n_envs)  # CartPole: Sync / Craftium: Async
buf = RolloutBuffer.from_env(env, config.rollout_steps)
obs, _ = env.reset(seed=config.seed)
try:
    obs, stats = collect_rollout(env, agent, buf, obs)  # llena el buffer
    # calcular advantages y returns con GAE (forma (n_steps, n_envs))
    for _ in range(config.epochs):
        for batch in buf.minibatches(advantages, returns, config.batch_size, rng, agent.device):
            total, stats_loss = ppo_loss(agent, batch, config)
            # backward, clip grad, optimizer step
finally:
    env.close()
```

## Campos del buffer

Todo tiene forma `(n_steps, n_envs, ...)` excepto `last_value` que es `(n_envs,)`.

| Campo | Qué guarda |
| --- | --- |
| `obs` | La obs **de la que salió** la acción `a_t` (no la siguiente). Mantiene uint8 en Craftium |
| `actions`, `log_probs`, `values` | `a_t`, `log π(a_t\|s_t)`, `V(s_t)` que salieron de `agent.act` |
| `rewards` | `r_t` |
| `terminated`, `truncated` | Van separados. Solo `truncated` usa bootstrap |
| `final_values` | `V(última obs real)` donde truncó (sin terminated); 0 en el resto |
| `last_value` | `V(next_obs)` al terminar el rollout |

Los entornos vectorizados reinician solos: después de terminar un episodio, `obs[t+1]` ya es del
episodio nuevo. Por eso cuando hay truncamiento se evalúa la obs real adentro de `collect_rollout`
(viene de `info["final_observation"]` en Gymnasium 0.29.1) y se guarda en `final_values`.

## Uso con GAE

```python
# delta_t = r_t + gamma * V_siguiente * (1 - terminated_t) - V(s_t)
# V_siguiente = values[t+1]  excepto en t = n_steps-1 que usa last_value
# si truncated_t: V_siguiente = final_values[t]
# el acumulado de GAE se corta cuando terminated o truncated (empieza episodio nuevo)
```

## Minibatches

- `minibatches(advantages, returns, batch_size, rng, device)` genera **una época** completa
- Todos los minibatches miden `batch_size`. Si `n_steps * n_envs` no es múltiplo, se descartan
  las muestras que sobran (es distinto en cada época)
- `batch_size >= 2` (si es 1, ppo_loss normaliza a nan)
- Claves del dict: `obs`, `actions` (long), `log_probs`, `values`, `advantages`, `returns`
