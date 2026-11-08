"""Pruebas de GAE con valores calculados a mano."""

import numpy as np
import pytest

from rl_navigation.gae import compute_gae

GAMMA = 0.9
R = np.array([1.0, 2.0, 3.0])
V = np.array([0.5, 0.4, 0.3])
LAST = 0.2
NO = np.zeros(3, dtype=bool)


def test_lambda_cero_es_el_error_td():
    rewards, values = np.array([1.0, 1.0, 1.0]), V
    adv, ret = compute_gae(rewards, values, NO, NO, LAST, GAMMA, 0.0)
    # δ_t = r + γ V(s_{t+1}) − V(s_t)
    np.testing.assert_allclose(adv, [0.86, 0.87, 0.88], rtol=1e-6)
    np.testing.assert_allclose(ret, adv + values, rtol=1e-6)


def test_lambda_uno_es_retorno_montecarlo_con_bootstrap():
    rewards = np.array([1.0, 1.0, 1.0])
    adv, ret = compute_gae(rewards, V, NO, NO, LAST, GAMMA, 1.0)
    # G2 = 1 + 0.9·0.2, G1 = 1 + 0.9·G2, G0 = 1 + 0.9·G1
    np.testing.assert_allclose(ret, [2.8558, 2.062, 1.18], rtol=1e-6)
    np.testing.assert_allclose(adv, ret - V, rtol=1e-6)


def test_terminated_a_mitad_corta_bootstrap_y_traza():
    term = np.array([False, True, False])
    adv, ret = compute_gae(R, V, term, NO, LAST, GAMMA, 0.95)
    # t=2: 3 + 0.9·0.2 − 0.3 = 2.88 (episodio nuevo, no se mezcla con t=1)
    # t=1: terminó → δ = 2 − 0.4 = 1.6, sin arrastre de t=2
    # t=0: 0.86 + 0.9·0.95·1.6 = 2.228
    np.testing.assert_allclose(adv, [2.228, 1.6, 2.88], rtol=1e-6)
    np.testing.assert_allclose(ret, adv + V, rtol=1e-6)


def test_truncated_a_mitad_hace_bootstrap_con_el_valor_final():
    trunc = np.array([False, True, False])
    final = np.array([0.0, 0.7, 0.0])
    adv, _ = compute_gae(R, V, NO, trunc, LAST, GAMMA, 0.95, final_values=final)
    # t=1: 2 + 0.9·0.7 − 0.4 = 2.23, la traza se corta igual
    # t=0: 0.86 + 0.855·2.23 = 2.76665
    np.testing.assert_allclose(adv, [2.76665, 2.23, 2.88], rtol=1e-6)


def test_truncated_sin_final_values_falla():
    trunc = np.array([False, True, False])
    with pytest.raises(ValueError, match="final_values"):
        compute_gae(R, V, NO, trunc, LAST, GAMMA, 0.95)


def test_ultimo_paso_terminated_ignora_last_value():
    term = np.array([False, False, True])
    a1, _ = compute_gae(R, V, term, NO, 0.0, GAMMA, 0.95)
    a2, _ = compute_gae(R, V, term, NO, 999.0, GAMMA, 0.95)
    np.testing.assert_allclose(a1, a2)


def _referencia(rewards, values, term, trunc, last_value, final, gamma, lam):
    """Versión ingenua, un entorno, recursión explícita."""
    n = len(rewards)
    adv = np.zeros(n)
    for t in range(n):
        g, discount = 0.0, 1.0
        for k in range(t, n):
            nxt = last_value if k == n - 1 else values[k + 1]
            if trunc[k]:
                nxt = final[k]
            if term[k]:
                nxt = 0.0
            g += discount * (rewards[k] + gamma * nxt - values[k])
            if term[k] or trunc[k]:
                break
            discount *= gamma * lam
        adv[t] = g
    return adv


def test_varios_entornos_son_independientes_y_coinciden_con_referencia():
    rng = np.random.default_rng(0)
    T, N = 20, 4
    rewards = rng.normal(size=(T, N))
    values = rng.normal(size=(T, N))
    last = rng.normal(size=N)
    final = rng.normal(size=(T, N))
    term = rng.random((T, N)) < 0.1
    trunc = (rng.random((T, N)) < 0.1) & ~term

    adv, ret = compute_gae(rewards, values, term, trunc, last, 0.99, 0.95, final_values=final)

    assert adv.shape == (T, N) and ret.shape == (T, N)
    assert adv.dtype == np.float32
    for e in range(N):
        esperado = _referencia(
            rewards[:, e], values[:, e], term[:, e], trunc[:, e], last[e], final[:, e], 0.99, 0.95
        )
        np.testing.assert_allclose(adv[:, e], esperado, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(ret, adv + values.astype(np.float32), rtol=1e-4, atol=1e-5)


def test_acepta_un_solo_entorno_1d():
    adv, ret = compute_gae(R, V, NO, NO, LAST, GAMMA, 0.95)
    assert adv.shape == (3,) and ret.shape == (3,)


def test_formas_inconsistentes_fallan():
    with pytest.raises(ValueError):
        compute_gae(R, V[:2], NO, NO, LAST, GAMMA, 0.95)