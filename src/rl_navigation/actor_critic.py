"""Actor-crítico de PPO: redes de política y de valor, y el agente que las usa.

Esqueleto con firmas y formas de tensores; los cuerpos marcados con TODO los
escribe el equipo. tests/test_actor_critic.py falla hasta completarlos.

Contrato con el resto del código (ver docs/ACTOR_CRITICO.md):
- evaluation.evaluate() usa agent.policy, agent.critic y
  agent.act(obs, deterministic) -> (acción, log_prob, valor).
- Los rollouts llaman act() con la observación de uno o de varios entornos.
- El cálculo de GAE pide value() de la última observación del rollout.
- losses.ppo_loss() llama evaluate_actions() sobre cada minibatch.
"""
from dataclasses import asdict
import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def layer_init(layer, std=math.sqrt(2), bias=0.0):
    """Inicializar pesos ortogonales con ganancia std y sesgo constante; devolver la capa.

    Valores habituales: sqrt(2) en capas ocultas, 0.01 en la cabeza de la
    política (empieza casi uniforme) y 1.0 en la cabeza del crítico.
    """
    nn.init.orthogonal_(layer.weight, gain=std) # W ortogonal, escalada por gain
    nn.init.constant_(layer.bias, bias) #todos los sesgos = 0.0

    return layer


class MLPEncoder(nn.Module):
    """Codificar observaciones vectoriales (CartPole: shape=(4,)).

    Entrada float (B, D) -> salida (B, hidden_size). Sugerencia: dos capas
    Linear + Tanh inicializadas con layer_init.
    """

    def __init__(self, input_dim, hidden_size):
        super().__init__()
        self.output_dim = hidden_size
        self.lineal = layer_init(nn.Linear(input_dim, hidden_size))
        self.lineal2 = layer_init(nn.Linear(hidden_size, hidden_size))
        self.activation = nn.Tanh()


    def forward(self, obs):
        """Devolver características (B, output_dim) a partir de obs (B, D)."""
        x = self.activation(self.lineal(obs.float())) # Asegurarse de que la entrada sea float32
        return self.activation(self.lineal2(x))


class CNNEncoder(nn.Module):
    """Codificar la pila de imágenes de Craftium: (B, 12, 64, 64) en uint8.

    Sugerencia (arquitectura de Nature DQN): pasar a float y dividir por 255;
    Conv 32@8x8 stride 4, Conv 64@4x4 stride 2, Conv 64@3x3 stride 1, todas con
    ReLU; Flatten; Linear a hidden_size + ReLU. Con 64x64 el mapa final mide
    64x4x4 = 1024; calcularlo pasando un tensor de ceros evita fijarlo a mano.
    """

    def __init__(self, shape, hidden_size):
        super().__init__()
        self.output_dim = hidden_size

        self.conv1 = layer_init(nn.Conv2d(in_channels=shape[0], out_channels=32, kernel_size=8, stride=4))
        self.conv2 = layer_init(nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2))
        self.conv3 = layer_init(nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1))
        self.conv = nn.Sequential(
            self.conv1,
            nn.ReLU(),
            self.conv2,
            nn.ReLU(),
            self.conv3,
            nn.ReLU(),
            nn.Flatten()
        )

        with torch.no_grad():
            salida = self.conv(torch.zeros(1, *shape))
            n = salida.shape[1]
        
        self.linear = nn.Sequential(
            layer_init(nn.Linear(n, hidden_size)),
            nn.ReLU(),
        )



    def forward(self, obs):
        """Devolver características (B, output_dim) a partir de obs (B, C, H, W)."""
        x = obs.float() / 255.0
        x = self.conv(x)
        x = self.linear(x)
        return x


def make_encoder(shape, hidden_size, encoder="nature"):
    """Elegir MLPEncoder si shape tiene una dimensión; con tres, el encoder de imágenes pedido.

    encoder: "nature" (CNNEncoder, salida hidden_size) o "impala" (ppg.ImpalaEncoder,
    salida 256). PPO y PPG llaman a esta función para usar la misma red.
    """
    if len(shape) == 1:
        return MLPEncoder(shape[0], hidden_size)
    if len(shape) == 3:
        if encoder == "nature":
            return CNNEncoder(shape, hidden_size)
        if encoder == "impala":
            from .ppg import ImpalaEncoder  # import tardío: ppg.py importa este módulo

            return ImpalaEncoder(shape)
        raise ValueError(f"encoder desconocido: {encoder!r} (se espera 'nature' o 'impala')")
    raise ValueError(f"Forma de observación no soportada: {shape}")


class Policy(nn.Module):
    """Actor: observación -> logits (B, n_actions) de una distribución categórica."""

    def __init__(self, shape, n_actions, hidden_size, encoder="nature"):
        super().__init__()
        self.encoder = make_encoder(shape, hidden_size, encoder)
        self.head = layer_init(nn.Linear(self.encoder.output_dim, n_actions), std=0.01)

    def forward(self, obs):
        """Devolver logits (B, n_actions) sin normalizar."""
        return self.head(self.encoder(obs))

    def distribution(self, obs):
        """Devolver Categorical construida con los logits de obs."""
        return Categorical(logits=self(obs))


class Critic(nn.Module):
    """Crítico: observación -> valor estimado V(s) con forma (B,)."""

    def __init__(self, shape, hidden_size, encoder="nature"):
        super().__init__()
        self.encoder = make_encoder(shape, hidden_size, encoder)
        self.head = layer_init(nn.Linear(self.encoder.output_dim, 1), std=1.0)
        

    def forward(self, obs):
        """Devolver valores (B,); quitar la última dimensión de tamaño 1."""
        return self.head(self.encoder(obs)).squeeze(-1)


class ActorCriticAgent:
    """Agente PPO con política y crítico separados, en el dispositivo de config.

    Las redes separadas simplifican el contrato de evaluate() y la fase de
    valor de PPG; compartir el codificador sería una variante a justificar.
    """

    def __init__(self, shape, n_actions, config):
        self.shape, self.n_actions, self.config = tuple(shape), int(n_actions), config
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
        self.policy = Policy(self.shape, self.n_actions, config.hidden_size, config.encoder).to(self.device)
        self.critic = Critic(self.shape, config.hidden_size, config.encoder).to(self.device)

    def parameters(self):
        """Devolver los parámetros de ambas redes, para un único optimizador."""
        return list(self.policy.parameters()) + list(self.critic.parameters())

    def to_tensor(self, obs):
        """Convertir obs a tensor en el dispositivo y agregar el eje de batch si falta.

        Devuelve (tensor, single). single es True si obs era una sola
        observación con forma self.shape. Las imágenes se mantienen en uint8:
        la normalización corresponde al codificador.
        """
        tensor = torch.as_tensor(np.asarray(obs), device=self.device)
        if not tensor.is_floating_point() and tensor.dtype != torch.uint8:
            tensor = tensor.float()
        if tensor.dtype == torch.float64:
            tensor = tensor.float()
        single = tuple(tensor.shape) == self.shape
        return (tensor.unsqueeze(0) if single else tensor), single

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Elegir acciones sin gradientes; devolver (acción, log_prob, valor).

        Una observación -> (int, float, float). Un batch (B, *shape) -> tres
        arreglos NumPy de forma (B,). deterministic=True elige la acción de
        mayor probabilidad (argmax de los logits); si no, se muestrea.
        """
        tensor, single = self.to_tensor(obs)
        dist = self.policy.distribution(tensor)
        if deterministic:
            action = dist.mode
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        value = self.critic(tensor)
        if single:
            action = action.item()
            log_prob = log_prob.item()
            value = value.item()
        else:
            action = action.cpu().numpy()
            log_prob = log_prob.cpu().numpy()
            value = value.cpu().numpy()
        
        return action, log_prob, value

    def evaluate_actions(self, obs, actions):
        """Recalcular, con gradientes, log_prob (B,), entropía (B,) y valor (B,).

        obs: tensor (B, *shape); actions: tensor long (B,). Lo usa ppo_loss()
        para comparar la política actual con la que recogió el rollout.
        """
        dist = self.policy.distribution(obs)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        value = self.critic(obs)
        return log_prob, entropy, value

    @torch.no_grad()
    def value(self, obs):
        """Devolver V(obs) sin gradientes: float para una observación, NumPy (B,) para un batch."""
        tensor, single = self.to_tensor(obs)
        value = self.critic(tensor)
        if single:
            value = value.item()
        else:
            value = value.cpu().numpy()
        return value

    def save(self, path, **extra):
        """Guardar pesos y las claves config, shape y n_actions que pide evaluation.main.

        extra permite agregar datos simples (por ejemplo el paso global);
        torch.load(weights_only=True) solo acepta tensores y tipos básicos.
        """
        torch.save({"config": asdict(self.config), "shape": list(self.shape),
                    "n_actions": self.n_actions, "policy": self.policy.state_dict(),
                    "critic": self.critic.state_dict(), **extra}, path)

    def load(self, path):
        """Cargar los pesos de un checkpoint creado por save(); devolver el diccionario leído."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.policy.load_state_dict(state["policy"])
        self.critic.load_state_dict(state["critic"])
        return state
