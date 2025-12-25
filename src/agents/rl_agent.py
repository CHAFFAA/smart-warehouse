from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
import numpy as np

class RLAgent:
    """Agent RL utilisant PPO de Stable-Baselines3"""
    
    def __init__(self, 
                 env,
                 learning_rate: float = 3e-4,
                 n_steps: int = 2048,
                 batch_size: int = 64,
                 gamma: float = 0.99,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        
        self.env = env
        self.device = device
        
        # Créer le modèle PPO
        self.model = PPO(
            policy='MlpPolicy',
            env=env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            gamma=gamma,
            verbose=1,
            device=device,
            tensorboard_log="./logs/tensorboard/"
        )
        
        print(f"✅ Agent RL créé sur {device}")
    
    def train(self, total_timesteps: int = 100000):
        """Entraîne l'agent"""
        print(f"🎓 Début de l'entraînement pour {total_timesteps} timesteps...")
        self.model.learn(total_timesteps=total_timesteps)
        print("✅ Entraînement terminé!")
    
    def predict(self, observation, deterministic: bool = True):
        """Prédit une action"""
        action, _states = self.model.predict(observation, deterministic=deterministic)
        return action
    
    def save(self, path: str):
        """Sauvegarde le modèle"""
        self.model.save(path)
        print(f"💾 Modèle sauvegardé: {path}")
    
    def load(self, path: str):
        """Charge un modèle"""
        self.model = PPO.load(path, env=self.env, device=self.device)
        print(f"📂 Modèle chargé: {path}")
