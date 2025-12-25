from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import os

class TrainingCallback(BaseCallback):
    """
    Callback personnalisé pour le monitoring pendant l'entraînement
    """
    
    def __init__(self, 
                 check_freq: int = 1000,
                 save_path: str = './models/checkpoints/',
                 verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.save_path = save_path
        self.best_mean_reward = -np.inf
        self.episode_rewards = []
        self.episode_lengths = []
        
        # Créer le dossier de sauvegarde
        os.makedirs(save_path, exist_ok=True)
    
    def _init_callback(self) -> None:
        """Initialisation du callback"""
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
    
    def _on_step(self) -> bool:
        """
        Appelé à chaque step
        Retourne False pour arrêter l'entraînement
        """
        # Vérifier périodiquement
        if self.n_calls % self.check_freq == 0:
            # Récupérer les infos des épisodes terminés
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep_info['r'] for ep_info in self.model.ep_info_buffer])
                mean_length = np.mean([ep_info['l'] for ep_info in self.model.ep_info_buffer])
                
                if self.verbose > 0:
                    print(f"\n📊 Step {self.n_calls}")
                    print(f"   Mean reward: {mean_reward:.2f}")
                    print(f"   Mean episode length: {mean_length:.1f}")
                
                # Sauvegarder si meilleur modèle
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    if self.verbose > 0:
                        print(f"   🏆 New best mean reward: {self.best_mean_reward:.2f}")
                    
                    # Sauvegarder le meilleur modèle
                    save_path = os.path.join(self.save_path, 'best_model')
                    self.model.save(save_path)
                    if self.verbose > 0:
                        print(f"   💾 Best model saved to {save_path}")
        
        return True
    
    def _on_training_end(self) -> None:
        """Appelé à la fin de l'entraînement"""
        if self.verbose > 0:
            print(f"\n✅ Training finished!")
            print(f"   Best mean reward achieved: {self.best_mean_reward:.2f}")


class EpisodeStatsCallback(BaseCallback):
    """
    Callback pour collecter des statistiques détaillées par épisode
    """
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_stats = []
        self.current_episode_rewards = []
        self.current_episode_length = 0
    
    def _on_step(self) -> bool:
        """Collecte les stats à chaque step"""
        self.current_episode_length += 1
        
        # Vérifier si l'épisode est terminé
        if self.locals.get('dones', [False])[0]:
            episode_stat = {
                'episode': len(self.episode_stats),
                'total_reward': sum(self.current_episode_rewards),
                'length': self.current_episode_length,
                'avg_reward': np.mean(self.current_episode_rewards) if self.current_episode_rewards else 0
            }
            
            self.episode_stats.append(episode_stat)
            
            # Reset pour le prochain épisode
            self.current_episode_rewards = []
            self.current_episode_length = 0
            
            if self.verbose > 0 and len(self.episode_stats) % 10 == 0:
                print(f"Episode {len(self.episode_stats)}: Reward={episode_stat['total_reward']:.1f}")
        
        return True
    
    def get_stats(self):
        """Retourne les statistiques collectées"""
        return self.episode_stats


class ProgressBarCallback(BaseCallback):
    """
    Callback avec barre de progression
    """
    
    def __init__(self, total_timesteps: int, verbose: int = 1):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.pbar = None
    
    def _on_training_start(self) -> None:
        """Initialise la barre de progression"""
        from tqdm import tqdm
        self.pbar = tqdm(total=self.total_timesteps, desc="Training")
    
    def _on_step(self) -> bool:
        """Met à jour la barre de progression"""
        if self.pbar is not None:
            self.pbar.update(1)
        return True
    
    def _on_training_end(self) -> None:
        """Ferme la barre de progression"""
        if self.pbar is not None:
            self.pbar.close()
