from typing import List, Dict, Any
import numpy as np

class AgentManager:
    """Gère plusieurs agents RL"""
    
    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.agents = []
        self.agent_stats = {i: {'rewards': [], 'actions': []} for i in range(n_agents)}
    
    def add_agent(self, agent):
        """Ajoute un agent"""
        self.agents.append(agent)
    
    def get_actions(self, observations, deterministic: bool = True):
        """Obtient les actions de tous les agents"""
        if len(self.agents) == 1:
            # Un seul modèle contrôle tous les robots
            return self.agents[0].predict(observations, deterministic=deterministic)
        else:
            # Plusieurs modèles (un par robot)
            actions = []
            for i, agent in enumerate(self.agents):
                action = agent.predict(observations, deterministic=deterministic)
                actions.append(action[i])
            return np.array(actions)
    
    def update_stats(self, agent_id: int, reward: float, action: int):
        """Met à jour les statistiques"""
        self.agent_stats[agent_id]['rewards'].append(reward)
        self.agent_stats[agent_id]['actions'].append(action)
    
    def get_stats(self) -> Dict[int, Dict[str, Any]]:
        """Retourne les statistiques"""
        stats = {}
        for agent_id in range(self.n_agents):
            rewards = self.agent_stats[agent_id]['rewards']
            stats[agent_id] = {
                'total_reward': sum(rewards),
                'avg_reward': np.mean(rewards) if rewards else 0,
                'n_actions': len(self.agent_stats[agent_id]['actions'])
            }
        return stats
    
    def reset_stats(self):
        """Reset les statistiques"""
        self.agent_stats = {i: {'rewards': [], 'actions': []} for i in range(self.n_agents)}
