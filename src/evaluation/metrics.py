import numpy as np
from typing import List, Dict, Any

class MetricsCalculator:
    """Calcule les métriques de performance"""
    
    def __init__(self):
        self.metrics_history = []
    
    def calculate_episode_metrics(self, episode_data: Dict[str, Any]) -> Dict[str, float]:
        """Calcule les métriques pour un épisode"""
        metrics = {
            'total_reward': episode_data['total_reward'],
            'episode_length': episode_data['steps'],
            'items_collected': episode_data['items_collected'],
            'items_delivered': episode_data['items_delivered'],
            'success': episode_data['items_delivered'] >= episode_data['total_items'],
            'collisions': episode_data.get('collisions', 0),
            'efficiency': episode_data['items_delivered'] / episode_data['steps'] if episode_data['steps'] > 0 else 0,
            'avg_reward_per_step': episode_data['total_reward'] / episode_data['steps'] if episode_data['steps'] > 0 else 0
        }
        
        self.metrics_history.append(metrics)
        return metrics
    
    def calculate_aggregate_metrics(self, n_episodes: int = None) -> Dict[str, Any]:
        """Calcule les métriques agrégées"""
        if not self.metrics_history:
            return {}
        
        # Prendre les n derniers épisodes ou tous
        episodes = self.metrics_history[-n_episodes:] if n_episodes else self.metrics_history
        
        if not episodes:
            return {}
        
        aggregate = {
            'n_episodes': len(episodes),
            'avg_reward': np.mean([ep['total_reward'] for ep in episodes]),
            'std_reward': np.std([ep['total_reward'] for ep in episodes]),
            'avg_length': np.mean([ep['episode_length'] for ep in episodes]),
            'avg_items_collected': np.mean([ep['items_collected'] for ep in episodes]),
            'avg_items_delivered': np.mean([ep['items_delivered'] for ep in episodes]),
            'success_rate': np.mean([ep['success'] for ep in episodes]),
            'avg_collisions': np.mean([ep['collisions'] for ep in episodes]),
            'avg_efficiency': np.mean([ep['efficiency'] for ep in episodes]),
            'min_reward': np.min([ep['total_reward'] for ep in episodes]),
            'max_reward': np.max([ep['total_reward'] for ep in episodes])
        }
        
        return aggregate
    
    def compare_methods(self, baseline_metrics: Dict, llm_metrics: Dict) -> Dict[str, Any]:
        """Compare deux méthodes"""
        comparison = {
            'reward_improvement': ((llm_metrics['avg_reward'] - baseline_metrics['avg_reward']) / 
                                   abs(baseline_metrics['avg_reward']) * 100) if baseline_metrics['avg_reward'] != 0 else 0,
            'success_rate_improvement': (llm_metrics['success_rate'] - baseline_metrics['success_rate']) * 100,
            'efficiency_improvement': ((llm_metrics['avg_efficiency'] - baseline_metrics['avg_efficiency']) / 
                                      baseline_metrics['avg_efficiency'] * 100) if baseline_metrics['avg_efficiency'] != 0 else 0,
            'collision_reduction': ((baseline_metrics['avg_collisions'] - llm_metrics['avg_collisions']) / 
                                   baseline_metrics['avg_collisions'] * 100) if baseline_metrics['avg_collisions'] > 0 else 0,
            'time_reduction': ((baseline_metrics['avg_length'] - llm_metrics['avg_length']) / 
                              baseline_metrics['avg_length'] * 100) if baseline_metrics['avg_length'] > 0 else 0
        }
        
        return comparison
    
    def get_metrics_summary(self) -> str:
        """Retourne un résumé textuel des métriques"""
        agg = self.calculate_aggregate_metrics()
        
        if not agg:
            return "No metrics available"
        
        summary = f"""
📊 METRICS SUMMARY ({agg['n_episodes']} episodes)
{'='*50}
Rewards:
  - Average: {agg['avg_reward']:.2f} ± {agg['std_reward']:.2f}
  - Range: [{agg['min_reward']:.2f}, {agg['max_reward']:.2f}]

Performance:
  - Success Rate: {agg['success_rate']*100:.1f}%
  - Avg Episode Length: {agg['avg_length']:.1f} steps
  - Efficiency: {agg['avg_efficiency']:.4f} items/step

Items:
  - Avg Collected: {agg['avg_items_collected']:.1f}
  - Avg Delivered: {agg['avg_items_delivered']:.1f}

Collisions:
  - Average: {agg['avg_collisions']:.2f} per episode
{'='*50}
"""
        return summary
    
    def reset(self):
        """Reset les métriques"""
        self.metrics_history = []
