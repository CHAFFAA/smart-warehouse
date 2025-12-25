import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.environment.warehouse_env import WarehouseEnv
from src.agents.rl_agent import RLAgent
from src.llm.coordinator import LLMCoordinator
from src.communication.coordinator_agent_comm import CoordinatorAgentCommunication
from .metrics import MetricsCalculator
import numpy as np
from typing import Dict, Any, Tuple

class Evaluator:
    """Évalue et compare les différentes approches"""
    
    def __init__(self, env_config: Dict[str, Any] = None):
        self.env_config = env_config or {
            'grid_size': (15, 15),
            'n_robots': 3,
            'n_items': 8,
            'n_obstacles': 12,
            'max_steps': 500
        }
        
        self.metrics_calculator = MetricsCalculator()
    
    def evaluate_baseline_rl(self, 
                             agent: RLAgent, 
                             n_episodes: int = 20,
                             render: bool = False) -> Dict[str, Any]:
        """Évalue l'approche baseline (RL seul)"""
        print("\n🎯 Evaluating BASELINE: RL Only")
        print("="*50)
        
        env = WarehouseEnv(**self.env_config, render_mode='human' if render else None)
        self.metrics_calculator.reset()
        
        for episode in range(n_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0
            collisions = 0
            done = False
            
            while not done:
                action = agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                steps += 1
                done = terminated or truncated
                
                if render:
                    env.render()
            
            # Calculer métriques épisode
            episode_data = {
                'total_reward': episode_reward,
                'steps': steps,
                'items_collected': info['items_collected'],
                'items_delivered': info['items_delivered'],
                'total_items': env.n_items,
                'collisions': collisions
            }
            
            metrics = self.metrics_calculator.calculate_episode_metrics(episode_data)
            
            if episode % 5 == 0:
                print(f"Episode {episode}: Reward={episode_reward:.1f}, Steps={steps}, Delivered={info['items_delivered']}/{env.n_items}")
        
        env.close()
        
        # Métriques agrégées
        aggregate_metrics = self.metrics_calculator.calculate_aggregate_metrics()
        print("\n" + self.metrics_calculator.get_metrics_summary())
        
        return aggregate_metrics
    
    def evaluate_llm_rl(self,
                        agent: RLAgent,
                        llm_coordinator: LLMCoordinator,
                        n_episodes: int = 20,
                        replan_frequency: int = 50,
                        render: bool = False) -> Dict[str, Any]:
        """Évalue l'approche LLM + RL"""
        print("\n🤖 Evaluating LLM + RL")
        print("="*50)
        
        env = WarehouseEnv(**self.env_config, render_mode='human' if render else None)
        comm = CoordinatorAgentCommunication()
        self.metrics_calculator.reset()
        
        for episode in range(n_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0
            collisions = 0
            done = False
            
            while not done:
                # Replan avec LLM si nécessaire
                if steps % replan_frequency == 0 and llm_coordinator.enabled:
                    state_info = self._extract_state_info(env)
                    llm_plan = llm_coordinator.plan_tasks(state_info)
                    comm.send_tasks(llm_plan)
                
                # Agent RL exécute
                action = agent.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                steps += 1
                done = terminated or truncated
                
                if render:
                    env.render()
            
            # Calculer métriques épisode
            episode_data = {
                'total_reward': episode_reward,
                'steps': steps,
                'items_collected': info['items_collected'],
                'items_delivered': info['items_delivered'],
                'total_items': env.n_items,
                'collisions': collisions
            }
            
            metrics = self.metrics_calculator.calculate_episode_metrics(episode_data)
            
            if episode % 5 == 0:
                print(f"Episode {episode}: Reward={episode_reward:.1f}, Steps={steps}, Delivered={info['items_delivered']}/{env.n_items}")
        
        env.close()
        
        # Métriques agrégées
        aggregate_metrics = self.metrics_calculator.calculate_aggregate_metrics()
        print("\n" + self.metrics_calculator.get_metrics_summary())
        
        return aggregate_metrics
    
    def compare_approaches(self,
                          baseline_metrics: Dict[str, Any],
                          llm_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Compare les deux approches"""
        print("\n📊 COMPARISON: Baseline vs LLM+RL")
        print("="*50)
        
        comparison = self.metrics_calculator.compare_methods(baseline_metrics, llm_metrics)
        
        print(f"\n🎯 Reward Improvement: {comparison['reward_improvement']:+.1f}%")
        print(f"✅ Success Rate Improvement: {comparison['success_rate_improvement']:+.1f}%")
        print(f"⚡ Efficiency Improvement: {comparison['efficiency_improvement']:+.1f}%")
        print(f"💥 Collision Reduction: {comparison['collision_reduction']:+.1f}%")
        print(f"⏱️ Time Reduction: {comparison['time_reduction']:+.1f}%")
        
        return comparison
    
    def _extract_state_info(self, env) -> Dict[str, Any]:
        """Extrait l'info d'état pour le LLM"""
        state_info = {
            'step': env.current_step,
            'robots': [],
            'items': [],
            'obstacles': [],
            'drop_zone': {},
            'items_collected': 0,
            'items_delivered': 0,
            'total_items': env.n_items
        }
        
        for robot in env.grid_world.robots:
            state_info['robots'].append({
                'x': robot.position.x,
                'y': robot.position.y,
                'carrying': robot.carrying_item
            })
        
        for item in env.grid_world.items:
            state_info['items'].append({
                'x': item.position.x,
                'y': item.position.y,
                'collected': item.collected
            })
            if item.collected:
                state_info['items_collected'] += 1
        
        if env.grid_world.drop_zones:
            dz = env.grid_world.drop_zones[0]
            state_info['drop_zone'] = {'x': dz.position.x, 'y': dz.position.y}
            state_info['items_delivered'] = dz.items_delivered
        
        for obs in env.grid_world.obstacles:
            state_info['obstacles'].append({'x': obs.position.x, 'y': obs.position.y})
        
        return state_info
