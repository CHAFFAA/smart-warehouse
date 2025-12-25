import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.environment.warehouse_env import WarehouseEnv
from src.agents.rl_agent import RLAgent
from src.llm.coordinator import LLMCoordinator
from src.communication.coordinator_agent_comm import CoordinatorAgentCommunication
from src.training.curriculum import CurriculumScheduler
import numpy as np
from tqdm import tqdm

def train_baseline(total_timesteps: int = 100000, 
                   use_curriculum: bool = True,
                   save_path: str = "./models/baseline_rl"):
    """
    Entraîne un agent RL seul (baseline 1)
    Sans coordination LLM
    """
    print("=" * 60)
    print("🎯 TRAINING BASELINE: RL Only (No LLM)")
    print("=" * 60)
    
    if use_curriculum:
        scheduler = CurriculumScheduler()
        config = scheduler.get_current_config()
    else:
        config = {
            'grid_size': (15, 15),
            'n_robots': 3,
            'n_items': 8,
            'n_obstacles': 12,
            'max_steps': 500
        }
    
    # Créer environnement
    env = WarehouseEnv(
        grid_size=config['grid_size'],
        n_robots=config['n_robots'],
        n_items=config['n_items'],
        n_obstacles=config['n_obstacles'],
        max_steps=config['max_steps']
    )
    
    # Créer agent RL
    agent = RLAgent(env)
    
    # Entraînement
    print(f"\n📚 Configuration: {config}")
    agent.train(total_timesteps=total_timesteps)
    
    # Sauvegarder
    agent.save(save_path)
    
    # Évaluation
    print("\n📊 Évaluation finale...")
    evaluate_agent(agent, env, n_episodes=10)
    
    env.close()
    print("\n✅ Training terminé!")

def train_with_llm(total_timesteps: int = 100000,
                   api_key: str = None,
                   replan_frequency: int = 50,
                   save_path: str = "./models/llm_rl"):
    """
    Entraîne avec coordination LLM (notre approche)
    """
    print("=" * 60)
    print("🤖 TRAINING WITH LLM: LLM + RL Coordination")
    print("=" * 60)
    
    # Configuration
    config = {
        'grid_size': (15, 15),
        'n_robots': 3,
        'n_items': 8,
        'n_obstacles': 12,
        'max_steps': 500
    }
    
    # Créer environnement
    env = WarehouseEnv(**config)
    
    # Créer agent RL
    agent = RLAgent(env)
    
    # Créer coordinateur LLM
    llm_coordinator = LLMCoordinator(api_key=api_key)
    
    # Communication
    comm = CoordinatorAgentCommunication()
    
    print(f"\n📚 Configuration: {config}")
    print(f"🔄 Replan frequency: every {replan_frequency} steps")
    
    # Training loop manuel avec coordination LLM
    n_episodes = total_timesteps // config['max_steps']
    
    for episode in tqdm(range(n_episodes), desc="Episodes"):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        step = 0
        
        while not done and step < config['max_steps']:
            # Coordination LLM si nécessaire
            if step % replan_frequency == 0 and llm_coordinator.enabled:
                state_info = extract_state_info(env)
                llm_plan = llm_coordinator.plan_tasks(state_info)
                tasks = comm.send_tasks(llm_plan)
            
            # Agent RL exécute
            action = agent.predict(obs, deterministic=False)
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            done = terminated or truncated
            step += 1
        
        if episode % 10 == 0:
            print(f"\nEpisode {episode}: Reward={episode_reward:.1f}, Steps={step}, Items delivered={info['items_delivered']}")
    
    # Sauvegarder
    agent.save(save_path)
    
    # Évaluation
    print("\n📊 Évaluation finale...")
    evaluate_agent_with_llm(agent, env, llm_coordinator, comm, n_episodes=10)
    
    env.close()
    print("\n✅ Training terminé!")

def extract_state_info(env) -> dict:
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
    
    # Robots
    for robot in env.grid_world.robots:
        state_info['robots'].append({
            'x': robot.position.x,
            'y': robot.position.y,
            'carrying': robot.carrying_item
        })
    
    # Items
    for item in env.grid_world.items:
        state_info['items'].append({
            'x': item.position.x,
            'y': item.position.y,
            'collected': item.collected
        })
        if item.collected:
            state_info['items_collected'] += 1
    
    # Drop zone
    if env.grid_world.drop_zones:
        dz = env.grid_world.drop_zones[0]
        state_info['drop_zone'] = {'x': dz.position.x, 'y': dz.position.y}
        state_info['items_delivered'] = dz.items_delivered
    
    # Obstacles
    for obs in env.grid_world.obstacles:
        state_info['obstacles'].append({'x': obs.position.x, 'y': obs.position.y})
    
    return state_info

def evaluate_agent(agent, env, n_episodes: int = 10):
    """Évalue un agent RL"""
    rewards = []
    success_count = 0
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        
        while not done:
            action = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
        
        rewards.append(episode_reward)
        if info['items_delivered'] >= env.n_items:
            success_count += 1
    
    print(f"📈 Avg Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"🎯 Success Rate: {success_count}/{n_episodes} ({success_count/n_episodes*100:.1f}%)")

def evaluate_agent_with_llm(agent, env, llm_coordinator, comm, n_episodes: int = 10):
    """Évalue un agent avec LLM"""
    rewards = []
    success_count = 0
    
    for ep in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        done = False
        step = 0
        
        while not done:
            if step % 50 == 0:
                state_info = extract_state_info(env)
                llm_plan = llm_coordinator.plan_tasks(state_info)
                comm.send_tasks(llm_plan)
            
            action = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            done = terminated or truncated
            step += 1
        
        rewards.append(episode_reward)
        if info['items_delivered'] >= env.n_items:
            success_count += 1
    
    print(f"📈 Avg Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
    print(f"🎯 Success Rate: {success_count}/{n_episodes} ({success_count/n_episodes*100:.1f}%)")

if __name__ == "__main__":
    # Test baseline
    train_baseline(total_timesteps=20000, use_curriculum=False)  # 20k au lieu de 50k
