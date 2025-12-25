import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.training.train_rl import train_baseline, train_with_llm
from src.evaluation.evaluator import Evaluator
from src.agents.rl_agent import RLAgent
from src.llm.coordinator import LLMCoordinator
from src.environment.warehouse_env import WarehouseEnv
import argparse
from dotenv import load_dotenv

def main():
    """Script principal pour lancer une expérience complète"""
    
    # Charger les variables d'environnement
    load_dotenv()
    
    parser = argparse.ArgumentParser(description='Run Smart Warehouse Experiment')
    parser.add_argument('--mode', type=str, choices=['baseline', 'llm', 'both'], 
                       default='both', help='Mode d\'expérience')
    parser.add_argument('--timesteps', type=int, default=100000, 
                       help='Nombre de timesteps pour l\'entraînement')
    parser.add_argument('--eval-episodes', type=int, default=20, 
                       help='Nombre d\'épisodes pour l\'évaluation')
    parser.add_argument('--no-train', action='store_true', 
                       help='Sauter l\'entraînement (utiliser modèles existants)')
    parser.add_argument('--render', action='store_true', 
                       help='Activer le rendu pendant l\'évaluation')
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("🚀 SMART WAREHOUSE EXPERIMENT")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Training timesteps: {args.timesteps}")
    print(f"Evaluation episodes: {args.eval_episodes}")
    print("="*60 + "\n")
    
    # Configuration environnement
    env_config = {
        'grid_size': (15, 15),
        'n_robots': 3,
        'n_items': 8,
        'n_obstacles': 12,
        'max_steps': 500
    }
    
    baseline_metrics = None
    llm_metrics = None
    
    # =========================
    # BASELINE: RL Only
    # =========================
    if args.mode in ['baseline', 'both']:
        print("\n" + "="*60)
        print("📊 EXPERIMENT 1: BASELINE (RL Only)")
        print("="*60 + "\n")
        
        if not args.no_train:
            # Entraîner
            train_baseline(
                total_timesteps=args.timesteps,
                use_curriculum=False,
                save_path="./models/baseline_rl"
            )
        
        # Évaluer
        print("\n🔍 Évaluation du modèle baseline...")
        env = WarehouseEnv(**env_config)
        agent = RLAgent(env)
        
        if os.path.exists("./models/baseline_rl.zip"):
            agent.load("./models/baseline_rl")
        else:
            print("⚠️ Aucun modèle baseline trouvé. Entraînez d'abord avec --mode baseline")
            return
        
        evaluator = Evaluator(env_config)
        baseline_metrics = evaluator.evaluate_baseline_rl(
            agent, 
            n_episodes=args.eval_episodes,
            render=args.render
        )
        
        env.close()
    
    # =========================
    # LLM + RL
    # =========================
    if args.mode in ['llm', 'both']:
        print("\n" + "="*60)
        print("📊 EXPERIMENT 2: LLM + RL")
        print("="*60 + "\n")
        
        if not args.no_train:
            # Entraîner
            api_key = os.getenv('OPENAI_API_KEY')
            train_with_llm(
                total_timesteps=args.timesteps,
                api_key=api_key,
                replan_frequency=50,
                save_path="./models/llm_rl"
            )
        
        # Évaluer
        print("\n🔍 Évaluation du modèle LLM+RL...")
        env = WarehouseEnv(**env_config)
        agent = RLAgent(env)
        
        if os.path.exists("./models/llm_rl.zip"):
            agent.load("./models/llm_rl")
        else:
            print("⚠️ Aucun modèle LLM+RL trouvé. Entraînez d'abord avec --mode llm")
            return
        
        api_key = os.getenv('OPENAI_API_KEY')
        llm_coordinator = LLMCoordinator(api_key=api_key)
        
        evaluator = Evaluator(env_config)
        llm_metrics = evaluator.evaluate_llm_rl(
            agent,
            llm_coordinator,
            n_episodes=args.eval_episodes,
            replan_frequency=50,
            render=args.render
        )
        
        env.close()
    
    # =========================
    # COMPARISON
    # =========================
    if args.mode == 'both' and baseline_metrics and llm_metrics:
        print("\n" + "="*60)
        print("📊 FINAL COMPARISON")
        print("="*60 + "\n")
        
        evaluator = Evaluator(env_config)
        comparison = evaluator.compare_approaches(baseline_metrics, llm_metrics)
        
        # Sauvegarder les résultats
        import json
        results = {
            'baseline': baseline_metrics,
            'llm_rl': llm_metrics,
            'comparison': comparison
        }
        
        os.makedirs('./results/metrics/', exist_ok=True)
        with open('./results/metrics/experiment_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print("\n💾 Résultats sauvegardés dans ./results/metrics/experiment_results.json")
    
    print("\n" + "="*60)
    print("✅ EXPERIMENT COMPLETED!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
