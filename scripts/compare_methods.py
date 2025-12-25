import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.evaluation.evaluator import Evaluator
from src.evaluation.visualizer import ResultsVisualizer
from src.agents.rl_agent import RLAgent
from src.llm.coordinator import LLMCoordinator
from src.environment.warehouse_env import WarehouseEnv
from dotenv import load_dotenv
import json

def main():
    """Compare les différentes approches et génère les graphiques"""
    
    print("\n" + "="*60)
    print("📊 COMPARISON: Baseline vs LLM+RL")
    print("="*60 + "\n")
    
    load_dotenv()
    
    # Configuration
    env_config = {
        'grid_size': (15, 15),
        'n_robots': 3,
        'n_items': 8,
        'n_obstacles': 12,
        'max_steps': 500
    }
    
    n_episodes = 20
    
    # =========================
    # BASELINE
    # =========================
    print("🔍 Évaluation Baseline (RL Only)...")
    env_baseline = WarehouseEnv(**env_config)
    agent_baseline = RLAgent(env_baseline)
    
    if not os.path.exists("./models/baseline_rl.zip"):
        print("❌ Modèle baseline non trouvé! Entraînez d'abord avec:")
        print("   python scripts/run_experiment.py --mode baseline")
        return
    
    agent_baseline.load("./models/baseline_rl")
    
    evaluator = Evaluator(env_config)
    baseline_metrics = evaluator.evaluate_baseline_rl(agent_baseline, n_episodes=n_episodes)
    env_baseline.close()
    
    # =========================
    # LLM + RL
    # =========================
    print("\n🔍 Évaluation LLM+RL...")
    env_llm = WarehouseEnv(**env_config)
    agent_llm = RLAgent(env_llm)
    
    if not os.path.exists("./models/llm_rl.zip"):
        print("❌ Modèle LLM+RL non trouvé! Entraînez d'abord avec:")
        print("   python scripts/run_experiment.py --mode llm")
        return
    
    agent_llm.load("./models/llm_rl")
    
    api_key = os.getenv('OPENAI_API_KEY')
    llm_coordinator = LLMCoordinator(api_key=api_key)
    
    llm_metrics = evaluator.evaluate_llm_rl(
        agent_llm,
        llm_coordinator,
        n_episodes=n_episodes,
        replan_frequency=50
    )
    env_llm.close()
    
    # =========================
    # COMPARISON
    # =========================
    print("\n📊 Génération de la comparaison...")
    comparison = evaluator.compare_approaches(baseline_metrics, llm_metrics)
    
    # =========================
    # VISUALIZATIONS
    # =========================
    print("\n🎨 Génération des graphiques...")
    visualizer = ResultsVisualizer(save_dir='./results/figures/')
    visualizer.generate_all_plots(baseline_metrics, llm_metrics, comparison)
    
    # =========================
    # SAVE RESULTS
    # =========================
    results = {
        'baseline': baseline_metrics,
        'llm_rl': llm_metrics,
        'comparison': comparison
    }
    
    os.makedirs('./results/metrics/', exist_ok=True)
    with open('./results/metrics/comparison_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n💾 Résultats sauvegardés dans:")
    print("   - ./results/metrics/comparison_results.json")
    print("   - ./results/figures/")
    
    # =========================
    # SUMMARY
    # =========================
    print("\n" + "="*60)
    print("📊 FINAL SUMMARY")
    print("="*60)
    print(f"\n🎯 Baseline (RL Only):")
    print(f"   - Avg Reward: {baseline_metrics['avg_reward']:.2f}")
    print(f"   - Success Rate: {baseline_metrics['success_rate']*100:.1f}%")
    print(f"   - Avg Steps: {baseline_metrics['avg_length']:.1f}")
    
    print(f"\n🤖 LLM + RL:")
    print(f"   - Avg Reward: {llm_metrics['avg_reward']:.2f}")
    print(f"   - Success Rate: {llm_metrics['success_rate']*100:.1f}%")
    print(f"   - Avg Steps: {llm_metrics['avg_length']:.1f}")
    
    print(f"\n📈 Improvements:")
    print(f"   - Reward: {comparison['reward_improvement']:+.1f}%")
    print(f"   - Success Rate: {comparison['success_rate_improvement']:+.1f}%")
    print(f"   - Efficiency: {comparison['efficiency_improvement']:+.1f}%")
    print(f"   - Time: {comparison['time_reduction']:+.1f}%")
    
    print("\n" + "="*60)
    print("✅ COMPARISON COMPLETED!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
