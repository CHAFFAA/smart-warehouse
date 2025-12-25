from src.environment.warehouse_env import WarehouseEnv
import numpy as np

def test_environment():
    """Test basique de l'environnement"""
    print("🚀 Test de l'environnement Warehouse...")
    
    # Créer l'environnement
    env = WarehouseEnv(
        grid_size=(10, 10),
        n_robots=2,
        n_items=3,
        n_obstacles=5,
        max_steps=100,
        render_mode='human'
    )
    
    # Reset
    obs, info = env.reset(seed=42)
    print(f"✅ Environnement créé!")
    print(f"   Observation shape: {obs.shape}")
    print(f"   Info: {info}")
    
    # Render initial
    env.render()
    
    # Test quelques steps avec actions aléatoires
    print("\n🎮 Test avec actions aléatoires...")
    for step in range(10):
        # Actions aléatoires pour chaque robot
        actions = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(actions)
        
        print(f"Step {step+1}: Reward={reward:.1f}, Items collected={info['items_collected']}")
        
        if terminated or truncated:
            print("Episode terminé!")
            break
    
    env.render()
    print("\n✅ Test réussi! L'environnement fonctionne parfaitement!")
    env.close()

if __name__ == "__main__":
    test_environment()
