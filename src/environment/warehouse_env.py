import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import List, Tuple, Dict, Any
from .grid_world import GridWorld
from .entities import Robot, Item, Obstacle, DropZone, Position

class WarehouseEnv(gym.Env):
    """Environnement Gymnasium pour le Smart Warehouse"""
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    def __init__(self, 
                 grid_size: Tuple[int, int] = (15, 15),
                 n_robots: int = 3,
                 n_items: int = 5,
                 n_obstacles: int = 10,
                 max_steps: int = 500,
                 render_mode: str = None):
        
        super().__init__()
        
        self.grid_size = grid_size
        self.n_robots = n_robots
        self.n_items = n_items
        self.n_obstacles = n_obstacles
        self.max_steps = max_steps
        self.render_mode = render_mode
        
        # Environnement
        self.grid_world = GridWorld(grid_size[0], grid_size[1])
        
        # Spaces
        # Observation: [robot_positions (n_robots*2), item_positions (n_items*2), carrying_flags (n_robots)]
        obs_size = n_robots * 2 + n_items * 2 + n_robots
        self.observation_space = spaces.Box(
            low=0, 
            high=max(grid_size), 
            shape=(obs_size,), 
            dtype=np.float32
        )
        
        # Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=PICKUP, 5=DROP
        self.action_space = spaces.MultiDiscrete([6] * n_robots)
        
        # État
        self.current_step = 0
        self.total_reward = 0
        
    def reset(self, seed=None, options=None):
        """Reset l'environnement"""
        super().reset(seed=seed)
        
        self.grid_world.reset()
        self.current_step = 0
        self.total_reward = 0
        
        # Placer drop zone (coin en bas à droite)
        drop_zone_pos = Position(self.grid_size[0] - 2, self.grid_size[1] - 2)
        self.grid_world.add_drop_zone(DropZone(drop_zone_pos))
        
        # Placer obstacles
        for _ in range(self.n_obstacles):
            while True:
                x = self.np_random.integers(2, self.grid_size[0] - 2)
                y = self.np_random.integers(2, self.grid_size[1] - 2)
                pos = Position(x, y)
                if self.grid_world.is_empty(pos):
                    self.grid_world.add_obstacle(Obstacle(pos))
                    break
        
        # Placer items
        for i in range(self.n_items):
            while True:
                x = self.np_random.integers(0, self.grid_size[0])
                y = self.np_random.integers(0, self.grid_size[1])
                pos = Position(x, y)
                if self.grid_world.is_empty(pos):
                    self.grid_world.add_item(Item(i, pos))
                    break
        
        # Placer robots
        for i in range(self.n_robots):
            while True:
                x = self.np_random.integers(0, self.grid_size[0])
                y = self.np_random.integers(0, self.grid_size[1])
                pos = Position(x, y)
                if self.grid_world.is_empty(pos):
                    self.grid_world.add_robot(Robot(i, pos))
                    break
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, actions):
        """Exécute une action pour chaque robot"""
        self.current_step += 1
        
        reward = 0
        terminated = False
        truncated = False
        
        # Step penalty
        reward -= 1
        
        # Exécuter actions pour chaque robot
        for robot_idx, action in enumerate(actions):
            robot = self.grid_world.robots[robot_idx]
            
            # Actions de mouvement
            if action == 0:  # UP
                new_pos = Position(robot.position.x, robot.position.y - 1)
                if self.grid_world.move_robot(robot, new_pos):
                    reward += 0
                else:
                    reward -= 5  # Collision
            
            elif action == 1:  # DOWN
                new_pos = Position(robot.position.x, robot.position.y + 1)
                if self.grid_world.move_robot(robot, new_pos):
                    reward += 0
                else:
                    reward -= 5
            
            elif action == 2:  # LEFT
                new_pos = Position(robot.position.x - 1, robot.position.y)
                if self.grid_world.move_robot(robot, new_pos):
                    reward += 0
                else:
                    reward -= 5
            
            elif action == 3:  # RIGHT
                new_pos = Position(robot.position.x + 1, robot.position.y)
                if self.grid_world.move_robot(robot, new_pos):
                    reward += 0
                else:
                    reward -= 5
            
            elif action == 4:  # PICKUP
                if not robot.carrying_item:
                    # Chercher item à cette position
                    for item in self.grid_world.items:
                        if item.position == robot.position and not item.collected:
                            robot.pickup_item()
                            item.collected = True
                            reward += 100
                            break
            
            elif action == 5:  # DROP
                if robot.carrying_item:
                    # Vérifier si dans drop zone
                    for drop_zone in self.grid_world.drop_zones:
                        if robot.position == drop_zone.position:
                            robot.drop_item()
                            drop_zone.items_delivered += 1
                            reward += 200
                            break
        
        # Vérifier si tous les items sont livrés
        all_delivered = all(dz.items_delivered >= self.n_items for dz in self.grid_world.drop_zones)
        if all_delivered:
            terminated = True
            reward += 500
        
        # Max steps
        if self.current_step >= self.max_steps:
            truncated = True
        
        self.total_reward += reward
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Construit l'observation"""
        obs = []
        
        # Positions des robots
        for robot in self.grid_world.robots:
            obs.extend([robot.position.x, robot.position.y])
        
        # Positions des items
        for item in self.grid_world.items:
            if not item.collected:
                obs.extend([item.position.x, item.position.y])
            else:
                obs.extend([-1, -1])  # Item collecté
        
        # Flags carrying
        for robot in self.grid_world.robots:
            obs.append(1 if robot.carrying_item else 0)
        
        return np.array(obs, dtype=np.float32)
    
    def _get_info(self) -> Dict[str, Any]:
        """Info supplémentaire"""
        items_collected = sum(1 for item in self.grid_world.items if item.collected)
        items_delivered = sum(dz.items_delivered for dz in self.grid_world.drop_zones)
        
        return {
            'step': self.current_step,
            'total_reward': self.total_reward,
            'items_collected': items_collected,
            'items_delivered': items_delivered
        }
    
    def render(self):
        """Affichage simple en console"""
        if self.render_mode == 'human':
            print(f"\n=== Step {self.current_step} ===")
            print(f"Reward: {self.total_reward}")
            
            # Afficher la grille
            grid = self.grid_world.get_state_representation()
            for y in range(self.grid_size[1]):
                row = ""
                for x in range(self.grid_size[0]):
                    cell = grid[y, x]
                    if cell == 0:
                        row += ". "
                    elif cell == 1:
                        row += "R "
                    elif cell == 2:
                        row += "I "
                    elif cell == 3:
                        row += "# "
                    elif cell == 4:
                        row += "D "
                print(row)
            print()
    
    def close(self):
        """Fermer l'environnement"""
        pass
