import numpy as np
from typing import List, Tuple
from .entities import Robot, Item, Obstacle, DropZone, Position, EntityType

class GridWorld:
    """Grille du warehouse"""
    
    def __init__(self, width: int = 15, height: int = 15):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=int)
        
        self.robots: List[Robot] = []
        self.items: List[Item] = []
        self.obstacles: List[Obstacle] = []
        self.drop_zones: List[DropZone] = []
    
    def add_robot(self, robot: Robot):
        """Ajoute un robot"""
        if self.is_valid_position(robot.position) and self.is_empty(robot.position):
            self.robots.append(robot)
            self.grid[robot.position.y, robot.position.x] = EntityType.ROBOT
            return True
        return False
    
    def add_item(self, item: Item):
        """Ajoute un item"""
        if self.is_valid_position(item.position) and self.is_empty(item.position):
            self.items.append(item)
            self.grid[item.position.y, item.position.x] = EntityType.ITEM
            return True
        return False
    
    def add_obstacle(self, obstacle: Obstacle):
        """Ajoute un obstacle"""
        if self.is_valid_position(obstacle.position) and self.is_empty(obstacle.position):
            self.obstacles.append(obstacle)
            self.grid[obstacle.position.y, obstacle.position.x] = EntityType.OBSTACLE
            return True
        return False
    
    def add_drop_zone(self, drop_zone: DropZone):
        """Ajoute une drop zone"""
        if self.is_valid_position(drop_zone.position):
            self.drop_zones.append(drop_zone)
            self.grid[drop_zone.position.y, drop_zone.position.x] = EntityType.DROP_ZONE
            return True
        return False
    
    def is_valid_position(self, pos: Position) -> bool:
        """Vérifie si la position est dans la grille"""
        return 0 <= pos.x < self.width and 0 <= pos.y < self.height
    
    def is_empty(self, pos: Position) -> bool:
        """Vérifie si la position est vide"""
        return self.grid[pos.y, pos.x] == EntityType.EMPTY
    
    def is_obstacle(self, pos: Position) -> bool:
        """Vérifie si c'est un obstacle"""
        return self.grid[pos.y, pos.x] == EntityType.OBSTACLE
    
    def get_entity_at(self, pos: Position) -> int:
        """Retourne le type d'entité à cette position"""
        if not self.is_valid_position(pos):
            return -1
        return self.grid[pos.y, pos.x]
    
    def move_robot(self, robot: Robot, new_pos: Position) -> bool:
        """Déplace un robot"""
        if not self.is_valid_position(new_pos):
            return False
        
        # Vérifie collision avec obstacle
        if self.is_obstacle(new_pos):
            return False
        
        # Vérifie collision avec autre robot
        for other_robot in self.robots:
            if other_robot.id != robot.id and other_robot.position == new_pos:
                return False
        
        # Déplace le robot
        old_pos = robot.position
        self.grid[old_pos.y, old_pos.x] = EntityType.EMPTY
        robot.position = new_pos
        self.grid[new_pos.y, new_pos.x] = EntityType.ROBOT
        
        return True
    
    def get_state_representation(self) -> np.ndarray:
        """Retourne une représentation de l'état"""
        return self.grid.copy()
    
    def reset(self):
        """Reset la grille"""
        self.grid = np.zeros((self.height, self.width), dtype=int)
        self.robots.clear()
        self.items.clear()
        self.obstacles.clear()
        self.drop_zones.clear()
