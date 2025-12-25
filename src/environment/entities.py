import numpy as np
from enum import IntEnum

class EntityType(IntEnum):
    """Types d'entités dans l'environnement"""
    EMPTY = 0
    ROBOT = 1
    ITEM = 2
    OBSTACLE = 3
    DROP_ZONE = 4

class Position:
    """Position 2D dans la grille"""
    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
    
    def __hash__(self):
        return hash((self.x, self.y))
    
    def to_tuple(self):
        return (self.x, self.y)
    
    def distance_to(self, other):
        """Distance Manhattan"""
        return abs(self.x - other.x) + abs(self.y - other.y)

class Robot:
    """Robot agent"""
    def __init__(self, robot_id: int, position: Position):
        self.id = robot_id
        self.position = position
        self.carrying_item = False
        self.current_task = None
    
    def move(self, dx: int, dy: int):
        """Déplace le robot"""
        self.position.x += dx
        self.position.y += dy
    
    def pickup_item(self):
        """Ramasse un item"""
        self.carrying_item = True
    
    def drop_item(self):
        """Dépose un item"""
        self.carrying_item = False

class Item:
    """Item à collecter"""
    def __init__(self, item_id: int, position: Position):
        self.id = item_id
        self.position = position
        self.collected = False
        self.delivered = False

class Obstacle:
    """Obstacle statique"""
    def __init__(self, position: Position):
        self.position = position

class DropZone:
    """Zone de dépôt"""
    def __init__(self, position: Position):
        self.position = position
        self.items_delivered = 0
