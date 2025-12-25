import pygame
import numpy as np
from typing import Tuple
from .grid_world import GridWorld
from .entities import EntityType

class Renderer:
    """Visualisation Pygame du warehouse"""
    
    def __init__(self, grid_size: Tuple[int, int], cell_size: int = 40):
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.width = grid_size[0] * cell_size
        self.height = grid_size[1] * cell_size
        
        # Couleurs
        self.COLORS = {
            'background': (240, 240, 240),
            'grid': (200, 200, 200),
            'robot': (52, 152, 219),
            'item': (241, 196, 15),
            'obstacle': (52, 73, 94),
            'drop_zone': (155, 89, 182),
            'empty': (255, 255, 255)
        }
        
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Smart Warehouse")
        self.clock = pygame.time.Clock()
    
    def render(self, grid_world: GridWorld):
        """Dessine l'environnement"""
        self.screen.fill(self.COLORS['background'])
        
        # Dessiner la grille
        grid = grid_world.get_state_representation()
        
        for y in range(self.grid_size[1]):
            for x in range(self.grid_size[0]):
                rect = pygame.Rect(
                    x * self.cell_size,
                    y * self.cell_size,
                    self.cell_size,
                    self.cell_size
                )
                
                cell_type = grid[y, x]
                
                if cell_type == EntityType.EMPTY:
                    color = self.COLORS['empty']
                elif cell_type == EntityType.ROBOT:
                    color = self.COLORS['robot']
                elif cell_type == EntityType.ITEM:
                    color = self.COLORS['item']
                elif cell_type == EntityType.OBSTACLE:
                    color = self.COLORS['obstacle']
                elif cell_type == EntityType.DROP_ZONE:
                    color = self.COLORS['drop_zone']
                else:
                    color = self.COLORS['empty']
                
                pygame.draw.rect(self.screen, color, rect)
                pygame.draw.rect(self.screen, self.COLORS['grid'], rect, 1)
        
        # Dessiner les robots avec leur ID
        font = pygame.font.Font(None, 24)
        for robot in grid_world.robots:
            x = robot.position.x * self.cell_size + self.cell_size // 2
            y = robot.position.y * self.cell_size + self.cell_size // 2
            
            # Numéro du robot
            text = font.render(str(robot.id), True, (255, 255, 255))
            text_rect = text.get_rect(center=(x, y))
            self.screen.blit(text, text_rect)
            
            # Indicateur si porte un item
            if robot.carrying_item:
                pygame.draw.circle(self.screen, self.COLORS['item'], (x, y - 10), 5)
        
        pygame.display.flip()
        self.clock.tick(10)
    
    def close(self):
        """Ferme la fenêtre"""
        pygame.quit()
