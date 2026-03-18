import numpy as np
import cv2
import math

def generate_synthetic_football_video(output_path: str, duration_sec: int = 10, fps: int = 30):
    """
    Generates a synthetic football video to test CV functions without needing a heavy real video.
    Features a green pitch, white lines, a ball, and moving colored circles (Home=Red, Away=Blue).
    """
    width, height = 1280, 720
    total_frames = duration_sec * fps
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Define entities
    class Entity:
        def __init__(self, x, y, color, size, speed_x, speed_y):
            self.x = x
            self.y = y
            self.color = color
            self.size = size
            self.sx = speed_x
            self.sy = speed_y
            
        def update(self):
            # Move
            self.x += self.sx
            self.y += self.sy
            # Bounce off walls
            if self.x < 100 or self.x > width - 100: self.sx *= -1
            if self.y < 100 or self.y > height - 100: self.sy *= -1

    # Team colors
    home_color = (40, 40, 200) # Deep Red
    away_color = (200, 40, 40) # Deep Blue
    ball_color = (255, 255, 255) # White
    
    # Create mock players
    entities = [
        Entity(400, 300, home_color, 20, 2, 1), # Home Striker
        Entity(450, 400, home_color, 20, 1.5, -0.5), # Home Mid 1
        Entity(350, 250, home_color, 20, 2.5, 1.5), # Home Mid 2
        
        Entity(800, 300, away_color, 20, -1, 0.5), # Away Defender 1
        Entity(750, 400, away_color, 20, -1.5, -1), # Away Defender 2
        
        Entity(1000, 350, (30, 200, 200), 25, 0, 0.2), # GK Yellow
    ]
    
    # Ball
    ball = Entity(500, 350, ball_color, 8, 4, 2)
    
    for f in range(total_frames):
        # 1. Draw pitch
        frame = np.full((height, width, 3), (40, 140, 40), dtype=np.uint8) # Green grass
        
        # Simulate slight camera pan (drift perspective)
        pan_offset_x = int(math.sin(f / 30.0) * 50)
        pan_offset_y = int(math.cos(f / 40.0) * 20)
        
        # 2. Draw lines
        # Outline
        cv2.rectangle(frame, (100 + pan_offset_x, 50 + pan_offset_y), (1180 + pan_offset_x, 670 + pan_offset_y), (255,255,255), 3)
        # Halfway
        cv2.line(frame, (640 + pan_offset_x, 50 + pan_offset_y), (640 + pan_offset_x, 670 + pan_offset_y), (255,255,255), 3)
        # Penalty box
        cv2.rectangle(frame, (980 + pan_offset_x, 200 + pan_offset_y), (1180 + pan_offset_x, 520 + pan_offset_y), (255,255,255), 3)
        
        # 3. Update and draw entities
        for e in entities:
            e.update()
            # Draw player block
            # Simulated upper body (jersey color)
            cv2.rectangle(frame, (int(e.x)-e.size, int(e.y)-e.size), (int(e.x)+e.size, int(e.y)), e.color, -1)
            # Simulated lower body
            cv2.rectangle(frame, (int(e.x)-e.size, int(e.y)), (int(e.x)+e.size, int(e.y)+e.size), (200, 200, 200), -1)
            
        # Draw ball
        ball.update()
        cv2.circle(frame, (int(ball.x), int(ball.y)), ball.size, ball.color, -1)
        
        out.write(frame)
        
    out.release()
    print(f"Synthetic video generated at {output_path}")

if __name__ == '__main__':
    generate_synthetic_football_video('tests/synthetic_match.mp4')
