import pygame
import sys
from pygame._sdl2.video import Window, Texture, Renderer
import numpy as np

# Colors
WHITE = (255, 255, 255)
BG_COLOUR = (30, 30, 40)

# Change from (R, G, B) to (R, G, B, A)
COLOUR_BG = (30, 30, 40, 255)            # Added 255
COLOUR_TEXT = (240, 240, 240, 255)        # Added 255
COLOUR_PRIMARY = (0, 150, 255, 255)       # Added 255
COLOUR_PRIMARY_HOVER = (50, 180, 255, 255) # Added 255
COLOUR_MUTED = (100, 100, 120, 255)       # Added 255

class Button:
    def __init__(self, text, init_pos, init_size, normal_color, hover_color, callback, callback_args=()):
        self.text = text
        self.normal_color = normal_color
        self.hover_color = hover_color
        self.callback = callback
        self.callback_args = callback_args

        self.rect = pygame.Rect(*init_pos, *init_size)
        
        # Set up text font
        self.font = pygame.font.SysFont("Monospace", 20)
        self.text_surface = self.font.render(self.text, True, WHITE)
        self.text_rect = self.text_surface.get_rect(center=self.rect.center)
        
        self.is_hovered = False

    def set_pos(self, pos):
        self.rect = pygame.Rect(pos[0], pos[1], self.rect.size[0], self.rect.size[0])

        self.text_rect = self.text_surface.get_rect(center=self.rect.center)

    def set_size(self, size):
        self.rect = pygame.Rect(self.rect.topleft[0], self.rect.topleft[1], size[0], size[1])

        self.font = pygame.font.SysFont("Monospace", size[0])

    def draw(self, renderer):
        # Change color dynamically based on hover state
        if self.is_hovered:
            colour = self.hover_color
        else:
            colour = self.normal_color

        btn_surface = pygame.Surface((self.rect.width, self.rect.height), pygame.SRCALPHA)

        # Draw the background rectangle using local coordinates (0, 0)
        local_rect = pygame.Rect(0, 0, self.rect.width, self.rect.height)
        pygame.draw.rect(btn_surface, colour, local_rect, border_radius=8)

        # Center the text surface inside the local button space and blit it
        local_text_rect = self.text_surface.get_rect(center=local_rect.center)
        btn_surface.blit(self.text_surface, local_text_rect)

        # Convert the surface into a texture
        texture = Texture.from_surface(renderer, btn_surface)
        
        # Draw the final texture to the screen
        renderer.blit(texture, self.rect)


    def handle_event(self, event):
        # 1. Update hover state based on mouse movement
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
            
        # 2. Check for click execution
        if self.callback is not None:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.rect.collidepoint(event.pos):
                    self.callback(*self.callback_args)  # Execute the button action

class Slider:
    def __init__(self, x, y, width, min_val, max_val, initial_val, text, callback, callback_args=()):
        self.min_val = min_val
        self.max_val = max_val
        self.value = initial_val
        self.text = text

        self.callback = callback
        self.callback_args = callback_args

        self.rect = pygame.Rect(x, y, width, 8)
        
        # Handle parameters
        self.slider_width = 12
        self.slider_height = 16

        # Set up text font
        self.font = pygame.font.SysFont("Monospace", 20)
        self.text_surface = self.font.render(self.text, True, WHITE)
        self.text_rect = self.text_surface.get_rect(center=self.rect.center)

        self.is_dragging = False
        self.update_slider_pos()

    def update_slider_loc(self, x, y):
        width = self.rect.width

        self.rect = pygame.Rect(x, y, width, 8)
        
        self.update_slider_pos()

    def update_slider_pos(self):
        # Maps the mathematical value smoothly to physical X pixel coordinate spans
        val_range = self.max_val - self.min_val

        # Error catching if the range is less than 0
        if val_range > 0:
            # Calculates the current value as a percent between min and max 
            percentage = (self.value - self.min_val) / val_range
        else:
            percentage = 0
        
        # Calculate center X of handle box using the percentage
        self.handle_center_x = self.rect.x + int(percentage * self.rect.width)
        
        # Generate the safe hit box bounding structure for rendering
        self.slider_collider_rect = pygame.Rect(
            self.handle_center_x - (self.slider_width // 2),
            self.rect.y + (self.rect.height // 2) - (self.slider_height // 2),
            self.slider_width,
            self.slider_height
        )

    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                mouse_pos = pygame.mouse.get_pos()
                # Check target profiles against bar matrix bounding rules or handle profile bounds
                if self.slider_collider_rect.collidepoint(mouse_pos) or self.rect.collidepoint(mouse_pos):
                    self.is_dragging = True
                    self.update_value_from_mouse(mouse_pos[0])
                    return True
                    
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.is_dragging = False
                
        elif event.type == pygame.MOUSEMOTION:
            if self.is_dragging:
                self.update_value_from_mouse(event.pos[0])
                return True
        return False

    def update_value_from_mouse(self, mouse_x):
        # Bounds the mouse's x position between the left and right of the rect
        constrained_x = max(self.rect.x, min(mouse_x, self.rect.x + self.rect.width))

        # Calculate center X of handle box using the percentage
        # Calculates the current value as a percent between the left and right of the rectangle
        percentage = (constrained_x - self.rect.x) / self.rect.width

        # Computes the raw value of the slider based on the percentage, the range, and the minimum value
        raw_val = self.min_val + percentage * (self.max_val - self.min_val)

        # Update the raw value
        self.value = int(round(raw_val))

        # Notify the callback of the change
        self.callback((self.value, self.callback_args))

        # Update the slider position
        self.update_slider_pos()

    def draw(self, renderer):
        # Draw the track bar for the slider in the COLOR_MUTED colour
        renderer.draw_color = COLOUR_MUTED
        renderer.fill_rect(self.rect)
        
        # Draws the fill line for the slider from the left of the track bar up to the slider itself
        fill_width = self.handle_center_x - self.rect.x
        # As long as the slider is right of the left of the track bar
        if fill_width > 0:
            # Draw a rectangle from the left of the track bar to the center of the slider
            fill_rect = pygame.Rect(self.rect.x, self.rect.y, fill_width, self.rect.height)

            # Uses the primary colour of the slider
            renderer.draw_color = COLOUR_PRIMARY

            # Draws the fill bar
            renderer.fill_rect(fill_rect)
            
        # Draw the slider itself
        # First, get the current mouse position
        mouse_pos = pygame.mouse.get_pos()
        # Then, if the cursor is colliding with the slider and the mouse is pressed
        if self.slider_collider_rect.collidepoint(mouse_pos) or self.is_dragging:
            # Colour using the primary hover colour
            renderer.draw_color = COLOUR_PRIMARY_HOVER
        else:
            # Otherwise, draw using the primary colour
            renderer.draw_color = COLOUR_PRIMARY
        # Draw the collider using the renderer (colour already set)
        renderer.fill_rect(self.slider_collider_rect)

        # Draws the text of the slider
        text_texture = Texture.from_surface(renderer, self.text_surface)
        self.text_rect.center = (
            self.rect.center[0], 
            self.rect.center[1] - self.slider_height - 5
        )
        self.text_rect.center = tuple(self.text_rect.center)

        text_texture.draw(dstrect=self.text_rect)

# Instantiate buttons
# start_btn = Button("Start", 300, 200, 200, 50, (46, 204, 113), (39, 174, 96), start_game)
# quit_btn = Button("Quit", 300, 300, 200, 50, (231, 76, 60), (192, 41, 43), quit_game)

# Pass the events to our buttons
# buttons = [start_btn, quit_btn]
# for btn in buttons:
#     btn.handle_event(event)

# for btn in buttons:
#     btn.draw(screen)

def slider_changed(callback_return):
    new_val, callback_args = callback_return
    print("The slider has a new value! - ", new_val)

def main():
    pygame.init()
    win = Window("SDL2 Renderer Slider", size=(800, 600))
    renderer = Renderer(win)
    # FONT = pygame.font.SysFont("Arial", 22)

    button = Button("None", (10, 10), (170, 30), (46, 204, 113), (39, 174, 96), None, ("None",))

    # Setup safe slider range rules (Min: 0, Max: 100, Initial: 50)
    slider  = Slider(x=150, y=280, width=400, min_val=0, max_val=100, initial_val=50, text="Slider One", callback=slider_changed)
    slider2 = Slider(x=150, y=340, width=600, min_val=0, max_val=100, initial_val=50, text="Slider Two", callback=slider_changed)
    clock = pygame.time.Clock()

    running = True
    while running:
        # Clear out current hardware frame buffers and clear screen
        renderer.draw_color = COLOUR_BG
        renderer.clear()
        
        # Process and route SDL event vectors
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                running = False

            button.handle_event(event)
                
            slider.handle_event(event)
            slider2.handle_event(event)

        # Draw UI Components directly into active accelerated hardware pipelines
        button.draw(renderer)

        slider.draw(renderer)
        slider2.draw(renderer)
        
        # Present current pipeline graphics state modifications onto hardware layout display plane
        renderer.present()
        clock.tick(60)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()