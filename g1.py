# adaptive_puzzle_enhanced.py
# Polished AI Adaptive Puzzle Game — Enhanced Version (completed + extra hurdles)
# Requirements: pygame (required), imageio & numpy (optional for GIF export)
import pygame
import sys
import random
import time
import os
import json
import math
import wave
import struct
from collections import namedtuple

pygame.init()

# ---------------- Constants & Setup ----------------
SCREEN_WIDTH, SCREEN_HEIGHT = 900, 780
SCREEN = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("AI Adaptive Puzzle — Enhanced Edition")
CLOCK = pygame.time.Clock()
MIN_CELL_SIZE = 44

# Default themes and skins
THEMES = {
    "Classic": {
        "panel": (245, 245, 245),
        "grid_bg": (220, 230, 245),
        "wall": (25, 60, 120),
        "player": (40, 120, 255),
        "goal": (70, 200, 70),
        "text": (30, 30, 30),
    },
    "Dark": {
        "panel": (28, 28, 32),
        "grid_bg": (40, 40, 48),
        "wall": (120, 40, 40),
        "player": (200, 120, 40),
        "goal": (40, 200, 120),
        "text": (230, 230, 230),
    },
    "Pastel": {
        "panel": (252, 247, 255),
        "grid_bg": (245, 240, 250),
        "wall": (150, 120, 180),
        "player": (120, 200, 190),
        "goal": (255, 200, 200),
        "text": (35, 35, 35),
    }
}
PLAYER_SKINS = [
    (40, 120, 255),
    (255, 100, 120),
    (120, 255, 140),
    (255, 200, 60)
]

# Fonts
FONT = pygame.font.SysFont("arial", 18)
BIG_FONT = pygame.font.SysFont("arial", 38)
SMALL_FONT = pygame.font.SysFont("arial", 14)

Vec = namedtuple("Vec", ("x", "y"))

# ---------------- sound generation ----------------
def synth_sine(filename, freq=440, duration=0.18, volume=0.5, rate=22050):
    """Generate a mono sine-wave WAV (simple), used for short sound effects."""
    nframes = int(duration * rate)
    amplitude = int(32767 * volume)
    try:
        with wave.open(filename, 'w') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            frames = bytearray()
            for i in range(nframes):
                t = float(i) / rate
                val = int(amplitude * math.sin(2 * math.pi * freq * t))
                frames.extend(struct.pack('<h', val))
            wf.writeframes(bytes(frames))
    except Exception:
        # If something goes wrong (permissions, platform), ignore
        pass

SND_DIR = "sounds"
os.makedirs(SND_DIR, exist_ok=True)
click_snd = os.path.join(SND_DIR, "click.wav")
win_snd = os.path.join(SND_DIR, "win.wav")
hit_snd = os.path.join(SND_DIR, "hit.wav")
collect_snd = os.path.join(SND_DIR, "collect.wav")

try:
    if not os.path.exists(click_snd):
        synth_sine(click_snd, freq=880, duration=0.08, volume=0.2)
    if not os.path.exists(win_snd):
        synth_sine(win_snd, freq=660, duration=0.30, volume=0.3)
    if not os.path.exists(hit_snd):
        synth_sine(hit_snd, freq=120, duration=0.20, volume=0.4)
    if not os.path.exists(collect_snd):
        synth_sine(collect_snd, freq=1000, duration=0.12, volume=0.25)
except Exception as e:
    print("Warning: could not synthesize sounds:", e)

# load sounds safely
SND_CLICK = SND_WIN = SND_HIT = SND_COLLECT = None
try:
    pygame.mixer.init()
    SND_CLICK = pygame.mixer.Sound(click_snd) if os.path.exists(click_snd) else None
    SND_WIN = pygame.mixer.Sound(win_snd) if os.path.exists(win_snd) else None
    SND_HIT = pygame.mixer.Sound(hit_snd) if os.path.exists(hit_snd) else None
    SND_COLLECT = pygame.mixer.Sound(collect_snd) if os.path.exists(collect_snd) else None
except Exception as e:
    print("Sound init failed (continuing without sounds):", e)
    SND_CLICK = SND_WIN = SND_HIT = SND_COLLECT = None

# ---------------- Pathfinding ----------------
def neighbors(pos, grid_size):
    x, y = pos
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < grid_size and 0 <= ny < grid_size:
            yield (nx, ny)

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(start, goal, walls, grid_size):
    walls_set = set((w[0], w[1]) if isinstance(w, (list, tuple)) else tuple(w) for w in walls)
    import heapq
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    gscore = {start: 0}
    fscore = {start: heuristic(start, goal)}
    visited = set()
    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path
        if current in visited:
            continue
        visited.add(current)
        for n in neighbors(current, grid_size):
            if n in walls_set:
                continue
            tentative = gscore[current] + 1
            if tentative < gscore.get(n, 1e9):
                came_from[n] = current
                gscore[n] = tentative
                fscore[n] = tentative + heuristic(n, goal)
                heapq.heappush(open_set, (fscore[n], n))
    return None

# ---------------- Helper ----------------
def clamp(n, a, b):
    return max(a, min(n, b))

# ---------------- Game Class ----------------
class Game:
    def __init__(self):
        # core
        self.level = 1
        self.grid_size = 5
        self.compute_cell_size()
        self.player = (0, 0)
        self.goal = (self.grid_size - 1, self.grid_size - 1)
        self.walls = []
        self.generate_solvable_walls()

        # animation
        self.animating = False
        self.anim_start = None
        self.anim_from = None
        self.anim_to = None
        self.anim_duration = 0.12

        # stats
        self.moves = 0
        self.start_time = time.time()
        self.best_times = {}
        self.hs_path = "high_scores.json"
        self.load_high_scores()

        # UI & state
        self.paused = False
        self.show_hint_until = 0
        self.transitioning = False
        self.transition_alpha = 0

        # enemies & collectibles
        self.enemies = []
        self.collectibles = []
        self.score = 0

        # additional obstacles
        self.spikes = []         # list of dicts: {"pos": (x,y), "phase": 0..1, "period": secs, "active": bool}
        self.conveyors = {}      # map (x,y)->direction e.g. "UP","DOWN","LEFT","RIGHT"
        self.teleporters = []    # list of paired positions: [{"a":(x,y),"b":(x,y)}]

        # settings
        self.theme_name = list(THEMES.keys())[0]
        self.skin_idx = 0
        self.max_level = 20

        # grid offset
        self.update_grid_offset()

        # open main menu (blocks until start)
        self.run_menu()

    # persistence
    def load_high_scores(self):
        if os.path.exists(self.hs_path):
            try:
                with open(self.hs_path, 'r') as f:
                    self.best_times = json.load(f)
                    # ensure keys are ints
                    self.best_times = {int(k): float(v) for k, v in self.best_times.items()}
            except Exception:
                self.best_times = {}
        else:
            self.best_times = {}

    def save_high_scores(self):
        try:
            with open(self.hs_path, 'w') as f:
                json.dump(self.best_times, f, indent=2)
        except Exception as e:
            print("Could not save high scores:", e)

    # sizing
    def compute_cell_size(self):
        max_grid_px = SCREEN_WIDTH - 260
        cell_size = max_grid_px // self.grid_size
        self.cell_size = max(cell_size, MIN_CELL_SIZE)

    def update_grid_offset(self):
        grid_px = self.cell_size * self.grid_size
        x_offset = 30
        y_offset = 120
        self.grid_offset = (x_offset, y_offset)
        self.grid_rect = pygame.Rect(x_offset, y_offset, grid_px, grid_px)

    # walls (ensures solvable)
    def generate_solvable_walls(self):
        attempts = 0
        while True:
            attempts += 1
            density = max(0.12, min(0.18 + 0.02 * self.level, 0.42))
            walls = []
            forbidden = {self.player, self.goal}
            for x in range(self.grid_size):
                for y in range(self.grid_size):
                    if (x, y) in forbidden:
                        continue
                    if random.random() < density:
                        walls.append([x, y])
            path = astar(self.player, self.goal, walls, self.grid_size)
            if path is not None:
                self.walls = walls
                self.last_shortest_path = path
                # generate enemies and collectibles now that walls set
                self.generate_enemies_and_collectibles()
                # generate extra obstacles
                self.generate_extra_obstacles()
                return
            if attempts > 600:
                # force a sparser layout and retry
                density *= 0.8

    def generate_enemies_and_collectibles(self):
        # enemies: pick up to level//3 enemies with simple patrol paths; include a chaser occasionally
        self.enemies = []
        enemy_count = min(3, max(0, self.level // 3))
        free_tiles = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                      if (x, y) != self.player and (x, y) != self.goal and [x, y] not in self.walls]
        random.shuffle(free_tiles)
        for i in range(enemy_count):
            if not free_tiles:
                break
            start = free_tiles.pop()
            path_len = random.randint(3, max(3, 2 + self.level // 2))
            path = [start]
            cur = start
            for _ in range(path_len - 1):
                neigh = list(neighbors(cur, self.grid_size))
                # filter out walls and avoid repeats
                neigh = [n for n in neigh if [n[0], n[1]] not in self.walls and n not in path]
                if not neigh:
                    break
                cur = random.choice(neigh)
                path.append(cur)
            if len(path) > 1:
                self.enemies.append({
                    "type": "patrol",
                    "path": path,
                    "idx": 0,
                    "dir": 1,
                    "speed": 0.6 + random.random() * 0.8,
                    "last_move": time.time()
                })

        # occasionally add a chaser enemy (more aggressive)
        if random.random() < min(0.35, 0.05 * self.level):
            free_tiles2 = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                           if (x, y) != self.player and (x, y) != self.goal and [x, y] not in self.walls]
            if free_tiles2:
                start = random.choice(free_tiles2)
                self.enemies.append({
                    "type": "chaser",
                    "pos": start,
                    "speed": 0.9 + random.random() * 0.8,
                    "last_move": time.time(),
                    "repath_cooldown": time.time()
                })

        # collectibles: put 1-3 collectibles
        self.collectibles = []
        coll_count = min(3, 1 + self.level // 4)
        # refresh free_tiles (some popped earlier)
        free_tiles = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                      if (x, y) != self.player and (x, y) != self.goal and [x, y] not in self.walls]
        random.shuffle(free_tiles)
        for _ in range(coll_count):
            if not free_tiles:
                break
            pos = free_tiles.pop()
            self.collectibles.append({"pos": pos, "collected": False})

    def generate_extra_obstacles(self):
        # spikes: pick a few tiles that toggle every few seconds
        self.spikes = []
        spike_count = min(4, max(0, self.level // 2))
        free_tiles = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                      if (x, y) not in {self.player, self.goal} and [x, y] not in self.walls]
        random.shuffle(free_tiles)
        for i in range(spike_count):
            if not free_tiles:
                break
            pos = free_tiles.pop()
            period = random.uniform(1.2, 2.5)
            phase = random.random() * period
            self.spikes.append({"pos": pos, "period": period, "phase": phase, "active": False})

        # conveyors: a few tiles that push the player in one direction
        self.conveyors = {}
        conv_count = min(3, max(0, self.level // 3))
        dirs = ["UP", "DOWN", "LEFT", "RIGHT"]
        free_tiles2 = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                       if (x, y) not in {self.player, self.goal} and [x, y] not in self.walls]
        random.shuffle(free_tiles2)
        for i in range(conv_count):
            if not free_tiles2:
                break
            pos = free_tiles2.pop()
            self.conveyors[pos] = random.choice(dirs)

        # teleporters: pair up 0..1 pairs
        self.teleporters = []
        if self.level >= 3 and random.random() < 0.6:
            free_tiles3 = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)
                           if (x, y) not in {self.player, self.goal} and [x, y] not in self.walls and (x, y) not in self.conveyors]
            if len(free_tiles3) >= 2:
                a = random.choice(free_tiles3)
                free_tiles3.remove(a)
                b = random.choice(free_tiles3)
                self.teleporters.append({"a": a, "b": b})

    # drawing
    def draw(self):
        theme = THEMES[self.theme_name]
        PANEL = theme["panel"]
        GRID_BG = theme["grid_bg"]
        WALL = theme["wall"]
        PLAYER_COLOR = PLAYER_SKINS[self.skin_idx]
        GOAL_COLOR = theme["goal"]
        TEXT_PRIMARY = theme["text"]

        SCREEN.fill(PANEL)
        title = BIG_FONT.render("AI Adaptive Puzzle", True, TEXT_PRIMARY)
        subtitle = FONT.render("Enhanced — Sounds, Enemies, Skins, GIF export", True, TEXT_PRIMARY)
        SCREEN.blit(title, (30, 18))
        SCREEN.blit(subtitle, (30, 62))

        gx, gy = self.grid_offset
        grid_px = self.cell_size * self.grid_size
        pygame.draw.rect(SCREEN, GRID_BG, (gx - 6, gy - 6, grid_px + 12, grid_px + 12), border_radius=8)

        # grid cells
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                px, py = gx + x * self.cell_size, gy + y * self.cell_size
                rect = pygame.Rect(px, py, self.cell_size, self.cell_size)
                pygame.draw.rect(SCREEN, PANEL, rect.inflate(-6, -6), border_radius=6)
                pygame.draw.rect(SCREEN, (200, 200, 200), rect, 1)

        # walls
        for wall in self.walls:
            px, py = gx + wall[0] * self.cell_size, gy + wall[1] * self.cell_size
            rect = pygame.Rect(px + 6, py + 6, self.cell_size - 12, self.cell_size - 12)
            pygame.draw.rect(SCREEN, WALL, rect, border_radius=6)

        # conveyors
        for pos, d in self.conveyors.items():
            px, py = gx + pos[0] * self.cell_size, gy + pos[1] * self.cell_size
            center = (int(px + self.cell_size / 2), int(py + self.cell_size / 2))
            # arrow
            if d == "UP":
                points = [(center[0], center[1] - 12), (center[0] - 8, center[1] + 8), (center[0] + 8, center[1] + 8)]
            elif d == "DOWN":
                points = [(center[0], center[1] + 12), (center[0] - 8, center[1] - 8), (center[0] + 8, center[1] - 8)]
            elif d == "LEFT":
                points = [(center[0] - 12, center[1]), (center[0] + 8, center[1] - 8), (center[0] + 8, center[1] + 8)]
            else:
                points = [(center[0] + 12, center[1]), (center[0] - 8, center[1] - 8), (center[0] - 8, center[1] + 8)]
            pygame.draw.polygon(SCREEN, (160, 140, 220), points)

        # collectibles
        for c in self.collectibles:
            if c["collected"]:
                continue
            px, py = gx + c["pos"][0] * self.cell_size, gy + c["pos"][1] * self.cell_size
            center = (int(px + self.cell_size * 0.6), int(py + self.cell_size * 0.35))
            pygame.draw.circle(SCREEN, (255, 215, 0), center, max(6, self.cell_size // 12))

        # teleporters
        for pair in self.teleporters:
            for k in ("a", "b"):
                pos = pair[k]
                px, py = gx + pos[0] * self.cell_size, gy + pos[1] * self.cell_size
                rect = pygame.Rect(px + 6, py + 6, self.cell_size - 12, self.cell_size - 12)
                s = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                s.fill((120, 200, 255, 80))
                SCREEN.blit(s, (rect.x, rect.y))
                pygame.draw.rect(SCREEN, (60, 140, 200), rect, 2, border_radius=6)

        # spikes
        now = time.time()
        for s in self.spikes:
            pos = s["pos"]
            active = ((now + s["phase"]) % s["period"]) < (s["period"] * 0.5)
            s["active"] = active
            px, py = gx + pos[0] * self.cell_size, gy + pos[1] * self.cell_size
            rect = pygame.Rect(px + 8, py + 8, self.cell_size - 16, self.cell_size - 16)
            color = (200, 30, 30) if active else (170, 80, 80)
            # draw spikes as triangles
            step = max(3, rect.w // 6)
            for i in range(rect.x, rect.x + rect.w, step):
                tri = [(i, rect.y + rect.h), (i + step // 2, rect.y + (0 if active else rect.h // 3)), (i + step, rect.y + rect.h)]
                pygame.draw.polygon(SCREEN, color, tri)

        # goal
        gx_px, gy_px = gx + self.goal[0] * self.cell_size, gy + self.goal[1] * self.cell_size
        grect = pygame.Rect(gx_px + 8, gy_px + 8, self.cell_size - 16, self.cell_size - 16)
        pygame.draw.rect(SCREEN, GOAL_COLOR, grect, border_radius=6)

        # enemies (draw current node in path or pos)
        now = time.time()
        for enemy in self.enemies:
            if enemy.get("type") == "patrol":
                pidx = enemy.get("idx", 0)
                p = enemy["path"][pidx]
            else:
                p = enemy.get("pos", (0, 0))
            px, py = gx + p[0] * self.cell_size, gy + p[1] * self.cell_size
            rect = pygame.Rect(px + 10, py + 10, self.cell_size - 20, self.cell_size - 20)
            if enemy.get("type") == "chaser":
                color = (220, 80, 30)
            else:
                color = (180, 60, 60)
            pygame.draw.rect(SCREEN, color, rect, border_radius=6)
            # health bar for chaser (visual)
            if enemy.get("type") == "chaser":
                hb = pygame.Rect(rect.x, rect.y - 6, rect.w, 4)
                pygame.draw.rect(SCREEN, (60, 60, 60), hb)
                pygame.draw.rect(SCREEN, (200, 60, 60), (hb.x, hb.y, hb.w * 0.8, hb.h))

        # player (animated)
        player_draw_pos = self.get_player_draw_position()
        pygame.draw.circle(SCREEN, PLAYER_COLOR, player_draw_pos, int(self.cell_size * 0.30))
        eye = (player_draw_pos[0] + int(self.cell_size * 0.10), player_draw_pos[1] - int(self.cell_size * 0.06))
        pygame.draw.circle(SCREEN, (255, 255, 255), eye, max(3, self.cell_size // 18))

        # HUD panel (right)
        panel_x = SCREEN_WIDTH - 220
        pygame.draw.rect(SCREEN, PANEL, (panel_x, 100, 200, SCREEN_HEIGHT - 140), border_radius=8)
        elapsed = time.time() - self.start_time
        txts = [
            f"Level: {self.level}",
            f"Grid: {self.grid_size}x{self.grid_size}",
            f"Moves: {self.moves}",
            f"Time: {int(elapsed)}s",
            f"Score: {self.score}",
        ]
        y = 120
        for t in txts:
            SCREEN.blit(FONT.render(t, True, TEXT_PRIMARY), (panel_x + 12, y))
            y += 28

        best = self.best_times.get(self.level)
        btext = f"Best L{self.level}: {best:.2f}s" if best else f"Best L{self.level}: ---"
        SCREEN.blit(FONT.render(btext, True, (120, 120, 120)), (panel_x + 12, y))
        y += 36

        controls = ["Arrows: Move", "H: Hint", "R: Restart", "P: Pause", "T: Theme", "K: Skin", "G: Export GIF"]
        for c in controls:
            SCREEN.blit(SMALL_FONT.render(c, True, (90, 90, 90)), (panel_x + 12, y))
            y += 22

        # hint overlay
        if time.time() < self.show_hint_until and hasattr(self, 'last_shortest_path'):
            # draw path overlay
            for p in self.last_shortest_path:
                px, py = gx + p[0] * self.cell_size, gy + p[1] * self.cell_size
                rect = pygame.Rect(px + 8, py + 8, self.cell_size - 16, self.cell_size - 16)
                s = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                s.fill((50, 180, 50, 80))
                SCREEN.blit(s, (rect.x, rect.y))

        # paused overlay
        if self.paused:
            s = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
            s.fill((0, 0, 0, 120))
            SCREEN.blit(s, (0, 0))
            ptxt = BIG_FONT.render("PAUSED", True, (255, 255, 255))
            SCREEN.blit(ptxt, (SCREEN_WIDTH // 2 - ptxt.get_width() // 2, SCREEN_HEIGHT // 2 - 40))

        pygame.display.flip()

    # animation helpers
    def get_player_draw_position(self):
        if self.animating and self.anim_start is not None and self.anim_from is not None and self.anim_to is not None:
            t = (time.time() - self.anim_start) / max(1e-6, self.anim_duration)
            t = max(0.0, min(1.0, t))
            sx, sy = self.anim_from
            tx, ty = self.anim_to
            lerp_x = sx + (tx - sx) * t
            lerp_y = sy + (ty - sy) * t
            px = self.grid_offset[0] + lerp_x * self.cell_size
            py = self.grid_offset[1] + lerp_y * self.cell_size
            return (int(px + self.cell_size // 2), int(py + self.cell_size // 2))
        else:
            px = self.grid_offset[0] + self.player[0] * self.cell_size
            py = self.grid_offset[1] + self.player[1] * self.cell_size
            return (int(px + self.cell_size // 2), int(py + self.cell_size // 2))

    def start_move_animation(self, from_cell, to_cell):
        self.animating = True
        self.anim_start = time.time()
        self.anim_from = from_cell
        self.anim_to = to_cell

    def update_animation(self):
        if not self.animating:
            return
        if time.time() - self.anim_start >= self.anim_duration:
            # finish animation
            self.animating = False
            self.anim_start = None
            self.anim_from = None
            self.anim_to = None

    # movement
    def can_move(self, pos):
        x, y = pos
        if x < 0 or y < 0 or x >= self.grid_size or y >= self.grid_size:
            return False
        if [x, y] in self.walls:
            return False
        return True

    def attempt_move(self, direction, triggered_by_conveyor=False):
        if self.animating or self.paused or self.transitioning:
            return
        x, y = self.player
        target = None
        if direction == "UP":
            target = (x, y - 1)
        elif direction == "DOWN":
            target = (x, y + 1)
        elif direction == "LEFT":
            target = (x - 1, y)
        elif direction == "RIGHT":
            target = (x + 1, y)
        if target and self.can_move(target):
            self.start_move_animation(self.player, target)
            self.player = target
            # if move caused by conveyor, don't increment moves excessively
            if not triggered_by_conveyor:
                self.moves += 1
            if SND_CLICK:
                try:
                    SND_CLICK.play()
                except Exception:
                    pass

            # collect?
            for c in self.collectibles:
                if not c['collected'] and c['pos'] == self.player:
                    c['collected'] = True
                    self.score += 10
                    if SND_COLLECT:
                        try:
                            SND_COLLECT.play()
                        except Exception:
                            pass

            # teleporters
            for pair in self.teleporters:
                if self.player == pair["a"]:
                    self.player = pair["b"]
                    # small teleport animation bump
                    self.start_move_animation(pair["a"], pair["b"])
                    break
                elif self.player == pair["b"]:
                    self.player = pair["a"]
                    self.start_move_animation(pair["b"], pair["a"])
                    break

            # conveyor handling (if stepped on a conveyor, it will push the player once)
            if self.player in self.conveyors and not triggered_by_conveyor:
                push_dir = self.conveyors[self.player]
                # small delay to allow animation
                pygame.time.set_timer(pygame.USEREVENT + 1, 120, True)  # custom event to push next tick

            # spikes collision after move
            for s in self.spikes:
                if s["pos"] == self.player and s["active"]:
                    if SND_HIT:
                        try:
                            SND_HIT.play()
                        except Exception:
                            pass
                    time.sleep(0.12)
                    self.restart_level()
                    return

            # check enemies collision after move
            for e in self.enemies:
                if e.get("type") == "patrol":
                    curp = e['path'][e['idx']]
                else:
                    curp = e.get('pos')
                if curp == self.player:
                    if SND_HIT:
                        try:
                            SND_HIT.play()
                        except Exception:
                            pass
                    time.sleep(0.12)
                    self.restart_level()
                    return

            # reach goal?
            if self.player == self.goal:
                self.on_level_complete()

    # enemy movement per tick
    def update_enemies(self):
        now = time.time()
        # patrol enemies
        for e in list(self.enemies):
            if e.get("type") == "patrol":
                if now - e['last_move'] >= e['speed']:
                    e['last_move'] = now
                    e['idx'] += e['dir']
                    if e['idx'] >= len(e['path']):
                        e['idx'] = len(e['path']) - 2 if len(e['path']) > 1 else 0
                        e['dir'] = -1
                    elif e['idx'] < 0:
                        e['idx'] = 1 if len(e['path']) > 1 else 0
                        e['dir'] = 1
                    # collision check
                    if e['path'][e['idx']] == self.player:
                        if SND_HIT:
                            try:
                                SND_HIT.play()
                            except Exception:
                                pass
                        time.sleep(0.12)
                        self.restart_level()
                        return

        # chaser enemies: try to pathfind occasionally
        for e in list(self.enemies):
            if e.get("type") == "chaser":
                # limited repath frequency
                if time.time() - e.get("repath_cooldown", 0) > max(0.6, 2.6 - self.level * 0.05):
                    # compute path from e.pos to player
                    walls_as_pairs = [tuple(w) for w in self.walls]
                    path = astar(e['pos'], self.player, walls_as_pairs, self.grid_size)
                    e['repath'] = path
                    e['repath_cooldown'] = time.time()
                # move a step if enough time passed
                if now - e['last_move'] >= e['speed']:
                    e['last_move'] = now
                    if e.get('repath'):
                        if len(e['repath']) >= 2:
                            # next pos is repath[1]
                            e['pos'] = e['repath'][1]
                            e['repath'] = e['repath'][1:]
                    # collision check
                    if e['pos'] == self.player:
                        if SND_HIT:
                            try:
                                SND_HIT.play()
                            except Exception:
                                pass
                        time.sleep(0.12)
                        self.restart_level()
                        return

    # conveyor auto-push; invoked when timer event occurs
    def conveyor_push(self):
        if self.player in self.conveyors:
            dir = self.conveyors[self.player]
            # push once; mark triggered_by_conveyor to avoid recursing
            self.attempt_move(dir, triggered_by_conveyor=True)

    # difficulty adjust
    def adjust_difficulty(self, solve_time):
        if solve_time < 18 and self.grid_size < min(12, self.max_level // 2 + 5):
            self.grid_size += 1
        elif solve_time > 50 and self.grid_size > 3:
            self.grid_size -= 1
        self.compute_cell_size()
        self.update_grid_offset()
        self.player = (0, 0)
        self.goal = (self.grid_size - 1, self.grid_size - 1)
        self.generate_solvable_walls()
        self.moves = 0

    # level complete
    def on_level_complete(self):
        solve_time = time.time() - self.start_time
        prev = self.best_times.get(self.level)
        if prev is None or solve_time < prev:
            self.best_times[self.level] = round(solve_time, 2)
            self.save_high_scores()
        if SND_WIN:
            try:
                SND_WIN.play()
            except Exception:
                pass

        # short celebratory feedback
        fade_start = time.time()
        wait_until = time.time() + 1.2
        while time.time() < wait_until:
            self.draw()
            end_msg = BIG_FONT.render(f"Level {self.level} Complete!", True, (0, 0, 0))
            sub_msg = FONT.render(f"Time: {solve_time:.2f}s | Moves: {self.moves} | Score: {self.score}", True, (0, 0, 0))
            SCREEN.blit(end_msg, (SCREEN_WIDTH // 2 - end_msg.get_width() // 2, SCREEN_HEIGHT // 2 - 40))
            SCREEN.blit(sub_msg, (SCREEN_WIDTH // 2 - sub_msg.get_width() // 2, SCREEN_HEIGHT // 2 + 20))
            pygame.display.flip()
            CLOCK.tick(60)

        self.level += 1
        self.adjust_difficulty(solve_time)
        self.start_time = time.time()

    # menu with settings & level select
    def run_menu(self):
        blink = 0
        show_menu = "main"
        selected_level = 1
        while True:
            SCREEN.fill((240, 240, 245))
            title = BIG_FONT.render("AI Adaptive Puzzle — Enhanced", True, (30, 30, 30))
            SCREEN.blit(title, (SCREEN_WIDTH // 2 - title.get_width() // 2, 80))

            if show_menu == "main":
                info = FONT.render("Enter: Start   L: Level Select   S: Settings   Q: Quit", True, (60, 60, 60))
                SCREEN.blit(info, (SCREEN_WIDTH // 2 - info.get_width() // 2, 150))
                lines = [
                    "Use Arrow keys to move, H for hint, G to record a GIF demo.",
                    "Enemies, conveyors, spikes and teleporters add challenge."
                ]
                y = 220
                for l in lines:
                    SCREEN.blit(FONT.render(l, True, (80, 80, 80)), (SCREEN_WIDTH // 2 - 220, y))
                    y += 30

                hs_title = FONT.render("Recent Bests:", True, (50, 50, 50))
                SCREEN.blit(hs_title, (SCREEN_WIDTH // 2 - 220, 340))
                y = 380
                for lvl in range(max(1, self.level - 4), self.level + 1):
                    b = self.best_times.get(lvl, None)
                    txt = f"L{lvl}: {b:.2f}s" if b else f"L{lvl}: ---"
                    SCREEN.blit(SMALL_FONT.render(txt, True, (90, 90, 90)), (SCREEN_WIDTH // 2 - 220, y))
                    y += 22

                blink = (blink + 1) % 60
                if blink < 30:
                    start_txt = FONT.render("Press ENTER to Start", True, (30, 30, 30))
                    SCREEN.blit(start_txt, (SCREEN_WIDTH // 2 - start_txt.get_width() // 2, 640))

            elif show_menu == "level":
                title2 = FONT.render("Level Select (use Left/Right), Enter to load", True, (40, 40, 40))
                SCREEN.blit(title2, (SCREEN_WIDTH // 2 - title2.get_width() // 2, 150))
                lvl_txt = BIG_FONT.render(str(selected_level), True, (10, 10, 10))
                SCREEN.blit(lvl_txt, (SCREEN_WIDTH // 2 - lvl_txt.get_width() // 2, 260))
                info2 = SMALL_FONT.render(f"Max Level: {self.max_level}", True, (80, 80, 80))
                SCREEN.blit(info2, (SCREEN_WIDTH // 2 - info2.get_width() // 2, 340))

            elif show_menu == "settings":
                title2 = FONT.render("Settings — T: change Theme, K: change Skin", True, (40, 40, 40))
                SCREEN.blit(title2, (SCREEN_WIDTH // 2 - title2.get_width() // 2, 150))
                theme_txt = SMALL_FONT.render(f"Theme: {self.theme_name}", True, (60, 60, 60))
                SCREEN.blit(theme_txt, (SCREEN_WIDTH // 2 - 120, 260))
                skin_txt = SMALL_FONT.render(f"Skin index: {self.skin_idx}", True, (60, 60, 60))
                SCREEN.blit(skin_txt, (SCREEN_WIDTH // 2 - 120, 300))
                info3 = SMALL_FONT.render("Press Enter to go back", True, (100, 100, 100))
                SCREEN.blit(info3, (SCREEN_WIDTH // 2 - 80, 640))

            pygame.display.flip()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.KEYDOWN:
                    if show_menu == "main":
                        if event.key == pygame.K_RETURN:
                            self.start_time = time.time()
                            self.moves = 0
                            return
                        elif event.key == pygame.K_l:
                            show_menu = "level"
                            selected_level = self.level
                        elif event.key == pygame.K_s:
                            show_menu = "settings"
                        elif event.key == pygame.K_q:
                            pygame.quit()
                            sys.exit()
                    elif show_menu == "level":
                        if event.key == pygame.K_LEFT:
                            selected_level = max(1, selected_level - 1)
                        elif event.key == pygame.K_RIGHT:
                            selected_level = min(self.max_level, selected_level + 1)
                        elif event.key == pygame.K_RETURN:
                            self.level = selected_level
                            # set grid_size based on level (clamped)
                            self.grid_size = clamp(5 + (self.level - 1) // 1, 3, 12)
                            self.compute_cell_size()
                            self.update_grid_offset()
                            self.player = (0, 0)
                            self.goal = (self.grid_size - 1, self.grid_size - 1)
                            self.generate_solvable_walls()
                            self.start_time = time.time()
                            self.moves = 0
                            return
                        elif event.key == pygame.K_ESCAPE:
                            show_menu = "main"
                    elif show_menu == "settings":
                        if event.key == pygame.K_t:
                            keys = list(THEMES.keys())
                            idx = keys.index(self.theme_name)
                            self.theme_name = keys[(idx + 1) % len(keys)]
                        elif event.key == pygame.K_k:
                            self.skin_idx = (self.skin_idx + 1) % len(PLAYER_SKINS)
                        elif event.key == pygame.K_RETURN or event.key == pygame.K_ESCAPE:
                            show_menu = "main"
            CLOCK.tick(60)

    # input handling
    def handle_event(self, event):
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                pygame.quit()
                sys.exit()
            if event.key == pygame.K_p:
                self.paused = not self.paused
            if event.key == pygame.K_r and not self.transitioning:
                self.restart_level()
            if event.key == pygame.K_h:
                if hasattr(self, 'last_shortest_path') and self.last_shortest_path:
                    self.show_hint_until = time.time() + 2.3
            if event.key == pygame.K_t:
                keys = list(THEMES.keys())
                idx = keys.index(self.theme_name)
                self.theme_name = keys[(idx + 1) % len(keys)]
                if SND_CLICK:
                    try:
                        SND_CLICK.play()
                    except Exception:
                        pass
            if event.key == pygame.K_k:
                self.skin_idx = (self.skin_idx + 1) % len(PLAYER_SKINS)
                if SND_CLICK:
                    try:
                        SND_CLICK.play()
                    except Exception:
                        pass
            if event.key == pygame.K_g:
                self.export_demo_gif()
            if not self.paused:
                if event.key == pygame.K_UP:
                    self.attempt_move("UP")
                elif event.key == pygame.K_DOWN:
                    self.attempt_move("DOWN")
                elif event.key == pygame.K_LEFT:
                    self.attempt_move("LEFT")
                elif event.key == pygame.K_RIGHT:
                    self.attempt_move("RIGHT")

        # custom event: conveyor push timer
        if event.type == pygame.USEREVENT + 1:
            self.conveyor_push()

    def restart_level(self):
        self.player = (0, 0)
        self.moves = 0
        self.start_time = time.time()
        self.score = 0
        self.generate_solvable_walls()

    def tick(self):
        self.update_animation()
        self.update_enemies()
        # check if standing on an active spike
        for s in self.spikes:
            if s["pos"] == self.player and s["active"]:
                if SND_HIT:
                    try:
                        SND_HIT.play()
                    except Exception:
                        pass
                time.sleep(0.12)
                self.restart_level()
                return

    # GIF export (optional)
    def export_demo_gif(self, duration=3.0, fps=12):
        try:
            import imageio
            import numpy as np
        except Exception:
            print("GIF export requires 'imageio' and 'numpy'. Install with: pip install imageio numpy")
            return

        frames = []
        t_end = time.time() + duration
        frame_delay = 1.0 / fps
        while time.time() < t_end:
            # draw the current frame
            self.draw()
            # capture screen pixels as numpy array (shape (width,height,3))
            arr = pygame.surfarray.array3d(SCREEN)  # shape (W, H, 3)
            # transpose to (H, W, 3)
            arr = np.transpose(arr, (1, 0, 2))
            frames.append(arr.copy())
            time.sleep(frame_delay)
        outname = f"demo_level{self.level}_{int(time.time())}.gif"
        try:
            imageio.mimsave(outname, frames, fps=fps)
            print("Saved GIF:", outname)
        except Exception as e:
            print("Failed to save GIF:", e)

# ---------------- Main ----------------
def main():
    game = Game()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            else:
                game.handle_event(event)
        if not game.paused:
            game.tick()
        game.draw()
        CLOCK.tick(60)
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()