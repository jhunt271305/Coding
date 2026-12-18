# ======================================================
# Asteroids: This is a self-contained simulated game and Double-DQN learner.
# This is not the original Asteroids but a simulation, not the commercial arcade ROM
# ======================================================

"""  Use Instructions
Train:   python asteroids_rl.py train --games 1000
Watch:   python asteroids_rl.py watch
Evaluate:python asteroids_rl.py evaluate --games 30
"""
import importlib.util
import subprocess
import sys

packages = {
    "numpy": "numpy",
    "torch": "torch",
    "pygame": "pygame-ce",  # pygame-ce uses 'pygame' as its import name
}

for import_name, pip_name in packages.items():
    if importlib.util.find_spec(import_name) is None:
        print(f"{pip_name} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
    else:
        print(f"{pip_name} is already installed.")

import argparse
import csv
import math
import random
from collections import deque, namedtuple
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

WIDTH, HEIGHT = 640, 480
ACTIONS = ("coast", "left", "right", "thrust", "fire", "left+fire", "right+fire", "thrust+fire")
OBS_SIZE = 11
Transition = namedtuple('Transition', 'state action reward next_state terminal')


def wrapped_delta(a, b, size):
    """Shortest signed offset from a to b on a wraparound axis."""
    return (b - a + size / 2) % size - size / 2


class AsteroidsGame:
    """Game-based 2D physics environment with vector observations."""
    def __init__(self, seed=42, max_steps=600):
        self.rng = random.Random(seed)
        self.max_steps = max_steps
        self.reset()

    def new_asteroid(self, away=True):
        for _ in range(100):
            x, y = self.rng.uniform(0, WIDTH), self.rng.uniform(0, HEIGHT)
            if not away or math.hypot(wrapped_delta(self.x, x, WIDTH),
                                      wrapped_delta(self.y, y, HEIGHT)) > 140:
                break
        heading = self.rng.uniform(0, 2 * math.pi)
        speed = self.rng.uniform(0.9, 2.0)
        return [x, y, speed * math.cos(heading), speed * math.sin(heading), 19.0]

    def reset(self):
        self.x, self.y = WIDTH / 2, HEIGHT / 2
        self.vx = self.vy = 0.0
        self.heading = -math.pi / 2
        self.cooldown = 0
        self.bullets = []
        self.asteroids = [self.new_asteroid() for _ in range(5)]
        self.steps = self.hits = 0
        self.ended = False
        return self.observe()

    def nearest(self):
        return min(self.asteroids, key=lambda a: wrapped_delta(self.x, a[0], WIDTH) ** 2 +
                   wrapped_delta(self.y, a[1], HEIGHT) ** 2)

    def observe(self):
        a = self.nearest()
        dx = wrapped_delta(self.x, a[0], WIDTH)
        dy = wrapped_delta(self.y, a[1], HEIGHT)
        distance = min(1.0, math.hypot(dx, dy) / 400)
        # All state features are bounded around [-1, 1].
        return np.array([self.x / WIDTH * 2 - 1, self.y / HEIGHT * 2 - 1,
                         math.cos(self.heading), math.sin(self.heading),
                         self.vx / 5, self.vy / 5, dx / (WIDTH / 2),
                         dy / (HEIGHT / 2), a[2] / 3, a[3] / 3,
                         distance], dtype=np.float32)

    def step(self, action):
        if self.ended:
            raise RuntimeError('Game ended; call reset()')
        if action < 0 or action >= len(ACTIONS):
            raise ValueError('Invalid action')
        label = ACTIONS[action]
        if 'left' in label:
            self.heading -= 0.15
        if 'right' in label:
            self.heading += 0.15
        if 'thrust' in label:
            self.vx += math.cos(self.heading) * 0.22
            self.vy += math.sin(self.heading) * 0.22
        self.vx, self.vy = np.clip([self.vx * 0.988, self.vy * 0.988], -4.8, 4.8)
        self.x = (self.x + self.vx) % WIDTH
        self.y = (self.y + self.vy) % HEIGHT
        self.cooldown = max(0, self.cooldown - 1)
        if 'fire' in label and self.cooldown == 0:
            self.bullets.append([self.x, self.y, self.vx + math.cos(self.heading) * 9,
                                 self.vy + math.sin(self.heading) * 9, 42])
            self.cooldown = 8
        for asteroid in self.asteroids:
            asteroid[0] = (asteroid[0] + asteroid[2]) % WIDTH
            asteroid[1] = (asteroid[1] + asteroid[3]) % HEIGHT
        for bullet in self.bullets:
            bullet[0] = (bullet[0] + bullet[2]) % WIDTH
            bullet[1] = (bullet[1] + bullet[3]) % HEIGHT
            bullet[4] -= 1
        self.bullets = [b for b in self.bullets if b[4] > 0]
        reward = -0.005  # Discourage wasting time without progress.
        remaining = []
        for asteroid in self.asteroids:
            hit = False
            for bullet in self.bullets:
                if math.hypot(wrapped_delta(asteroid[0], bullet[0], WIDTH),
                              wrapped_delta(asteroid[1], bullet[1], HEIGHT)) < asteroid[4] + 3:
                    self.bullets.remove(bullet)
                    self.hits += 1
                    reward += 5.0
                    hit = True
                    break
            if not hit:
                remaining.append(asteroid)
        self.asteroids = remaining
        while len(self.asteroids) < 5:
            self.asteroids.append(self.new_asteroid())
        collision = any(math.hypot(wrapped_delta(self.x, a[0], WIDTH),
                                   wrapped_delta(self.y, a[1], HEIGHT)) < a[4] + 10
                        for a in self.asteroids)
        if collision:
            reward -= 10.0
        self.steps += 1
        truncated = self.steps >= self.max_steps
        self.ended = collision or truncated
        return self.observe(), reward, collision, truncated, {'hits': self.hits, 'steps': self.steps}


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_SIZE, 128), nn.ReLU(),
                                 nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, len(ACTIONS)))

    def forward(self, x):
        return self.net(x)


def run_game(env, policy, epsilon=0.0, replay=None, learn=None, render=None):
    state = env.reset()
    total = 0.0
    while True:
        if random.random() < epsilon:
            action = random.randrange(len(ACTIONS))
        else:
            with torch.no_grad():
                action = int(policy(torch.tensor(state).unsqueeze(0)).argmax(dim=1).item())
        next_state, reward, terminated, truncated, info = env.step(action)
        if replay is not None:
            # Time-limit truncation is not a true terminal state for bootstrapping.
            replay.append(Transition(state, action, reward, next_state, terminated))
            if learn is not None:
                learn()
        total += reward
        state = next_state
        if render is not None:
            if not render(env, total):
                break
        if terminated or truncated:
            break
    return total, info['hits'], info['steps']


def save_model(path, online, target, optimizer, game, global_steps):
    torch.save({'model': online.state_dict(), 'target': target.state_dict(),
                'optimizer': optimizer.state_dict(), 'game': game,
                'global_steps': global_steps}, path)


def load_model(path, online, target=None, optimizer=None):
    # Load only a checkpoint you created or trust.
    data = torch.load(path, map_location='cpu', weights_only=True)
    online.load_state_dict(data['model'])
    if target is not None:
        target.load_state_dict(data.get('target', data['model']))
    if optimizer is not None and 'optimizer' in data:
        optimizer.load_state_dict(data['optimizer'])
    return data


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = AsteroidsGame(seed=args.seed, max_steps=args.max_steps)
    online, target = QNetwork(), QNetwork()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.0005)
    replay = deque(maxlen=25000)
    checkpoint = Path(args.model)
    start = steps = 0
    if args.resume and checkpoint.exists():
        saved = load_model(checkpoint, online, target, optimizer)
        # Supports both 'game' and legacy 'episode' keys when resuming
        start, steps = int(saved.get('game', saved.get('episode', 0))), int(saved['global_steps'])
        print(f'Resuming after game {start}')
    else:
        print('Starting new model')
    log_path = Path(args.log)
    append = args.resume and log_path.exists() and start > 0
    with log_path.open('a' if append else 'w', newline='') as out:
        writer = csv.writer(out)
        if not append:
            writer.writerow(['game', 'reward', 'hits', 'steps', 'epsilon', 'mean_reward_last_50'])
        recent = deque(maxlen=50)

        def learn():
            nonlocal steps
            steps += 1
            if len(replay) < 1000 or steps % 4:
                return
            batch = random.sample(replay, 64)
            states = torch.tensor(np.stack([t.state for t in batch]))
            actions = torch.tensor([t.action for t in batch], dtype=torch.long)
            rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
            states_next = torch.tensor(np.stack([t.next_state for t in batch]))
            terminal = torch.tensor([t.terminal for t in batch], dtype=torch.float32)
            chosen = online(states).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                next_actions = online(states_next).argmax(1, keepdim=True)
                next_values = target(states_next).gather(1, next_actions).squeeze(1)
                expected = rewards + 0.99 * next_values * (1 - terminal)
            loss = F.smooth_l1_loss(chosen, expected)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
            optimizer.step()
            if steps % 1000 < 4:
                target.load_state_dict(online.state_dict())

        for game in range(start + 1, start + args.games + 1):
            epsilon = max(0.05, 1.0 - steps / 100000)
            reward, hits, elapsed = run_game(env, online, epsilon, replay, learn)
            recent.append(reward)
            mean_reward = sum(recent) / len(recent)
            writer.writerow([game, round(reward, 3), hits, elapsed,
                             round(epsilon, 4), round(mean_reward, 3)])
            if game % 10 == 0 or game == start + 1:
                print(f'Game {game:5d} | reward {reward:8.2f} | hits {hits:3d} | '
                      f'avg50 {mean_reward:8.2f} | epsilon {epsilon:.3f}')
                out.flush()
            if game % 50 == 0:
                save_model(checkpoint, online, target, optimizer, game, steps)
        save_model(checkpoint, online, target, optimizer, start + args.games, steps)
    print(f'Saved: {checkpoint} | training history: {log_path}')


def evaluate(args):
    model = QNetwork()
    if not Path(args.model).exists():
        raise SystemExit('No trained model found. Run train first.')
    load_model(args.model, model)
    model.eval()
    trained, baseline = [], []
    for i in range(args.games):
        trained_env = AsteroidsGame(seed=args.seed + i, max_steps=args.max_steps)
        baseline_env = AsteroidsGame(seed=args.seed + i, max_steps=args.max_steps)
        trained.append(run_game(trained_env, model))
        # Random policy uses fresh games with the same starting seeds.
        baseline.append(run_game(baseline_env, model, epsilon=1.0))
    for label, result in [('trained', trained), ('random', baseline)]:
        print(f'{label:7s}: mean reward={np.mean([x[0] for x in result]):.2f}, '
              f'mean hits={np.mean([x[1] for x in result]):.2f}, '
              f'mean steps survived={np.mean([x[2] for x in result]):.1f}')


def watch(args):
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit('Watch mode requires pygame: python -m pip install pygame') from exc
    if not Path(args.model).exists():
        raise SystemExit('No trained model found. Run train first.')
    policy = QNetwork()
    load_model(args.model, policy)
    policy.eval()
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Asteroids RL: learned policy')
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('consolas', 20)
    closed = False

    def draw(env, reward):
        nonlocal closed
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                closed = True
                return False
        screen.fill((8, 12, 30))
        for a in env.asteroids:
            pygame.draw.circle(screen, (158, 185, 207), (int(a[0]), int(a[1])), int(a[4]), 2)
        for b in env.bullets:
            pygame.draw.circle(screen, (255, 219, 112), (int(b[0]), int(b[1])), 3)
        h = env.heading
        points = [(env.x + 16 * math.cos(h), env.y + 16 * math.sin(h)),
                  (env.x + 12 * math.cos(h + 2.45), env.y + 12 * math.sin(h + 2.45)),
                  (env.x + 12 * math.cos(h - 2.45), env.y + 12 * math.sin(h - 2.45))]
        pygame.draw.polygon(screen, (113, 245, 182), points, 2)
        text = font.render(f'Hit: {env.hits}  Step: {env.steps}  Reward: {reward:.1f}',
                           True, (240, 240, 240))
        screen.blit(text, (15, 12))
        pygame.display.flip()
        clock.tick(args.fps)
        return True

    try:
        for game in range(args.games):
            env = AsteroidsGame(seed=args.seed + game, max_steps=args.max_steps)
            reward, hits, steps = run_game(env, policy, render=draw)
            print(f'Watch game {game + 1}: hits={hits}, steps={steps}, reward={reward:.2f}')
            if closed:
                break
    finally:
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description='Train an original Asteroids-inspired Double DQN agent')
    parser.add_argument('mode', choices=['train', 'evaluate', 'watch'])
    parser.add_argument('--games', type=int, default=None)
    parser.add_argument('--max-steps', type=int, default=600)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', default='asteroids_model.pt')
    parser.add_argument('--log', default='training_results.csv')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fps', type=int, default=45)
    args = parser.parse_args()
    if args.games is None:
        args.games = {'train': 1000, 'evaluate': 30, 'watch': 5}[args.mode]
    if args.games < 1 or args.max_steps < 1 or args.fps < 1:
        parser.error('games, max-steps and fps must be positive')
    {'train': train, 'evaluate': evaluate, 'watch': watch}[args.mode](args)


if __name__ == '__main__':
    main()