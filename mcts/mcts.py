# mcts/mcts.py
import math
import numpy as np
import torch
from env.mock_env import ACTIONS, heuristic_evaluation
from models.xg_wrapper import compute_xg_from_state

class Node:
    def __init__(self, prior=0.0, to_play=0):
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.Q = 0.0
        self.children = {}
        self.to_play = to_play

    def expand(self, priors, to_play):
        for a, p in priors.items():
            if a not in self.children:
                self.children[a] = Node(prior=p, to_play=to_play)

def select(node, cpuct=1.0):
    best = -1e9
    best_a = None
    best_child = None
    for a, child in node.children.items():
        u = cpuct * child.P * math.sqrt(node.N + 1e-8) / (1 + child.N)
        score = child.Q + u
        if score > best:
            best = score
            best_a = a
            best_child = child
    return best_a, best_child

def backup(path, value):
    # adversarial backup: flip perspective each ply
    sign = 1.0
    for node in reversed(path):
        node.N += 1
        node.W += sign * value
        node.Q = node.W / node.N
        sign *= -1.0

class MCTS:
    def __init__(self, model, sims=80, cpuct=1.0, heuristic_weight=0.4, xg_weight=0.3, device='cpu'):
        self.model = model
        self.sims = sims
        self.cpuct = cpuct
        self.heuristic_weight = heuristic_weight
        self.xg_weight = xg_weight
        self.device = device

    def run(self, root_state_np):
        root_to_play = int(root_state_np[6])
        root = Node(prior=1.0, to_play=root_to_play)

        x = torch.tensor(root_state_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logp, v = self.model(x)
        priors_arr = torch.exp(logp).cpu().numpy()[0]
        priors = {ACTIONS[i]: float(priors_arr[i]) for i in range(len(ACTIONS))}
        root.expand(priors, to_play=1-root_to_play)

        for _ in range(self.sims):
            node = root
            sim_state = root_state_np.copy()
            path = [node]
            done = False

            # selection to leaf
            while node.children and not done:
                a, child = select(node, cpuct=self.cpuct)
                sim_state, _, done = self._sim_step(sim_state, a)
                node = child
                path.append(node)

            # leaf eval: NN + heuristic + xG
            x_leaf = torch.tensor(sim_state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                _, v_leaf = self.model(x_leaf)
            v_nn = float(v_leaf.cpu().numpy()[0])
            h = float(heuristic_evaluation(sim_state))
            try:
                xg = float(compute_xg_from_state(sim_state))
            except Exception:
                xg = 0.0

            alpha = max(0.0, 1.0 - self.heuristic_weight - self.xg_weight)
            combined_v = alpha * v_nn + self.heuristic_weight * h + self.xg_weight * xg

            backup(path, combined_v)

            # expand leaf with its priors for future sims
            with torch.no_grad():
                logp_leaf, _ = self.model(x_leaf)
            priors_leaf_arr = torch.exp(logp_leaf).cpu().numpy()[0]
            priors_leaf = {ACTIONS[i]: float(priors_leaf_arr[i]) for i in range(len(ACTIONS))}
            node.expand(priors_leaf, to_play=int(sim_state[6]))

        counts = {a: child.N for a, child in root.children.items()}
        s = sum(counts.values()) + 1e-8
        pi = {a: counts[a] / s for a in counts}
        return pi

    def _sim_step(self, s_np, action):
        s = s_np.copy()
        ball_x = s[0]
        if action == "PASS_LEFT":
            dx = -3.0
        elif action == "PASS_RIGHT":
            dx = 3.0
        elif action == "DRIBBLE":
            dx = 1.8 if int(s[6]) == 0 else -1.8
        elif action == "SHOOT":
            dx = 6.0 if int(s[6]) == 0 else -6.0
        else:
            dx = 0.0
        ball_x = float(np.clip(ball_x + dx, 0.0, 100.0))
        s[0] = ball_x
        s[6] = 1.0 - s[6]
        reward, done = 0.0, False
        if ball_x >= 95.0:
            reward, done = 1.0, True
        elif ball_x <= 5.0:
            reward, done = -1.0, True
        return s, reward, done
