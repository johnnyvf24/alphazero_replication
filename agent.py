import os
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from mancala import Mancala

class Agent():
    def __init__(self, player, state_size, action_size):
        self.player = player
        self.f_func = Model(state_size, action_size) # muzero name f

    def choose_action(self, state):
        # predict action probabilities and estimated value of state
        mcts = MCTS(self.player, state, self.f_func)
        mcts.search()

        pass

class MCTS():
    def __init__(self, player, state, f_func):
        self.root_player = player
        self.state = state
        self.root = Node(state, self.root_player)
        self.f_func = f_func

    def search(self):
        # selection
        for _ in range(2):
            # selection
            node_traversal = self.root.select()
            selected_node = node_traversal[-1]
            # expansion
            selected_node.expand(self.f_func)
            print(type(node_traversal))
        exit()

class Node():
    def __init__(self, state, turn, done=False, winner=False, prior=0):
        self.state = state
        self.turn = turn
        self.done = done
        self.winner = winner
        self.num_times_visited = 0
        self.children_nodes = []
        self.qsa = None # policy from neural network
        self.prior = prior 
        self.value = None
        self.c_p = (1 / np.sqrt(2)) # exploration constant
        self.env = Mancala(4)

    def select(self):
        self.num_times_visited += 1
        if len(self.children_nodes) == 0:
            return [ self ]

        # select child node with highest UCB1
        ucbs = [ self.qsa[a].item() + n._calc_bonus() for a,n in enumerate(self.children_nodes) ]
        max_child_index = np.argmax(ucbs)
        traversal = self.children_nodes[max_child_index].select()
        return [ self, *traversal ]

    def expand(self, f_func):
        action_probs, val = f_func(self.state)
        self.qsa = action_probs
        for a, action_prior in enumerate(action_probs):
            self.env.load_state(self.state)
            s_prime, turn, done, winner = self.env.step(a + 1)
            if not np.array_equal(self.state, s_prime):
                self.children_nodes.append(Node(s_prime, turn, done, winner, action_prior.item()))
        self.value = val

    def _calc_bonus(self):
        assert self.prior is not None
        return self.c_p * (self.prior / (1 + self.num_times_visited))

class Model(nn.Module):
    def __init__(self, state_size, action_size):
        super(Model, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)

        # define a policy head
        self.policy_head = nn.Linear(64, action_size)

        # define a value head
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        # policy head
        action_logits = self.policy_head(x)
        action_probs = F.softmax(action_logits, dim=0)

        # value head
        state_value = self.value_head(x)

        return action_probs, state_value

