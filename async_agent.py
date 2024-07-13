import os
import socketio
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F 
import torch.optim as optim

from mancala import Mancala

from model import MLP_FModel as Model

SLEEP_DEFAULT = 0.02

def cyto_str(state):
    s = state.copy()
    s = s.tolist()
    s = [str(i) for i in s]
    return '_'.join(s)

async def send_node(sio, node, sleep=SLEEP_DEFAULT):
    # add the first node to the tree
    await sio.emit('data', {
        'type': 'add',
        'data': {
            'group': 'nodes',
            'data': {
                'id': cyto_str(node.state),
                'turn': node.turn,
                'done': node.done,
                'value': node.value
            }
        }
    })
    # sleep
    await sio.sleep(sleep)

async def send_root_node(sio, node, sleep=SLEEP_DEFAULT):
    # add the first node to the tree
    await sio.emit('data', {
        'type': 'root_id',
        'data': {
            'id': cyto_str(node.state)
        }
    })
    # sleep
    await sio.sleep(sleep)

async def send_connect_node(sio, parent, child, action, q_value, prior, sleep=SLEEP_DEFAULT/10):
    await sio.emit('data', {
        'type': 'add',
        'data': {
            'group': 'edges',
            'data': {
                'id': f'{cyto_str(parent.state)}_{cyto_str(child.state)}',
                'source': cyto_str(parent.state),
                'target': cyto_str(child.state),
                'action': action,
                'q_value': q_value,
                'prior': prior,
                'num_visits': 0,
            }
        }
    })
    await sio.sleep(sleep)

async def send_select_node(sio, node, sleep=SLEEP_DEFAULT/4):
    await sio.emit('data', {
        'type': 'select',
        'data': {
            'id': cyto_str(node.state)
        }
    })
    await sio.sleep(sleep)

async def send_expand_node(sio, node, sleep=SLEEP_DEFAULT/10):
    await sio.emit('data', {
        'type': 'expand',
        'data': {
            'id': cyto_str(node.state)
        }
    })
    await sio.sleep(sleep)

async def send_update_edge(sio, parent, child, q_value, visits, sleep=SLEEP_DEFAULT):
    await sio.emit('data', {
        'type': 'update',
        'data': {
            'id': f'{cyto_str(parent.state)}_{cyto_str(child.state)}',
            'q_value': q_value,
            'num_visits': visits
        }
    })
    await sio.sleep(sleep)

class Agent():
    def __init__(self, player, state_size, action_size, model=None, device='cpu'):
        self.player = player
        if not model:
            self.f_func = Model(state_size, action_size) # muzero name f
        else:
            self.f_func = model
        self.device = device
        self.sio = None

    async def choose_action(self, state, num_simulations=200, temperature=0.5):
        # predict action probabilities and estimated value of state
        mcts = MCTS(self.player, state, self.f_func, num_simulations, temperature, device=self.device)
        if self.sio:
            # clear tree
            await self.sio.emit('data', {
                'type': 'reset'
            })
            await mcts.set_sio(self.sio)
            await self.sio.sleep(SLEEP_DEFAULT)
        action_probs, value = await mcts.search()

        return int(np.argmax(action_probs)) + 1, action_probs, value

    def set_sio(self, sio):
        self.sio = sio

class MCTS():
    def __init__(self, player, state, f_func, num_simulations, temperature=3, device='cpu'):
        self.root_player = player
        self.state = state
        self.root = Node(state, self.root_player, device=device)
        self.f_func = f_func
        self.num_simulations = num_simulations
        self.temperature = temperature
        self.device = device
        self.sio = None

    async def set_sio(self, sio):
        if not isinstance(sio, socketio.AsyncClient):
            raise Exception('sio must be a socketio.AsyncClient')
        self.sio = sio
        self.root.set_sio(sio)
        return await send_node(self.sio, self.root)

    async def unset_sio(self):
        self.sio = None
        self.root.unset_sio()

    async def search(self):
        if self.sio:
            await send_root_node(self.sio, self.root)
        # selection
        for i in range(self.num_simulations):
            # selection
            node_traversal = await self.root.select()
            selected_node = node_traversal[-1]
            # expansion
            await selected_node.expand(self.f_func, is_root=(i == 0))
            # backpropagation of values through tree
            await self.backpropagate(node_traversal[:-1], selected_node)

            # deselect all
            if self.sio:
                await self.sio.emit('data', {
                    'type': 'deselectall'
                })
                await self.sio.sleep(SLEEP_DEFAULT)

        # compute action probabilities
        action_probabilities = self.compute_search_probabilities()

        # return the action chosen
        return action_probabilities, self.root.value


    def compute_search_probabilities(self):
        temperature = self.temperature
        #visit_counts = np.array([self.root.edges[i]['num_visits'] if i in self.root.edges else 0 for i in range(6) ])
        visit_counts = np.array([edge['num_visits'] for action, edge in self.root.edges.items()])
        #print([ (a, edge['prior'], edge['num_visits']) for a, edge in self.root.edges.items() ])
        #print(self.root.value)
        
        # Adjust the visit counts by the temperature
        if temperature == 0:  # Handle the case of zero temperature
            # With a temperature of 0, select the move with the highest visit count
            action_probabilities = np.zeros_like(visit_counts)
            action_probabilities[np.argmax(visit_counts)] = 1.0
        else:
            # Apply temperature to visit counts
            visit_counts_adjusted = visit_counts ** (1 / temperature)
            # Normalize to create a probability distribution
            action_probabilities = visit_counts_adjusted / visit_counts_adjusted.sum()
        
        # add illegal moves as a 0 probability
        for i in range(6):
            if i not in self.root.edges:
                action_probabilities = np.insert(action_probabilities, i, 0)

        return action_probabilities

    async def backpropagate(self, node_traversal, leaf_node):
        #reverse_traversal = reversed(node_traversal)
        # Reverse the traversal list for backpropagation
        for node, action in zip(node_traversal[::2], node_traversal[1::2]):
            if node is None or isinstance(action, Node):
                print("Error in backpropagation: Invalid node or action.")
                exit(1)

            # Update the visit count
            node.edges[action]['num_visits'] += 1
            current_q_value = node.edges[action]['q_value']

            leaf_value =  leaf_node.value
            if leaf_node.turn != node.turn:
                leaf_value =  -leaf_node.value

            # re-average based on the current simulation
            numerator_q_value = current_q_value * (node.edges[action]['num_visits'] - 1)
            denominator_q_value = node.edges[action]['num_visits']
            node.edges[action]['q_value'] = (numerator_q_value + leaf_value) / denominator_q_value
            if self.sio:
                child_node = node.edges[action]['node']
                q_value = node.edges[action]['q_value']
                visits = node.edges[action]['num_visits']
                if isinstance(q_value, torch.Tensor):
                    q_value = q_value.item()
                await send_update_edge(self.sio, node, child_node, q_value, visits)

            # Update the value estimate
            # Invert the value if the node's turn is not the same as the root player's turn
            #value_update = -leaf_value if node.turn != self.root_player else leaf_value
            #node.value = (node.value * (node.edges[action]['num_visits'] - 1) + value_update) / node.edges[action]['num_visits']

class Node():
    def __init__(self, state, turn, done=False, winner=False, device='cpu'):
        self.state = state
        self.turn = turn
        self.done = done
        self.winner = winner
        self.edges = {}
        self.value = None
        #self.c_p = (1 / np.sqrt(2)) # exploration constant
        #self.c_p = 0
        self.c_p = 0.4
        #self.c_p = 3
        #self.c_p =20
        self.env = Mancala(4)
        self.device=device
        self.sio = None

    def set_sio(self, sio):
        self.sio = sio
        for edge in self.edges.values():
            edge['node'].set_sio(sio)

    def unset_sio(self):
        self.sio = None
        for edge in self.edges.values():
            edge['node'].unset_sio()

    def _calc_ucb_value(self, edge):
        n = edge['num_visits']
        #if n == 0:
        #    return float('inf')

        q = edge.get('q_value', 0)  # Average value of this action, default to 0 if not available
        prior = edge['prior']
        c = self.c_p  # Exploration constant

        total_parent_visits = sum(sibling['num_visits'] for _,sibling in self.edges.items())

        # Calculate exploration bonus u(s, a)
        u = q + (c * prior * (total_parent_visits ** 0.5) / (1 + n))
        return u

    async def select(self):
        if self.sio:
            await send_select_node(self.sio, self)
        if len(self.edges.keys()) == 0:
            return [ self ]
        # select child node with highest UCB1
        #ucbs = [ self.qsa[a].item() + n._calc_bonus() for a,n in enumerate(self.children_nodes) ]
        ucbs = [ (a, self._calc_ucb_value(e)) for a, e in self.edges.items() ]

        # traverse down to child node
        action_chosen = max(ucbs, key=lambda x: x[1])[0]
        max_child = self.edges[action_chosen]['node']
        traversal = await max_child.select()
        return [ self, action_chosen, *traversal ]

    async def expand(self, f_func, is_root=False):
        if self.sio:
            await send_expand_node(self.sio, self)
        if self.done:  # Check if the game is over at this node
            # Terminal node value assignment based on the outcome
            if self.winner == self.turn:
                self.value = -1
            elif self.winner == -self.turn:
                self.value = 1
            else:
                self.value = 0.5  # Draw
            return
        input_state = torch.tensor(self.state, dtype=torch.float32, device=self.device)
        f_func.eval()  # Set the model to evaluation mode
        with torch.no_grad():
            action_probs, val = f_func(input_state.unsqueeze(0))
        action_probs = action_probs.squeeze()
        val = val.squeeze()
        val = val.item()
        if is_root:
            # add dirichlet noise to the root node
            alpha = 0.3
            noise = torch.distributions.dirichlet.Dirichlet(alpha * torch.ones_like(action_probs)).sample()
            epsilon = 0.20
            action_probs = (1 - epsilon) * action_probs + epsilon * noise

        # for testing below
        #val =  self.state[6] - self.state[13] / 48
        #val =  self.state[6]  / 48
        for a, action_prior in enumerate(action_probs):
            self.env.load_state(self.state, self.turn)
            s_prime, turn, done, winner = self.env.step(a + 1)
            node = None
            prior = 0.0
            q_value = 0.0
            if np.array_equal(self.state, s_prime):
                continue
            if np.array_equal(self.state, [1, 0, 4, 1, 0, 0,21, 0, 0, 0, 0, 1, 1,20]):
                print('current turn', self.turn)
                print(self.state)
                print('took action', a, 'received turn', turn)
                print(s_prime)
                print()
            node = Node(s_prime, turn, done, winner, self.device)
            prior = action_prior.item()
            if done:
                if winner == self.turn:
                    q_value = 1.0
                elif winner == -1 * self.turn:
                    q_value = 0
                else:
                    q_value = 0.5
            self.edges[a] = { 
                'prior': prior,
                'num_visits': 0,
                'node': node,
                'q_value': q_value
            }
            if self.sio:
                node.set_sio(self.sio)
                await send_node(self.sio, node, 0.2)
                await send_connect_node(self.sio, self, node, a, q_value, prior)
        # renormalize action probabilities since some actions are not valid
        try:
            total_prior = sum([ e['prior'] for e in self.edges.values() ])
            if total_prior > 0:
                for a, edge in self.edges.items():
                    edge['prior'] /= total_prior
        except Exception as e:
            print(e)
            print(self.edges)
            print(action_probs)
            print(self.state)
            raise

        self.value = val
        
