import os
import time
import numpy as np
from mancala import Mancala
from agent import Agent

def train_agent(num_episodes=10000):
    print(f"Training agent for {num_episodes} episodes")
    env = Mancala(4)
    agent0 = Agent(1, state_size=14, action_size=6)
    agent1 = Agent(-1, state_size=14, action_size=6)
    for i in range(num_episodes):
        s, _, done, _ = env.reset()

        while not done:
            action = agent0.choose_action(s) 
            action = np.random.randint(6) + 1
            s_prime, turn, done, winner = env.step(action)
            exit()
            if turn == 1:
                agent0.choose_action(s_prime)
            else:
                agent1.choose_action(s_prime)
            env.render()

        exit()
        print(f"Game {i} complete")


if __name__ == '__main__':
    train_agent(1000)

    
