import os
import json
import asyncio
import socketio
import time
import numpy as np
from mancala import Mancala
from agent import Agent
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import MLP_FModel as Model

def play_agent():
    # use a GPU if available
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    env = Mancala()
    model = Model(14, 6)
    model.to(device)
    # find the newest model in the model's folder
    model_path = './models'
    model_files = os.listdir(model_path)
    model_files = [f for f in model_files if f.endswith('.pth')]
    model_files = sorted(model_files, key=lambda x: int(x.split('_')[0]))
    if len(model_files) > 0:
        model.load_state_dict(torch.load(f'{model_path}/{model_files[-1]}'))
        print(f"Loaded model {model_files[-1]}")
    agent = Agent(1, 14, 6, model, device)
    # eval the agent
    s, turn, done, _ = env.reset()
    env.render()
    while not done:
        if turn == -1:
            action = None
            # human pick action
            while action is None:
                action = input("Please choose an action between 1 and 6:")
                if action == 'q':
                    break
                try:
                    action = int(action)
                    if action < 1 or action > 6:
                        action = None
                except:
                    action = None
        else:
            input_s = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
            action, action_probs, value = agent.choose_action(s, 2000, 0)
            model.eval()  # Set the model to evaluation mode
            with torch.no_grad():
                raw_p, raw_v = agent.f_func(input_s)
            raw_p = raw_p.squeeze().tolist()
            print(f"AI thinks it has a {value} chance of winning.")
            print("probability distribution:", action_probs)
            print("raw probabilities:", raw_p)
        if action == 'q':
            break
        s_prime, turn, done, winner = env.step(action)
        s = s_prime
        env.render()
        time.sleep(2)
    return

def main():
    play_agent()

if __name__ == "__main__":
    main()

