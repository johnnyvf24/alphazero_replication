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

async def async_user_input(prompt):
    loop = asyncio.get_event_loop()
    future = loop.run_in_executor(None, input, prompt)
    return await future

async def play_agent(sio=None):
    # use a GPU if available
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    env = Mancala(4)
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
    #if isinstance(sio, socketio.AsyncClient):
    #    agent.set_sio(sio)
    # eval the agent
    s, turn, done, _ = env.reset()
    env.render()
    while not done:
        if turn == 1:
            action = None
            # randomly pick an action
            #action = np.random.choice(6) + 1
            # human pick action
            while action is None:
                action = await async_user_input("Please choose an action between 1 and 6:")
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
            action, action_probs, value = await agent.choose_action(s, 40, 0)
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


async def setup_socket_handlers(sio):
    @sio.on('connect')
    async def on_connect():
        print('connected to server')
        # catch sigterm signal
        try:
            await play_agent(sio)
        except KeyboardInterrupt:
            print('caught keyboard interrupt, quitting')
            await sio.disconnect()
            exit(0)

    @sio.on('disconnect')
    async def on_disconnect():
        print('disconnected from server')

async def main():
    print('connecting to socket server')
    sio = socketio.AsyncClient()
    await setup_socket_handlers(sio)
    await sio.connect(f"http://localhost:3000")

    print('sid is', sio.sid)
    await sio.wait()
    

if __name__ == "__main__":
    asyncio.run(main())

