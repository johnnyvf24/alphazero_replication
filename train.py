import os
import json
import asyncio
import socketio
import time
import numpy as np
from mancala import Mancala
from async_agent import Agent
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import MLP_FModel as Model

async def train_agent(num_episodes=100000, sio=None):
    # use a GPU if available
    #device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")

    print(f"Training agent for {num_episodes} episodes")
    env = Mancala(6)
    model = Model(14, 6)
    model.to(device)
    # find the newest model in the model's folder
    model_path = './models'
    model_files = os.listdir(model_path)
    model_files = [f for f in model_files if f.endswith('.pth')]
    model_files = sorted(model_files, key=lambda x: int(x.split('_')[0]))
    start_episode = 0
    if len(model_files) > 0:
        start_episode = int(model_files[-1].split('_')[0]) + 1
        model.load_state_dict(torch.load(f'{model_path}/{model_files[-1]}'))
        print(f"Loaded model {model_files[-1]}")
    agent0 = Agent(1, 14, 6, model, device)
    agent1 = Agent(-1, 14, 6, model, device)
    #if isinstance(sio, socketio.AsyncClient):
    #    agent0.set_sio(sio)
    data = []
    batch_size = 128
    max_replay_buffer_size = 1000
    def custom_criterion_policy(output, target):
        return -torch.sum(target * torch.log(output + 1e-9)) / output.size(0)

    #criterion_policy = nn.CrossEntropyLoss()  # Since policy is a softmax output
    criterion_policy = custom_criterion_policy
    #criterion_value = nn.BCELoss()  # Since value is a sigmoid output
    criterion_value = nn.MSELoss()
    #lambda_lr = lambda episode: max(0.95** (episode // 300),0.001)
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    #scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_lr)
    for i in range(start_episode, num_episodes):
        #print(f"Starting game {i}")
        s, turn, done, _ = env.reset()

        episode_data = []
        winner = None
        while not done:
            if turn == 1:
                action, action_probs, _ = await agent0.choose_action(s)
                # sleep async
                #await asyncio.sleep(1000)
            else:
                action, action_probs, _ = await agent1.choose_action(s)
            episode_data.append((s.copy(), action_probs, turn))
            s_prime, turn, done, winner = env.step(action, True)
            s = s_prime

        z = 0.5
        if winner == 1:
            z = 1
        elif winner == -1:
            z = 0

        for s, action_probs, turn in episode_data:
            if turn == 1:
                data.append([s, action_probs, z])
            elif turn == -1:
                data.append([s, action_probs, 1-z])

        if i % 4 == 0 and len(data) > batch_size:
            model.train()
            print(f"Game {i} complete")
            print(f"Training agent")
            for param_group in optimizer.param_groups:
                print("Current learning rate is: {}".format(param_group['lr']))
            # trim data to max_replay_buffer_size
            if len(data) > max_replay_buffer_size:
                data = data[-max_replay_buffer_size:]

            # randomly sample a batch_size of moves
            batch = np.random.choice(len(data), batch_size)
            batch = [(data[i][0].astype(np.float32), data[i][1].astype(np.float32), float(data[i][2]))  for i in batch]

            states = torch.tensor([b[0] for b in batch], device=device)
            target_policies = torch.tensor([b[1] for b in batch], device=device)
            target_values = torch.tensor([b[2] for b in batch], device=device)

            # Forward pass
            predicted_policies, predicted_values = model(states)
            predicted_policies = F.softmax(predicted_policies, dim=1)
            predicted_values = F.sigmoid(predicted_values).squeeze()
            
            # Compute the loss
            loss_policy = criterion_policy(predicted_policies, target_policies)
            loss_value = criterion_value(predicted_values, target_values)
            loss = loss_policy + (1.5) * loss_value
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            # Update learning rate
            optimizer.step()           
            print('Loss: {:.4f}'.format(loss.item()))

        if i % 300 == 0 and i != 0:
            # eval the agent
            s, turn, done, _ = env.reset()
            env.render()
            while not done:
                if turn == -1:
                    action = None
                    # randomly pick an action
                    action = np.random.choice(6) + 1
                else:
                    input_s = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                    action, action_probs, value = await agent0.choose_action(s, 100, 0)
                    with torch.no_grad():
                        raw_p, raw_v = agent0.f_func(input_s)
                    raw_p = raw_p.squeeze().tolist()
                    print(f"AI thinks it has a {value} chance of winning.")
                    print("probability distribution:", action_probs)
                    print("raw probabilities:", raw_p)
                    time.sleep(2)
                if action == 'q':
                    break
                s_prime, turn, done, winner = env.step(action)
                s = s_prime
                env.render()
                if s[6] > 37 or s[13] == 37:
                    print("Game guaranteed to be won by a player. Early termination")
                    break

            if i % 100 == 0 and i != 0:
                torch.save(model.state_dict(), f'./models/{i}_model.pth')

    torch.save(model.state_dict(), './models/final_model.pth')
    return


async def setup_socket_handlers(sio):
    @sio.on('connect')
    async def on_connect():
        print('connected to server')
        # catch sigterm signal
        try:
            await train_agent(1000000, sio)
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
    await sio.connect(f"http://localhost:3000", transports=['websocket'])

    print('sid is', sio.sid)
    await sio.wait()
    

if __name__ == "__main__":
    asyncio.run(main())
