import pandas as pd
import torch.nn as nn
import torch.utils.data as data
import torch
import numpy as np


class MLP(nn.Module):
    def __init__(self, num_inputs, num_hidden1, num_hidden2, num_outputs):
        super().__init__()
        self.linear1 = nn.Linear(num_inputs, num_hidden1)
        self.act_fn = nn.LeakyReLU()
        self.linear2 = nn.Linear(num_hidden1, num_hidden2)
        self.linear3 = nn.Linear(num_hidden2, num_outputs)

    def forward(self, x):
        x = self.linear1(x)
        x = self.act_fn(x)
        x = self.linear2(x)
        x = self.act_fn(x)
        x = self.linear3(x)
        return x

df = pd.read_csv("data.csv", delimiter=",")
df = df.drop(columns=["instant", "dteday", "casual", "registered"])

eval_df = pd.read_csv("evaluation_data.csv")
eval_df = eval_df.drop(columns=["dteday"])

train=df.sample(frac=0.8,random_state=200)
test=df.drop(train.index)

train_dataset = data.TensorDataset(torch.from_numpy(train.values[:,:-1]).float(),torch.from_numpy(train.values[:,-1]))
test_dataset = data.TensorDataset(torch.from_numpy(test.values[:,:-1]).float(),torch.from_numpy(test.values[:,-1]))
eval_dataset = data.TensorDataset(torch.from_numpy(eval_df.values).float(),torch.from_numpy(eval_df.values[:,-1]))

train_data_loader = data.DataLoader(train_dataset, batch_size=128, shuffle=True, drop_last=True)
test_data_loader = data.DataLoader(test_dataset, batch_size=128, shuffle=False)
eval_data_loader = data.DataLoader(eval_dataset, batch_size=128, shuffle=False)
input_size = train.shape[1]-1

model = MLP(num_inputs=input_size, num_hidden1=64, num_hidden2=32, num_outputs=1)
device = torch.device("cuda") 
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr = 0.01)
loss_module = nn.L1Loss()


def train_model():
    model.train() 

    for epoch in range(200):
        for data_inputs, data_labels in train_data_loader:

            data_inputs = data_inputs.to(device)
            data_labels = data_labels.to(device)

            preds = model(data_inputs)
            preds = preds.squeeze(dim=1)

            loss = loss_module(preds, data_labels.float())

            optimizer.zero_grad() 
            loss.backward()

            optimizer.step()
        print(f"Epoch: {epoch}, loss: {loss.item():.3}")


    state_dict = model.state_dict()
    torch.save(state_dict, "mlp3.tar")


def eval_model():
    state_dict = torch.load("mlp3.tar")
    model.load_state_dict(state_dict)
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for data_inputs, data_labels in test_data_loader:

            data_inputs, data_labels = data_inputs.to(device), data_labels.to(device)
            preds = model(data_inputs)
            preds = preds.squeeze(dim=1).round().int()
            y_true.extend(data_labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    
    score = rmsle(y_true, y_pred)
    print(f'RMSLE on testing set: {score:.4f}')


def export_eval():
    state_dict = torch.load("mlp3.tar")
    model.load_state_dict(state_dict)
    model.eval()
    y_pred = []

    with torch.no_grad():
        for data_inputs, data_labels in eval_data_loader:

            data_inputs = data_inputs.to(device)
            preds = model(data_inputs)
            preds = preds.squeeze(dim=1).round().int()
            y_pred.extend(preds.cpu().numpy())
    
    pd.DataFrame(y_pred).to_csv("poniedzialek_Kosla_Krajewski.csv", index=False, header=None)



def rmsle(y_true,y_pred):
    n = len(y_true)
    msle = np.mean([(np.log(max(y_pred[i],0) + 1) - np.log(y_true[i] + 1)) ** 2.0 for i in range(n)])
    return np.sqrt(msle)


if __name__ == "__main__":
    # train_model()
    eval_model()
    # export_eval()
