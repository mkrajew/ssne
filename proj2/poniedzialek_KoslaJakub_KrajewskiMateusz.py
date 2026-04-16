import torch
import pandas as pd
import torch.utils.data as data
import torch.nn as nn
import torchmetrics

device = torch.device("cuda")


df = pd.read_csv("train_data.csv")
dummies = pd.get_dummies(df, dtype=int)

dummies["label"] = 0
dummies.loc[
    (dummies["SalePrice"] >= 100000) & (dummies["SalePrice"] < 350000), "label"
] = 1
dummies.loc[dummies["SalePrice"] >= 350000, "label"] = 2


train_set = dummies.sample(frac=0.8, random_state=200)
val_set = dummies.drop(train_set.index)

# print(f"{len(train_set)=}")
# print(f"{len(val_set)=}")


df_test = pd.read_csv("test_data.csv")
test_set = pd.get_dummies(df_test, dtype=int)


train_dataset = data.TensorDataset(
    torch.from_numpy(train_set.values[:, 1:-1]).float(),
    torch.from_numpy(train_set.values[:, -1]),
)
val_dataset = data.TensorDataset(
    torch.from_numpy(val_set.values[:, 1:-1]).float(),
    torch.from_numpy(val_set.values[:, -1]),
)
test_dataset = data.TensorDataset(
    torch.from_numpy(test_set.values).float(),
    torch.from_numpy(test_set.values[:, -1]),
)

train_data_loader = data.DataLoader(
    train_dataset, batch_size=128, shuffle=True, drop_last=True
)
val_data_loader = data.DataLoader(val_dataset, batch_size=128, shuffle=False)
test_data_loader = data.DataLoader(test_dataset, batch_size=128, shuffle=False)


class MLP(nn.Module):
    def __init__(self, num_inputs, num_hidden1, num_hidden2, num_outputs=3):
        super().__init__()
        self.linear1 = nn.Linear(num_inputs, num_hidden1)
        self.bn1 = nn.BatchNorm1d(num_hidden1)
        self.linear2 = nn.Linear(num_hidden1, num_hidden2)
        self.bn2 = nn.BatchNorm1d(num_hidden2)
        self.linear3 = nn.Linear(num_hidden2, num_outputs)
        self.act_fn = nn.LeakyReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.linear1(x)
        x = self.bn1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = self.bn2(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.linear3(x)
        return x


input_size = train_set.shape[1] - 2
model = MLP(num_inputs=input_size, num_hidden1=64, num_hidden2=32)
model.to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_module = nn.CrossEntropyLoss()


def get_accuracy(model, dataloader):
    correct = 0
    total = 0
    model.eval()  # *********#
    for imgs, labels in dataloader:
        imgs, labels = imgs.to(device), labels.to(device)
        output = model(imgs)
        pred = output.argmax(dim=1)
        correct += (pred == labels).sum()
        total += imgs.shape[0]

    return correct / total


def train_model():
    best_acc = 0
    for epoch in range(100):
        model.train()
        for data_inputs, data_labels in train_data_loader:

            data_inputs = data_inputs.to(device)
            data_labels = data_labels.to(device)

            preds = model(data_inputs)
            loss = loss_module(preds, data_labels.long())

            optimizer.zero_grad()
            loss.backward()

            optimizer.step()
        acc = get_accuracy(model, val_data_loader)
        if acc > best_acc:
            best_acc = acc
            state_dict = model.state_dict()
            torch.save(state_dict, "mlp1.tar")
        print(f"Epoch: {epoch},\tloss: {loss.item():.3},\tval_acc: {acc*100:.3}%")


def eval_model():
    state_dict = torch.load("mlp1.tar")
    model.load_state_dict(state_dict)
    model.eval()
    preds = []
    targets = []

    with torch.no_grad():
        for imgs, labels in val_data_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            output = model(imgs)
            preds.append(output)
            targets.append(labels)

    preds = torch.cat(preds)
    targets = torch.cat(targets)

    num_classes = len(torch.unique(targets))
    accuracy = torchmetrics.Accuracy(
        task="multiclass", num_classes=num_classes, average="none"
    ).to(device)
    per_class_acc = accuracy(preds, targets)
    overall_acc = per_class_acc.mean()

    print(f"Accuracy on test set: {overall_acc:.4f}")
    print(f"Per-class accuracy: {per_class_acc}")


def export_preds():
    state_dict = torch.load("mlp1.tar")
    model.load_state_dict(state_dict)
    model.eval()
    y_pred = []

    with torch.no_grad():
        for data_inputs, data_labels in test_data_loader:

            data_inputs = data_inputs.to(device)
            preds = model(data_inputs)
            preds = preds.argmax(dim=1)
            y_pred.extend(preds.cpu().numpy())

    pd.DataFrame(y_pred).to_csv("pred.csv", index=False, header=None)


if __name__ == "__main__":
    # train_model()
    # eval_model()
    export_preds()
