import torch
import torch.nn as nn
import data_setup
import snn_model
import gc

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = data_setup.setup_mnist()

    # Temporal resolution
    step_set = [1, 2, 3, 4, 5, 6, 7, 8]

    # Network capacity (hidden size)
    hidden_sizes = [2, 4, 8, 16, 32, 64, 128, 256]

    num_epochs = 20

    for step, hidden in zip(step_set, hidden_sizes):
        model = snn_model.SpikingNeuralNet(28 * 28, hidden, 10)
        train_configuration(train_loader, test_loader, step, hidden, num_epochs, device, model)



def train_configuration(train_loader, test_loader, num_steps, hidden_size, num_epochs, device, model: snn_model.SpikingNeuralNet, lr=5e-4):
    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr) # No learning rate was specified in the paper, using tutorial lr

    for epoch in range(num_epochs):

        epoch_loss = 0
        batch_num = 0

        model.train()
        print("")
        for data, targets in train_loader:
            optimizer.zero_grad()

            data = data.to(device)
            targets = targets.to(device)

            spike_train = data_setup.binary_threshold_encoding(data, num_steps=num_steps)
            spike_record, membrane_record = model(spike_train)

            batch_loss = loss(membrane_record[-1], targets)
            epoch_loss += batch_loss.item()

            batch_loss.backward()
            optimizer.step()

            batch_num += 1

            print("", end=f"\rEpoch {epoch}, batch {batch_num}, loss {batch_loss.item()}")

            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        print(f"Epoch train loss: {epoch_loss / len(train_loader)}\n")



if __name__ == "__main__":
    torch.manual_seed(42)
    main()