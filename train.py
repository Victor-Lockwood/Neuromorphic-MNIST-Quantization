import torch
import torch.nn as nn
import data_setup
import snn_model
import gc
import time
import csv
import numpy as np
import random

from sklearn.metrics import precision_recall_fscore_support, accuracy_score

def main(device):
    csv_path_mnist_encoded = "data/results_mnist_encoded.csv"
    csv_path_mnist_nonencoded = "data/results_mnist_nonencoded.csv"
    csv_path_fashion_encoded = "data/results_fashion_encoded.csv"
    csv_path_fashion_nonencoded = "data/results_fashion_nonencoded.csv"

    train_loader_mnist, test_loader_mnist = data_setup.setup_mnist()
    train_loader_fashion, test_loader_fashion = data_setup.setup_fashion()

    # Temporal resolution
    step_set = [1, 2, 3, 4, 5, 6, 7, 8]

    # Network capacity (hidden size)
    hidden_sizes = [2, 4, 8, 16, 32, 64, 128, 256]

    num_epochs = 20

    # For the CSV
    fields = ['hidden_size', 'num_steps', 'total_training_time', 'avg_train_time',
              'final_train_accuracy', 'final_train_precision', 'final_train_recall', 'final_train_f1', 'epoch_of_convergence', 'accuracy_of_convergence',
              'final_test_accuracy', 'final_test_precision', 'final_test_recall', 'final_test_f1']

    write_headers(csv_path_mnist_encoded, fields)
    write_headers(csv_path_mnist_nonencoded, fields)
    write_headers(csv_path_fashion_encoded, fields)
    write_headers(csv_path_fashion_nonencoded, fields)

    for step in step_set:
        for hidden in hidden_sizes:
            # I can probably just reassign the model to a new object every time, but I don't want to risk it
            model_mnist_encoded = snn_model.SpikingNeuralNet(28 * 28, hidden, 10)
            train_configuration(train_loader_mnist, test_loader_mnist, step, hidden, num_epochs, device, model_mnist_encoded,
                                csv_path_mnist_encoded, is_mnist=True, is_encoded=True)

            model_mnist_nonencoded = snn_model.SpikingNeuralNet(28 * 28, hidden, 10)
            train_configuration(train_loader_mnist, test_loader_mnist, step, hidden, num_epochs, device, model_mnist_nonencoded,
                                csv_path_mnist_nonencoded, is_mnist=True, is_encoded=False)

            model_fashion_encoded = snn_model.SpikingNeuralNet(28 * 28, hidden, 10)
            train_configuration(train_loader_fashion, test_loader_fashion, step, hidden, num_epochs, device, model_fashion_encoded,
                                csv_path_fashion_encoded, is_mnist=False, is_encoded=True)

            model_fashion_nonencoded = snn_model.SpikingNeuralNet(28 * 28, hidden, 10)
            train_configuration(train_loader_fashion, test_loader_fashion, step, hidden, num_epochs, device, model_fashion_nonencoded,
                                csv_path_fashion_nonencoded, is_mnist=False, is_encoded=False)

def write_headers(csv_path, fields):
    with open(csv_path, mode="w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(fields)


def train_configuration(train_loader, test_loader, num_steps, hidden_size, num_epochs, device, model: snn_model.SpikingNeuralNet, csv_path, lr=5e-4, is_mnist=True, is_encoded=True):
    print(f"------ TRAINING FOR CONFIG WITH HIDDEN SIZE = {hidden_size} AND NUM STEPS = {num_steps} ------")
    print(f"------ IS MNIST: {is_mnist}, IS ENCODED: {is_encoded} ")

    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr) # No learning rate was specified in the paper, using tutorial lr

    total_time = 0
    epoch_accuracies = []
    epoch_precisions = []
    epoch_recalls = []
    epoch_f1s = []

    csv_entry = [hidden_size, num_steps]

    for epoch in range(num_epochs):
        predicted_labels, ground_truth_labels = [], []

        epoch_loss = 0
        batch_num = 0

        model.train()
        start = time.time()
        for data, targets in train_loader:
            optimizer.zero_grad()

            data = data.to(device)
            targets = targets.to(device)

            logits = run_model(model, data, num_steps, is_mnist, is_encoded)

            batch_loss = loss(logits, targets)
            epoch_loss += batch_loss.item()

            predicted_labels.extend(logits.argmax(dim=1).detach().cpu())
            ground_truth_labels.extend(targets.detach().cpu())

            batch_loss.backward()
            optimizer.step()

            batch_num += 1


        epoch_time = time.time() - start

        train_accuracy = accuracy_score(ground_truth_labels, predicted_labels)
        train_precision, train_recall, train_f1, _ = precision_recall_fscore_support(ground_truth_labels, predicted_labels, average="macro", zero_division=0)

        epoch_accuracies.append(train_accuracy)
        epoch_precisions.append(train_precision)
        epoch_recalls.append(train_recall)
        epoch_f1s.append(train_f1)

        print("", end=f"\rEpoch {epoch} avg train loss: {epoch_loss / len(train_loader):.4f}.  Train time: {epoch_time:.4f}.  Train accuracy: {train_accuracy:.4f}")
        total_time += epoch_time

    avg_time_epoch = total_time / num_epochs
    print(f"\nAvg epoch time: {avg_time_epoch:.4f}")
    print(f"Total epoch train time: {total_time:.4f}")

    test_loss = 0


    with torch.no_grad():
        predicted_labels, ground_truth_labels = [], []

        model.eval()
        for data, targets in test_loader:
            data = data.to(device)
            targets = targets.to(device)

            logits = run_model(model, data, num_steps, is_mnist, is_encoded)
            test_loss += loss(logits, targets).item()

            predicted_labels.extend(logits.argmax(dim=1).detach().cpu())
            ground_truth_labels.extend(targets.detach().cpu())

    test_accuracy = accuracy_score(ground_truth_labels, predicted_labels)
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(ground_truth_labels, predicted_labels, average='macro', zero_division=0)

    csv_entry.append(total_time)
    csv_entry.append(avg_time_epoch)
    csv_entry.append(epoch_accuracies[-1])
    csv_entry.append(epoch_precisions[-1])
    csv_entry.append(epoch_recalls[-1])
    csv_entry.append(epoch_f1s[-1])

    for idx, acc in enumerate(epoch_accuracies):
        # Guaranteed to get at least the last accuracy
        if acc >= .99 * epoch_accuracies[-1]:
            csv_entry.append(idx)
            csv_entry.append(acc)
            break

    csv_entry.append(test_accuracy)
    csv_entry.append(test_precision)
    csv_entry.append(test_recall)
    csv_entry.append(test_f1)

    with open(csv_path, mode="a", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(csv_entry)

    print(f"Final test accuracy for hidden size {hidden_size} and num steps {num_steps}: {test_accuracy:.4f}\n")
    print("-- Additional Statistics (Macro Averages) --")
    print(f"Final train precision: {epoch_precisions[-1]:.4f}\tFinal train recall: {epoch_recalls[-1]:.4f}\tFinal train F1: {epoch_f1s[-1]:.4f}")
    print(f"Final test precision: {test_precision:.4f}\tFinal test recall: {test_recall:.4f}\tFinal test F1: {test_f1:.4f}")

    if test_accuracy >= .9:
        if is_mnist and is_encoded:
            save_path = f'data/mnist-encoded-checkpoint-{hidden_size}-{num_steps}.tar'
        elif is_mnist:
            save_path = f'data/mnist-nonencoded-checkpoint-{hidden_size}-{num_steps}.tar'
        elif is_encoded:
            save_path = f'data/fashion-encoded-checkpoint-{hidden_size}-{num_steps}.tar'
        else:
            save_path = f'data/fashion-nonencoded-checkpoint-{hidden_size}-{num_steps}.tar'

        torch.save({
                        'model_state_dict': model.state_dict(),
                        'hidden_size': hidden_size,
                        'num_steps': num_steps
                        }, save_path)
        print(f"Model reached at least 90% test accuracy, saving to {save_path}")

    print("------")

    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


def run_model(model, data, num_steps, is_mnist, is_encoded):

    if is_mnist and is_encoded:
        spike_train = data_setup.binary_threshold_encoding(data, num_steps=num_steps)
    elif is_mnist:
        spike_train = data_setup.gen_spikes_nonencoded(data, num_steps)
    elif is_encoded:
        spike_train = data_setup.binary_threshold_encoding(data, num_steps=num_steps, mu=0.2860, std=0.3530)
    else:
        spike_train = data_setup.gen_spikes_nonencoded(data, num_steps)

    spike_record, membrane_record = model(spike_train)
    logits = membrane_record[-1]

    return logits


if __name__ == "__main__":
    # NOTE: This code was run on CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {device}")

    seed = 42

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if device == "cuda":
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    main(device)