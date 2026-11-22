# https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_5.html

import snntorch as snn

import torch
import torch.nn as nn


class SpikingNeuralNet(nn.Module):
    def __init__(self, num_inputs, num_hidden, num_outputs, beta=0.95):
        super().__init__()

        self.fc1 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(num_inputs, num_hidden),
            nn.ReLU()
        )
        self.lif = snn.Leaky(beta=beta)
        self.out_fc = nn.Linear(num_hidden, num_outputs)
        self.out_lif = snn.Leaky(beta=beta)


    def forward(self, x_in):
        mem = self.lif.init_leaky()
        mem_out = self.out_lif.init_leaky()

        spk_out_rec = []
        mem_out_rec = []

        for x in x_in:
            current = self.fc1(x)
            spk, mem = self.lif(current, mem)

            current_out = self.out_fc(spk)
            spk_out, mem_out = self.out_lif(current_out, mem_out)

            spk_out_rec.append(spk_out)
            mem_out_rec.append(mem_out)

        return torch.stack(spk_out_rec, dim=0), torch.stack(mem_out_rec, dim=0)