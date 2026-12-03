import math

import numpy as np
import pennylane as qml
import torch
from torch import nn


def variational_circuit(qubits, layers):
    wires = tuple(range(qubits))

    @qml.qnode(qml.device("default.qubit", wires=wires), interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
        for layer in range(layers):
            for wire in wires:
                qml.RZ(weights[layer, wire, 0], wires=wire)
                qml.RX(weights[layer, wire, 1], wires=wire)
                qml.RY(weights[layer, wire, 2], wires=wire)
            for wire in wires:
                qml.CNOT(wires=[wire, (wire + 1) % qubits])
        return tuple(qml.expval(qml.Z(wire)) for wire in wires)

    return circuit


def feature_map(qubits):
    wires = tuple(range(qubits))

    @qml.qnode(qml.device("default.qubit", wires=wires), interface=None, diff_method=None)
    def circuit(inputs):
        qml.AngleEmbedding(inputs, wires=wires, rotation="Y")
        for wire in wires:
            adjacent = (wire + 1) % qubits
            qml.IsingZZ(inputs[..., wire] * inputs[..., adjacent] / math.pi, wires=[wire, adjacent])
        qml.AngleEmbedding(inputs, wires=wires, rotation="X")
        return qml.state()

    return circuit


class Variational(nn.Module):
    def __init__(self, qubits, layers, classes, hybrid=False):
        super().__init__()
        self.circuit = variational_circuit(qubits, layers)
        self.weights = nn.Parameter(.2 * torch.randn(layers, qubits, 3))
        self.pre = nn.Sequential(nn.Linear(qubits, qubits), nn.Tanh()) if hybrid else nn.Identity()
        self.head = nn.Linear(qubits, classes)
        self.hybrid = hybrid

    def forward(self, inputs):
        angles = self.pre(inputs)
        if self.hybrid:
            angles = angles * math.pi
        measured = torch.stack(self.circuit(angles, self.weights), dim=-1).float()
        return self.head(measured)


def quantum_states(circuit, angles, batch=32, advance=lambda *_: None):
    blocks = []
    for start in range(0, len(angles), batch):
        stop = min(start + batch, len(angles))
        advance(start, len(angles))
        blocks.append(np.asarray(circuit(angles[start:stop]), dtype=np.complex64))
    return np.concatenate(blocks)


def fidelity(left, right, advance=lambda *_: None):
    kernel = np.empty((len(left), len(right)), dtype=np.float64)
    right = right.conj().T
    for start in range(0, len(left), 64):
        advance(start, len(left))
        stop = min(start + 64, len(left))
        kernel[start:stop] = np.clip(np.abs(left[start:stop] @ right) ** 2, 0, 1)
    return kernel


def inspect_circuit(algorithm, qubits, layers, angle):
    if algorithm == "QSVM":
        circuit = feature_map(qubits)
        args = (np.full(qubits, angle),)
    else:
        circuit = variational_circuit(qubits, layers)
        args = (torch.full((qubits,), angle), torch.zeros(layers, qubits, 3))
    specs = qml.specs(circuit)(*args)
    report = specs.resources if hasattr(specs, "resources") else specs["resources"]
    return qml.draw(circuit, level="device")(*args), report

