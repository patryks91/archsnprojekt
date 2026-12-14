"""Reprezentacja grafów i model regresji wyników dockingu."""

import torch
from rdkit import Chem
from torch import nn
from torch.nn import functional as F


def one_hot(value, choices):
    return [float(value == choice) for choice in choices] + [
        float(value not in choices)
    ]


def molecular_graph(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Niepoprawny SMILES: {smiles}")
    atoms = [
        one_hot(atom.GetSymbol(), ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B"))
        + one_hot(atom.GetTotalDegree(), (0, 1, 2, 3, 4))
        + one_hot(atom.GetFormalCharge(), (-2, -1, 0, 1, 2))
        + one_hot(atom.GetTotalNumHs(), (0, 1, 2, 3, 4))
        + one_hot(int(atom.GetChiralTag()), (0, 1, 2))
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
        for atom in molecule.GetAtoms()
    ]
    bonds, sources, targets, reverse = [], [], [], []
    for bond in molecule.GetBonds():
        features = one_hot(
            str(bond.GetBondType()), ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
        )
        features += [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        features += one_hot(int(bond.GetStereo()), (0, 1, 2, 3, 4, 5))
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge = len(bonds)
        bonds.extend([features, features])
        sources.extend([a, b])
        targets.extend([b, a])
        reverse.extend([edge + 1, edge])
    return (
        torch.tensor(atoms, dtype=torch.float32),
        torch.tensor(bonds, dtype=torch.float32).reshape(-1, 14),
        torch.tensor([sources, targets, reverse], dtype=torch.long),
    )


def collate_graphs(batch):
    atoms, bonds, edges, membership, scores = [], [], [], [], []
    atom_offset = bond_offset = 0
    for index, ((atom, bond, edge), score) in enumerate(batch):
        atoms.append(atom)
        bonds.append(bond)
        edges.append(
            edge + edge.new_tensor([[atom_offset], [atom_offset], [bond_offset]])
        )
        membership.append(torch.full((len(atom),), index, dtype=torch.long))
        scores.append(score)
        atom_offset += len(atom)
        bond_offset += len(bond)
    return (
        torch.cat(atoms),
        torch.cat(bonds),
        torch.cat(edges, dim=1),
        torch.cat(membership),
        torch.tensor(scores, dtype=torch.float32),
    )


class DMPNN(nn.Module):
    def __init__(self, atom_dim, bond_dim, hidden_dim=64, depth=3):
        super().__init__()
        self.depth = depth
        self.edge_input = nn.Linear(atom_dim + bond_dim, hidden_dim)
        self.message = nn.Linear(hidden_dim, hidden_dim)
        self.atom_output = nn.Linear(atom_dim + hidden_dim, hidden_dim)
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, atoms, bonds, edges, membership, batch_size):
        source, target, reverse = edges
        initial = F.relu(self.edge_input(torch.cat((atoms[source], bonds), dim=1)))
        messages = initial
        for _ in range(self.depth - 1):
            incoming = messages.new_zeros((len(atoms), messages.shape[1]))
            incoming.index_add_(0, target, messages)
            # Wyłączamy krawędź odwrotną z sumy wiadomości wpadających do atomu źródłowego.
            messages = F.relu(
                initial + self.message(incoming[source] - messages[reverse])
            )
        incoming = messages.new_zeros((len(atoms), messages.shape[1]))
        incoming.index_add_(0, target, messages)
        atom_hidden = F.relu(self.atom_output(torch.cat((atoms, incoming), dim=1)))
        pooled = atom_hidden.new_zeros((batch_size, atom_hidden.shape[1]))
        pooled.index_add_(0, membership, atom_hidden)
        counts = torch.bincount(membership, minlength=batch_size).unsqueeze(1)
        return self.readout(pooled / counts).squeeze(1)
