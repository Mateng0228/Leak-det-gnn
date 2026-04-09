


if __name__ == "__main__":
    import torch
    from torch_geometric.nn import GCNConv

    edge_index = torch.tensor([[0, 1, 1], [1, 0, 2]], dtype=torch.long)

    x = torch.randn(3, 4)

    conv = GCNConv(4, 2)
    out = conv(x, edge_index)

    print(out)
    