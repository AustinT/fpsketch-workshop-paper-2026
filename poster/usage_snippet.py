Z = fpsketch.encode_mols(mols, dim=1024)       # numpy, on CPU
Z = torch.from_numpy(Z).float().to("cuda")     # or "mps"
D = Z @ Z.T + 1e-6;  diag = D.diagonal()       # 1e-6 avoids 0/0
K = D / (diag[:, None] + diag[None, :] - D)    # approx. min-max Tanimoto
