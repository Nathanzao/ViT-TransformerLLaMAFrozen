# GSNR (Gradient Signal-to-Noise Ratio), formulas 2 e 3 do artigo do Bai
# GSNR = (média do gradiente)^2 / variancia do gradiente
# Pra cada peso, olha o gradiente de CADA imagem separada. Se as imagens "concordam", o GSNR é alto.
# Depois tira a média dos pesos de cada bloco do ViT, e a média entre os batches.

import numpy as np
import torch

def calcular_gsnr(modelo, x, y, lam, calcular_loss, precisao_mista, device,
                  imagens_por_batch=32, n_batches=4, escopo='all'):
    # calcular_loss e precisao_mista são funções do V1.py, passo elas como argumento
    # pra esse arquivo não precisar importar o V1 (um importando o outro dá problema)
    estava_treinando = modelo.training
    modelo.train() # precisa estar em train pra frente auxiliar usar os dois caminhos
                   # (não tem dropout nesse modelo, então não muda mais nada)
    if escopo == 'all':
        pesos_por_bloco = [list(b.parameters()) for b in modelo.vit.blocks]
    else: # versão mais barata, olha só a primeira normalização de cada bloco
        pesos_por_bloco = [[b.norm1.weight] for b in modelo.vit.blocks]
    todos = [p for bloco in pesos_por_bloco for p in bloco]

    resultado = np.zeros(len(pesos_por_bloco))
    for b in range(n_batches):
        soma = [torch.zeros_like(p, dtype=torch.float64) for p in todos]
        soma_quadrados = [torch.zeros_like(p, dtype=torch.float64) for p in todos]

        for i in range(b * imagens_por_batch, (b + 1) * imagens_por_batch): # uma imagem por vez
            with precisao_mista():
                loss, _ = calcular_loss(modelo, x[i:i+1].to(device), y[i:i+1].to(device), lam)
            # multiplico por 1024 pra gradiente muito pequeno não virar zero em 16 bits.
            # como o GSNR é uma divisão, o 1024 cancela
            grads = torch.autograd.grad(loss * 1024, todos)
            for j, g in enumerate(grads):
                soma[j] += g.double()
                soma_quadrados[j] += g.double() ** 2

        pos = 0
        for n_bloco, bloco in enumerate(pesos_por_bloco):
            total, quantidade = 0.0, 0
            for _ in bloco:
                media = soma[pos] / imagens_por_batch
                variancia = soma_quadrados[pos] / imagens_por_batch - media ** 2
                gsnr = torch.where(variancia > 0, media ** 2 / variancia, torch.zeros_like(media))
                total += gsnr.sum().item()
                quantidade += gsnr.numel()
                pos += 1
            resultado[n_bloco] += total / quantidade / n_batches

    modelo.train(estava_treinando)
    return resultado
