# Mutual-KNN: pra cada imagem, pega os k vizinhos mais próximos em duas representações
# diferentes e vê quantos vizinhos se repetem (1 = todos iguais, perto de 0 = nada a ver)

import torch
import torch.nn.functional as F

def mutual_knn(a, b, k):
    # a e b: (imagens, dimensão). As dimensões de a e b podem ser diferentes
    def vizinhos(z):
        z = F.normalize(z.float(), dim=1)
        parecido = z @ z.T                    # similaridade de cosseno entre todas as imagens
        parecido.fill_diagonal_(-float('inf'))  # a imagem não conta como vizinha dela mesma
        return parecido.topk(k, dim=1).indices
    va, vb = vizinhos(a), vizinhos(b)
    iguais = (va[:, :, None] == vb[:, None, :]).any(dim=2)
    return iguais.float().mean().item()

@torch.no_grad()
def medir_mutual_knn(modelo, x, precisao_mista, device, n_imagens=512, k=5, batch_size=64):
    # compara a representação ANTES do LLaMA com a de DEPOIS
    # (só funciona nas frentes que tem LLaMA: insert_end e auxiliary)
    estava_treinando = modelo.training
    modelo.eval()
    antes, depois_llama, depois_linear = [], [], []
    for lote in x[:n_imagens].split(batch_size):
        with precisao_mista():
            v = modelo.vit
            tokens = v.blocks(v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(lote.to(device))))))
            saida, meio = modelo.passar_pelo_llama(tokens)
        antes.append(tokens.float().mean(dim=1).cpu()) # média dos tokens = 1 vetor por imagem
        depois_llama.append(meio.float().mean(dim=1).cpu())
        depois_linear.append(saida.float().mean(dim=1).cpu())
    modelo.train(estava_treinando)
    antes = torch.cat(antes)
    return (mutual_knn(antes, torch.cat(depois_llama), k),   # logo na saida do LLaMA (4096)
            mutual_knn(antes, torch.cat(depois_linear), k))  # depois da linear de volta (384)
