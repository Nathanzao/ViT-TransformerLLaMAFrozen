from dependencias import instalar_dependencias
instalar_dependencias()

#acima é pra primeira execução do script, para instalar as dependências necessárias

from gsnr import calcular_gsnr
from mutual_knn import medir_mutual_knn

import sys
import copy
import json # salvar o resultado final de cada frente
import os
import time # medir o tempo de cada época
import random # vamos sortear muitas coisas nesse experimento, por exemplo: embaralhar listas
from pathlib import Path # vamos trabalhar com caminhos de arquivos e pastas
pasta_resultados = Path("resultados")
pasta_resultados.mkdir(exist_ok=True)

import numpy as np # embaralhar, acessar rótulos (classificação de cada classe: gatos, arvores, semente A, semente B)...
import pandas as pd # vamos salvar os resultados em arquivos CSV e organizar eles
from matplotlib import pyplot as plt # vamos gerar gráficos com os resultados, tipo: GSNR de cada bloco, acurácia de cada bloco, etc
import torch #mexer com IA: calcular derivadas, usar gpu, ...
from torch import nn # usamos para criar redes neurais. Vamos usar principalmente para transferir as dimensões (são aquelas camadas lineares que ficam antes do bloco Transformer e depois dele)
from torch.utils.data import DataLoader # vamos usar para entregar imagens em lotes. Esses são os mini-batches que a rede neural vai receber. A cada mini-batch, a rede neural vai atualizar os pesos dela
    # batch_size = 16 # vamos entregar 16 imagens por vez para a rede neural
    #shuffle = True # vamos embaralhar as imagens antes de entregar
from torchvision import datasets, transforms # datasets = vamos usar para carregar datasets de imagens. transforms = vamos usar para transformar as imagens, por exemplo: redimensionar, normalizar, etc
from torch.utils.data import Subset # vamos usar para criar subconjuntos de dados. Por exemplo, criar um conjunto de treino e um conjunto de teste a partir do mesmo dataset
import torch.nn.functional as F
import timm # é um biblioteca com Vision Transformers pré-treinados. Vamos usar para obter o DeiT-S/16
import gc #vamos usar o garbage collector para liberar memória da GPU


#                                   Começar as configurações do experimento 

if torch.cuda.is_available():
    DEVICE = torch.device('cuda')
else:
    DEVICE = torch.device('cpu')

    #Modelos
LLAMA_SOURCE = 'huggyllama/llama-7b' #llama que vamos usar
LLAMA_REVISION = '4782ad278652c7c71b72204d462d6d01eaaf7549' #hash do commit do repositório do huggingface que vamos usar. Esse hash é importante para garantir que estamos usando a mesma versão do modelo, mesmo que o repositório seja atualizado no futuro
MODEL_NAME = 'deit_small_patch16_224.fb_in1k' #achar o modelo na biblioteca timm. Esse modelo é o DeiT-S/16 pré-treinado no ImageNet-1k
PRETRAINED_VIT = True #usar o modelo pré-treinado do DeiT-S/16
VARIANTS = ['baseline', 'insert_end', 'auxiliary'] # baseline = vitpuro, insert_end = vit com transformer congelado no último bloco, auxiliary = caminho do vitpuro com os loss do treinamento do insert_end
    
    #Imagens e Batches
IMAGE_SIZE = 224 # tamanho da imagem que vamos usar. O DeiT-S/16 foi treinado com imagens de 224x224 pixels, então vamos usar o mesmo tamanho
BATCH_SIZE = 64 # vamos entregar 64 imagens por vez para a rede neural. Esse é o tamanho do batch
ACCUM_STEPS = 1 # vamos acumular os gradientes a cada 1 batch. Se colocarmos 2, a cada 2 batches, a rede neural vai atualizar os pesos dela
        #Passo a passo com ACCUM_STEPS = 1:
            #Processa 1 batch de 64 imagens.
            #Calcula a perda.
            #Calcula os gradientes com backward().
            #Atualiza os pesos pelo otimizador.
            #Limpa os gradientes antes da próxima atualização.
MAX_STEPS = None 
TRAIN_PER_CLASS = 450 # vamos usar 450 imagens de cada classe para treinar a rede neural. Como o CIFAR-100 tem 100 classes, vamos usar 45000 imagens para treinar
VAL_PER_CLASS = 50 # 50 imagens de cada classe para validar a rede neural. Como o CIFAR-100 tem 100 classes, vamos usar 5000 imagens para validar

    #Gerais
SEED = 42 #semente para gerar números aleatórios. Usamos para garantir que os resultados sejam igauis
EPOCHS = 30 # vamos treinar por 30 épocas. Cada época é uma passagem completa pelo conjunto de dados de treino
LR = 1e-4 # taxa de aprendizado
WEIGHT_DECAY = 0 # vamos considerar os pesos como eles vierem, independente se o valor for alto ou nao.
LAMBDA_INIT = 0.35 #participacao do ramo auxiliar naquela terceira frente
    
    #GSNR
PROBE_N = 32 # usaremos 32 imagens para calcular o GSNR
GSNR_SCOPE = 'all' # vamos calcular o GSNR de todos os blocos do DeiT-S/16 e todos os parâmetros

    #KNN
KNN_N = 512 # vamos usar 512 imagens para calcular a acurácia do KNN
KNN_K = 5 # pegar os 5 vizinhos mais próximos para calcular a acurácia do KNN
        #Exemplo:
            # Vizinhos antes:  10, 22, 35, 40, 81   ->    3 vizinhos são iguais, então a acurácia do KNN é 3/5 = 0.6 = 60%
            # Vizinhos depois: 10, 22, 48, 59, 81   ->    

def seed_everything(seed): #trava a aleatoriedade do experimento, garantindp que os resultados sejam reproduzíveis
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False #evita que a GPU teste algoritmos diferentes a cada execução e gere pequenas variações numéricas.
seed_everything(SEED)

def cleanup(): #liberar memoria
    gc.collect()
    if DEVICE.type == 'cuda': torch.cuda.empty_cache() #libera a memória VRAM reservada em cache pelo PyTorch que nn está sendo usada por nenhum tensor ativo

#                                               Configs do experimento

LAMBDA_MIN = 0.10      # o lambda vai diminuindo, mas nunca passa disso (formula 9 do Bai)
GSNR_BATCHES = 4       # o Bai tira a média em vários batches. Aqui: 4 batches de PROBE_N imagens
CAMADA_LLAMA = 31      # "camada 32" contando a partir de 1. Começa do 0, então é a 31 (a ultima)

# tamanhos da dimensão do ViT-S e do LLaMA-7B. To confiando no Pang aq
DIM_VIT = 384
DIM_LLAMA = 4096
DIM_MLP_LLAMA = 11008
CABECAS_LLAMA = 32

PASTA_DADOS = "dados"
TESTE_MAX = None       # None = usa as 10 mil imagens de teste

# precisão dos calculos: na GPU usa 16 bits pra gastar menos memória
if DEVICE.type == 'cuda' and torch.cuda.is_bf16_supported(): 
    DTYPE = torch.bfloat16
elif DEVICE.type == 'cuda':
    DTYPE = torch.float16
else:
    DTYPE = torch.float32

#def precisao_mista():
#    return torch.autocast(DEVICE.type, dtype=DTYPE, enabled=DEVICE.type == 'cuda')
#eu acredito q o Cluster aguente o Float32 (q seria util inclusive pra eliminar problemas de arredondamento no GSNR), se n eu ativo isso

def num_workers(): # vibecodei essa def pq nao sei trabalhar com cluster
    if hasattr(os, 'sched_getaffinity'):
        cpus = len(os.sched_getaffinity(0)) # CPUs que o cluster liberou pro job
    else:
        cpus = os.cpu_count()
    return min(8, max(0, cpus - 1))

#                                           Dados (CIFAR-100) e criar o vit pre treinado

def criar_vit(pretreinado):
    return timm.create_model(MODEL_NAME, pretrained=pretreinado, num_classes=100)
    #substitui a camada final (originalmente 1000 classes do ImageNet) por uma cabeça de classificação com 100 saídas (para o CIFAR-100)

def carregar_dados():
    # o ViT pré-treinado espera as imagens normalizadas com a média/desvio que ele usou no treino
    config = timm.data.resolve_model_data_config(criar_vit(False))
    media, desvio = config['mean'], config['std']

    transforma_treino = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # CIFAR é 32x32, o ViT quer 224x224
        transforms.RandomHorizontalFlip(),           # vira a imagem na horizontal em 50% das vezes (só no treino)
        transforms.ToTensor(), #converte em formato tensor (C,H,W) e normaliza pra [0,1]
        transforms.Normalize(media, desvio)]) #padroniza cada canal RGB subtraindo a media e dividindo pelo desvio, que é o z-score. Isso ajuda a rede neural a aprender melhor, pq os valores ficam mais próximos de 0 e com desvio padrão 1
    transforma_avaliacao = transforms.Compose([ #Igual ao anterior, porém sem RandomHorizontalFlip(), para que validação, teste e métricas avaliem sempre a imagem original sem distorção aleatória
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(media, desvio)])

    treino_com_flip = datasets.CIFAR100(PASTA_DADOS, train=True, download=True, transform=transforma_treino)
    treino_sem_flip = datasets.CIFAR100(PASTA_DADOS, train=True, download=True, transform=transforma_avaliacao)
    teste = datasets.CIFAR100(PASTA_DADOS, train=False, download=True, transform=transforma_avaliacao)

    # separa 450 de treino e 50 de validação POR CLASSE.
    # A divisão usa sempre a SEED fixa, então é igual em todas as frentes e todas as repetições
    sorteio = np.random.default_rng(SEED)
    rotulos = np.array(treino_com_flip.targets) #converte atributo do CIFAR100 que contém a lista de rótulos (números de 0 a 99) de todas as 50.000 imagens pra um array numpy, pra facilitar a manipulação
    ids_treino, ids_val = [], [] # Inicializa duas listas vazias que vão guardar os índices das imagens de treino e de validação
    for classe in range(100):
        ids = sorteio.permutation(np.where(rotulos == classe)[0]).tolist()
            #rotulos == classe: compara o array inteiro de 50.000 rótulos com o número da classe atual (ex.: 0) e devolve uma máscara de True e False (ex.: [False, True, False, True, ...]).
            #np.where(...)[0]: devolve as posições (índices) onde o valor é True. O [0] no final é obrigatório porque np.where sempre retorna uma tupla de arrays — um por dimensão —, então [0] extrai o array 1D de índices (no CIFAR-100, serão exatamente 500 índices para cada classe).
            #sorteio.permutation(...): pega esses 500 índices e embaralha a ordem deles usando o gerador fixo sorteio (criado com np.random.default_rng(SEED)). Como o gerador é isolado e travado na SEED = 42, o embaralhamento será idêntico em qualquer máquina e em todas as variantes do experimento.
            #.tolist(): converte o array NumPy para uma lista comum do Python, pronta para ser somada (+=) às listas ids_val e ids_treino.

        ids_val += ids[:VAL_PER_CLASS]
        ids_treino += ids[VAL_PER_CLASS:VAL_PER_CLASS + TRAIN_PER_CLASS]
    assert len(set(ids_treino) & set(ids_val)) == 0 # nenhuma imagem pode estar nos dois

    # imagens fixas pras métricas (GSNR e Mutual-KNN), sempre as mesmas
    quantas = max(PROBE_N * GSNR_BATCHES, KNN_N)
    ids_metricas = sorteio.permutation(ids_treino)[:quantas].tolist()
    x_metricas = torch.stack([treino_sem_flip[i][0] for i in ids_metricas])
    y_metricas = torch.tensor([treino_sem_flip[i][1] for i in ids_metricas])

    if TESTE_MAX:
        teste = Subset(teste, range(TESTE_MAX))

    return {'treino': Subset(treino_com_flip, ids_treino),
            'val': Subset(treino_sem_flip, ids_val),
            'teste': teste,
            'x_metricas': x_metricas,
            'y_metricas': y_metricas}

def criar_loader(conjunto, embaralhar=False, semente=0): # cria um DataLoader do PyTorch, que entrega os dados em lotes (batches) para a rede neural. O DataLoader é responsável por embaralhar os dados, dividir em batches e entregar para a rede neural durante o treino e a avaliação
    gerador = torch.Generator().manual_seed(semente) # controla a ordem das imagens
    return DataLoader(conjunto, batch_size=BATCH_SIZE, shuffle=embaralhar, generator=gerador,
                      num_workers=num_workers(), pin_memory=DEVICE.type == 'cuda')

#                               Bloco do LLaMA

class Atencao(nn.Module):
    def __init__(self):
        super().__init__() #chama o construtor do nn.Module, que é a classe base para todos os módulos do PyTorch
        #vamos criar as camadas lineares que vão projetar a entrada x (que tem dimensão DIM_LLAMA) para as dimensões de consulta (q), chave (k) e valor (v), que também têm dimensão DIM_LLAMA. Essas projeções são feitas sem bias, porque o LLaMA original não usa bias nessas camadas. A saída da atenção também é projetada de volta para a dimensão DIM_LLAMA
        self.q_proj = nn.Linear(DIM_LLAMA, DIM_LLAMA, bias=False)
        self.k_proj = nn.Linear(DIM_LLAMA, DIM_LLAMA, bias=False)
        self.v_proj = nn.Linear(DIM_LLAMA, DIM_LLAMA, bias=False)
        self.o_proj = nn.Linear(DIM_LLAMA, DIM_LLAMA, bias=False)

    def forward(self, x):
        B, N, D = x.shape # batch, tokens (197) no DeiT-S/16 de 224x224 são 14 x 14 = 196 patches + 1 token [CLS] = 197, dimensão
        # quebra a dimensão em várias "cabeças"
        q = self.q_proj(x).view(B, N, CABECAS_LLAMA, D // CABECAS_LLAMA).transpose(1, 2)
        k = self.k_proj(x).view(B, N, CABECAS_LLAMA, D // CABECAS_LLAMA).transpose(1, 2)
        v = self.v_proj(x).view(B, N, CABECAS_LLAMA, D // CABECAS_LLAMA).transpose(1, 2)
        saida = F.scaled_dot_product_attention(q, k, v) # calcula o softmax sem mascara, pq o LLaMA não usa máscara de atenção. O softmax é calculado em cada cabeça separadamente, e depois as saídas das cabeças são concatenadas de volta na dimensão original
        return self.o_proj(saida.transpose(1, 2).reshape(B, N, D))
        #cada token da imagem pode olhar para todos os outros 197 tokens (atenção bidirecional, diferente do uso original em texto onde o LLaMA só olha para trás)

class MLP(nn.Module): # o LLaMA usa um tipo chamado SwiGLU. Peguei essa implementação da biblioteca transformers do huggingface, que é a mesma que o LLaMA original usa
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(DIM_LLAMA, DIM_MLP_LLAMA, bias=False)
        self.up_proj = nn.Linear(DIM_LLAMA, DIM_MLP_LLAMA, bias=False)
        self.down_proj = nn.Linear(DIM_MLP_LLAMA, DIM_LLAMA, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class BlocoLlama(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(DIM_LLAMA, eps=1e-6)
        #(RMSN), usada pelo LLaMA no lugar do LayerNorm tradicional (não subtrai a média, apenas reescala pela norma dos valores)
        self.self_attn = Atencao()
        self.post_attention_layernorm = nn.RMSNorm(DIM_LLAMA, eps=1e-6)
        self.mlp = MLP() #Instancia o SwiGLU.

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))     # Arquitetura Pre-Norm + conexão residual: primeiro normaliza x, passa pela atenção e soma o resultado ao x original (x + ...)
        x = x + self.mlp(self.post_attention_layernorm(x)) # Repete o padrão: normaliza o novo x, passa pela MLP e soma com x novamente
        return x

#pra q caralhos to usando esse "revision"?
def arquivo_llama(nome): # baixa do huggingface
    from huggingface_hub import hf_hub_download
    return hf_hub_download(LLAMA_SOURCE, nome, revision=LLAMA_REVISION)

#nao fazia ideia de como carregar o LLaMA, então fui lendo o código do huggingface e pedindo ajuda pra IA. O código original é esse:
def carregar_llama():
    from safetensors import safe_open
    # importa safe_open, que abre arquivos .safetensors permitindo ler um tensor por vez diretamente do disco, sem carregar o arquivo inteiro na RAM
    with open(arquivo_llama('model.safetensors.index.json')) as f:
        onde_esta = json.load(f)['weight_map']

    prefixo = f'model.layers.{CAMADA_LLAMA}.'
    nomes = [n for n in onde_esta if n.startswith(prefixo) or n == 'model.norm.weight']

    pesos = {}
    for arquivo in sorted(set(onde_esta[n] for n in nomes)):
        with safe_open(arquivo_llama(arquivo), framework='pt') as f:
            for n in nomes:
                if onde_esta[n] == arquivo:
                    pesos[n] = f.get_tensor(n)

    bloco = BlocoLlama() #cria instancia com pesos vazios porqnt
    pesos_bloco = {n.replace(prefixo, ''): p for n, p in pesos.items() if n.startswith(prefixo)}
    #percorre todos os pares (nome, tensor) de pesos.items(), filtra só os da camada 31 e usa n.replace(prefixo, '') para remover 'model.layers.31.' do início da chave
    pesos_bloco.pop('self_attn.rotary_emb.inv_freq', None) # é do RoPE, não usamos
    bloco.load_state_dict(pesos_bloco) # da erro se faltar ou sobrar peso (é o que queremos)

    # a ultima camada do LLaMA tem uma normalização depois dela, carrego junto
    norma_final = nn.RMSNorm(DIM_LLAMA, eps=1e-6)
    norma_final.load_state_dict({'weight': pesos['model.norm.weight']})

    llama = nn.Sequential(bloco, norma_final) #eencapsula bloco seguido de norma_final em um único módulo. Chamar llama(x) executa norma_final(bloco(x)) automaticamente
    llama.requires_grad_(False) # CONGELADO: os pesos dele nunca mudam

    return llama

#                           Modelo das 3 frentes (baseline, insert_end, auxiliary)

class Modelo(nn.Module):
    def __init__(self, frente, llama=None):
        super().__init__()
        self.frente = frente
        self.vit = criar_vit(PRETRAINED_VIT)
        if frente != 'baseline':
            # camadas lineares que ajustam a dimensão: 384 -> 4096 -> 384 (essas treinam)
            self.entrada_llama = nn.Linear(DIM_VIT, DIM_LLAMA, bias=False)
            self.saida_llama = nn.Linear(DIM_LLAMA, DIM_VIT, bias=False)
            nn.init.trunc_normal_(self.entrada_llama.weight, std=0.02)
            nn.init.trunc_normal_(self.saida_llama.weight, std=0.02)
            self.llama = llama

    def passar_pelo_llama(self, tokens):
        meio = self.llama(self.entrada_llama(tokens))
        return self.saida_llama(meio), meio

    def classificar(self, tokens):
        return self.vit.forward_head(self.vit.norm(tokens)) # usa o token CLS

    def forward(self, x):
        tokens = self.vit.patch_embed(x)   # corta a imagem em patches 16x16
        tokens = self.vit._pos_embed(tokens) # coloca o CLS e a posição
        tokens = self.vit.patch_drop(tokens)
        tokens = self.vit.norm_pre(tokens)
        tokens = self.vit.blocks(tokens)   # os 12 blocos do ViT

        if self.frente == 'baseline':
            return self.classificar(tokens), None

        if self.frente == 'insert_end': # o LLaMA fica no caminho principal
            depois, _ = self.passar_pelo_llama(tokens)
            return self.classificar(depois), None

        # auxiliary: dois caminhos que dividem o mesmo ViT e a mesma cabeça. Nao fazia ideia de como realizar isso, por isso pedi pra ia.
        saida_principal = self.classificar(tokens)
        if not self.training:
            return saida_principal, None # na inferência o LLaMA nem é usado
        depois, _ = self.passar_pelo_llama(tokens)
        saida_auxiliar = self.classificar(depois)
        return saida_principal, saida_auxiliar

def calcular_lambda(epoca): # epoca começa em 0
    return max(LAMBDA_MIN, LAMBDA_INIT * (EPOCHS - epoca) / EPOCHS)

def calcular_loss(modelo, x, y, lam):
    saida, saida_aux = modelo(x)
    loss = F.cross_entropy(saida, y)
    if saida_aux is not None:
        # formula do Bai: Ltotal = (1 - lambda) * Lmain + lambda * Laux
        loss = (1 - lam) * loss + lam * F.cross_entropy(saida_aux, y)
    return loss, saida

def pesos_que_treinam(modelo): # state_dict sem o LLaMA, pra não salvar 800MB toda vez
    return {nome: p.cpu() for nome, p in modelo.state_dict().items() if not nome.startswith('llama.')}


#                           Métricas GSNR e Mutual-KNN

@torch.no_grad()
def avaliar(modelo, loader):
    modelo.eval()
    total, acertos1, acertos5, soma_loss = 0, 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        saida = modelo(x)
        if isinstance(saida, tuple): # nosso modelo devolve (principal, auxiliar), o ViT do timm não
            saida = saida[0]
        soma_loss += F.cross_entropy(saida.float(), y, reduction='sum').item()
        top5 = saida.topk(5, dim=1).indices
        acertos1 += (top5[:, 0] == y).sum().item()
        acertos5 += (top5 == y[:, None]).any(dim=1).sum().item()
        total += len(y)
    return soma_loss / total, 100 * acertos1 / total, 100 * acertos5 / total

@torch.no_grad()
def imagens_por_segundo(modelo):
    modelo.eval()
    x = torch.randn(BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
    for i in range(25):
        if i == 5: # as primeiras são mais lentas, não conto
            if DEVICE.type == 'cuda': torch.cuda.synchronize()
            inicio = time.time()
        modelo(x)
    if DEVICE.type == 'cuda': torch.cuda.synchronize()
    return 20 * BATCH_SIZE / (time.time() - inicio)





if __name__ == '__main__':
    from treinamento import main
    main(sys.modules[__name__]) # passa esse arquivo (V1) pra main poder usar o que tem aqui
