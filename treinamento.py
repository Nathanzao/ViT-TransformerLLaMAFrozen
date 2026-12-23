# Treinamento, análise e main. Não roda esse arquivo direto: roda o V1.py
# Tudo que começa com "v1." vem do V1.py (configurações, modelo, dados...)

import argparse
import copy
import json
import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import timm
import torch
from torchvision import datasets

from gsnr import calcular_gsnr
from mutual_knn import medir_mutual_knn


# ------------------------------------------------------------------------------------------ #
# Treinamento
# ------------------------------------------------------------------------------------------ #

def treinar_frente(v1, frente, seed, dados, llama, pasta):
    arquivo_final = pasta / f'{frente}_final.json'
    if arquivo_final.exists():
        print(frente, 'já foi treinada (apague a pasta se quiser rodar de novo)')
        return

    v1.seed_everything(seed) # assim as 3 frentes começam com o mesmo ViT e a mesma cabeça
    modelo = v1.Modelo(frente, llama).to(v1.DEVICE)

    treinaveis = [p for p in modelo.parameters() if p.requires_grad]
    otimizador = torch.optim.AdamW(treinaveis, lr=v1.LR, weight_decay=v1.WEIGHT_DECAY)
    agendador = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=v1.EPOCHS) # o Bai usa cosseno
    scaler = torch.amp.GradScaler('cuda', enabled=v1.DTYPE == torch.float16) # só precisa em float16

    historico, metricas = [], []
    melhor_val, primeira_epoca = -1.0, 0

    # se já tinha começado antes, continua de onde parou
    arquivo_ultimo = pasta / f'{frente}_ultimo.pt'
    if arquivo_ultimo.exists():
        salvo = torch.load(arquivo_ultimo, map_location='cpu', weights_only=False) # arquivo nosso
        modelo.load_state_dict(salvo['modelo'], strict=False)
        otimizador.load_state_dict(salvo['otimizador'])
        agendador.load_state_dict(salvo['agendador'])
        scaler.load_state_dict(salvo['scaler'])
        historico, metricas = salvo['historico'], salvo['metricas']
        melhor_val, primeira_epoca = salvo['melhor_val'], salvo['epoca']
        print('Continuando', frente, 'a partir da época', primeira_epoca + 1)

    def salvar_metricas(epoca):
        lam_metrica = v1.calcular_lambda(max(epoca - 1, 0))
        gsnr = calcular_gsnr(modelo, dados['x_metricas'], dados['y_metricas'], lam_metrica,
                             v1.calcular_loss, v1.precisao_mista, v1.DEVICE, v1.PROBE_N, v1.GSNR_BATCHES, v1.GSNR_SCOPE)
        knn_llama, knn_linear = (np.nan, np.nan)
        if frente != 'baseline':
            knn_llama, knn_linear = medir_mutual_knn(modelo, dados['x_metricas'], v1.precisao_mista, v1.DEVICE,
                                                     v1.KNN_N, v1.KNN_K, v1.BATCH_SIZE)
        for bloco, valor in enumerate(gsnr):
            metricas.append({'frente': frente, 'seed': seed, 'epoca': epoca, 'bloco': bloco,
                             'gsnr': valor, 'knn_llama': knn_llama, 'knn_linear': knn_linear})
        pd.DataFrame(metricas).to_csv(pasta / f'{frente}_metricas.csv', index=False)

    if primeira_epoca == 0:
        metricas.clear()
        salvar_metricas(0) # "época 0" = antes de treinar

    for epoca in range(primeira_epoca, v1.EPOCHS):
        modelo.train()
        lam = v1.calcular_lambda(epoca)
        # a semente depende da época, então a ordem das imagens é a mesma em todas as frentes
        torch.manual_seed(seed * 1000 + epoca)
        loader = v1.criar_loader(dados['treino'], embaralhar=True, semente=seed * 1000 + epoca)
        if v1.DEVICE.type == 'cuda': torch.cuda.reset_peak_memory_stats()
        inicio = time.time()
        soma_loss, acertos, vistas = 0.0, 0, 0
        otimizador.zero_grad()

        for passo, (x, y) in enumerate(loader):
            if v1.MAX_STEPS is not None and passo >= v1.MAX_STEPS:
                break
            x, y = x.to(v1.DEVICE), y.to(v1.DEVICE)
            with v1.precisao_mista():
                loss, saida = v1.calcular_loss(modelo, x, y, lam)
            if not torch.isfinite(loss):
                raise RuntimeError('A loss virou NaN/infinito, tente diminuir o LR')
            scaler.scale(loss / v1.ACCUM_STEPS).backward()

            ultimo_passo = passo + 1 == len(loader) or (v1.MAX_STEPS is not None and passo + 1 == v1.MAX_STEPS)
            if (passo + 1) % v1.ACCUM_STEPS == 0 or ultimo_passo:
                scaler.unscale_(otimizador)
                torch.nn.utils.clip_grad_norm_(treinaveis, 1.0) # evita um passo grande demais
                scaler.step(otimizador)
                scaler.update()
                otimizador.zero_grad()

            soma_loss += loss.item() * len(y)
            acertos += (saida.argmax(dim=1) == y).sum().item()
            vistas += len(y)
        agendador.step()

        tempo = time.time() - inicio
        memoria = torch.cuda.max_memory_allocated() / 1e9 if v1.DEVICE.type == 'cuda' else 0
        val_loss, val_acc1, val_acc5 = v1.avaliar(modelo, v1.criar_loader(dados['val']))
        historico.append({'frente': frente, 'seed': seed, 'epoca': epoca + 1, 'lambda': lam if frente == 'auxiliary' else 0,
                          'treino_loss': soma_loss / vistas, 'treino_acc': 100 * acertos / vistas,
                          'val_loss': val_loss, 'val_acc1': val_acc1, 'val_acc5': val_acc5,
                          'segundos': tempo, 'memoria_gb': memoria})
        pd.DataFrame(historico).to_csv(pasta / f'{frente}_historico.csv', index=False)
        print(f'[{frente}] época {epoca+1}/{v1.EPOCHS} | loss {soma_loss/vistas:.4f} | val acc1 {val_acc1:.2f}% | {tempo:.0f}s')

        if val_acc1 > melhor_val: # guarda a melhor época (escolhida pela VALIDAÇÃO, nunca pelo teste)
            melhor_val = val_acc1
            torch.save(v1.pesos_que_treinam(modelo), pasta / f'{frente}_melhor.pt')

        salvar_metricas(epoca + 1)

        # salva tudo pra poder continuar. Salva num temporário antes, pra não corromper se o job cair
        temporario = pasta / f'{frente}_temp.pt'
        torch.save({'modelo': v1.pesos_que_treinam(modelo), 'otimizador': otimizador.state_dict(),
                    'agendador': agendador.state_dict(), 'scaler': scaler.state_dict(),
                    'historico': historico, 'metricas': metricas,
                    'melhor_val': melhor_val, 'epoca': epoca + 1}, temporario)
        temporario.replace(arquivo_ultimo)

    # ---- teste final com a melhor época ----
    modelo.load_state_dict(torch.load(pasta / f'{frente}_melhor.pt', weights_only=True), strict=False)
    modelo.eval()
    modelo_inferencia = modelo

    if frente == 'auxiliary':
        # AQUI é a parte de tirar o peso do LLaMA: cria um ViT normal do timm e copia só os pesos do ViT
        vit_puro = v1.criar_vit(False)
        vit_puro.load_state_dict(copy.deepcopy(modelo.vit.state_dict()))
        vit_puro.to(v1.DEVICE).eval()
        torch.save(vit_puro.state_dict(), pasta / 'vit_auxiliar_sem_llama.pt')
        # confere se o ViT sozinho responde igual ao caminho principal
        x = dados['x_metricas'][:4].to(v1.DEVICE)
        with torch.no_grad():
            assert torch.allclose(vit_puro(x), modelo(x)[0], atol=1e-4)
        modelo_inferencia = vit_puro

    _, acc1, acc5 = v1.avaliar(modelo_inferencia, v1.criar_loader(dados['teste']))
    parametros = sum(p.numel() for p in modelo_inferencia.parameters())
    final = {'frente': frente, 'seed': seed, 'melhor_val_acc1': melhor_val,
             'teste_acc1': acc1, 'teste_acc5': acc5,
             'parametros_inferencia_milhoes': parametros / 1e6,
             'imagens_por_segundo': v1.imagens_por_segundo(modelo_inferencia),
             'segundos_por_epoca': float(np.mean([h['segundos'] for h in historico])),
             'memoria_treino_gb': max(h['memoria_gb'] for h in historico)}
    arquivo_final.write_text(json.dumps(final, indent=2))
    print('RESULTADO FINAL:', final)


# ------------------------------------------------------------------------------------------ #
# Análise: junta tudo que foi salvo e faz tabelas e gráficos
# ------------------------------------------------------------------------------------------ #

def analisar(v1, base):
    finais = [json.loads(a.read_text()) for a in base.glob('seed_*/*_final.json')]
    historicos = [pd.read_csv(a) for a in base.glob('seed_*/*_historico.csv')]
    metricas = [pd.read_csv(a) for a in base.glob('seed_*/*_metricas.csv')]
    if not historicos:
        print('Ainda não tem resultado em', base)
        return
    historico = pd.concat(historicos)
    metricas = pd.concat(metricas)

    # acurácia na validação e loss
    for coluna, titulo in [('val_acc1', 'Acurácia na validação (%)'), ('treino_loss', 'Loss de treino')]:
        plt.figure(figsize=(7, 4))
        for frente, grupo in historico.groupby('frente'):
            media = grupo.groupby('epoca')[coluna].mean() # média entre as seeds
            plt.plot(media.index, media.values, label=frente)
        plt.xlabel('Época'); plt.ylabel(titulo); plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout(); plt.savefig(base / f'grafico_{coluna}.png', dpi=150); plt.close()

    # GSNR de cada bloco ao longo das épocas (parecido com a Figura 2 do Bai)
    fig, eixos = plt.subplots(3, 4, figsize=(14, 9))
    for bloco, eixo in enumerate(eixos.flat):
        for frente, grupo in metricas[metricas.bloco == bloco].groupby('frente'):
            media = grupo.groupby('epoca')['gsnr'].mean()
            eixo.plot(media.index, media.values, label=frente)
        eixo.set_title(f'bloco {bloco}'); eixo.set_xlabel('época')
    eixos[0, 0].legend()
    plt.tight_layout(); plt.savefig(base / 'grafico_gsnr_por_bloco.png', dpi=150); plt.close()

    # GSNR médio do treino inteiro (formula no bai tb) e a diferença pro ViT puro (parecido com a Figura 3)
    gsnr_medio = metricas[metricas.epoca > 0].groupby(['bloco', 'frente'])['gsnr'].mean().unstack()
    gsnr_medio.to_csv(base / 'tabela_gsnr_por_bloco.csv')
    if 'baseline' in gsnr_medio and len(gsnr_medio.columns) > 1:
        diferenca = 100 * (gsnr_medio.drop(columns='baseline').div(gsnr_medio['baseline'], axis=0) - 1)
        diferenca.plot.bar(figsize=(10, 4))
        plt.axhline(0, color='black', linewidth=0.8)
        plt.ylabel('GSNR em relação ao ViT puro (%)')
        plt.tight_layout(); plt.savefig(base / 'grafico_gsnr_diferenca.png', dpi=150); plt.close()

    # Mutual-KNN
    com_llama = metricas[metricas.frente != 'baseline']
    if len(com_llama):
        plt.figure(figsize=(7, 4))
        for frente, grupo in com_llama.groupby('frente'):
            media = grupo.groupby('epoca')[['knn_llama', 'knn_linear']].mean()
            plt.plot(media.index, media.knn_llama, label=f'{frente} (saida do LLaMA)')
            plt.plot(media.index, media.knn_linear, '--', label=f'{frente} (depois da linear)')
        plt.axhline(v1.KNN_K / (v1.KNN_N - 1), color='gray', linestyle=':', label='chute aleatório')
        plt.xlabel('Época'); plt.ylabel('Mutual-KNN'); plt.legend()
        plt.tight_layout(); plt.savefig(base / 'grafico_mutual_knn.png', dpi=150); plt.close()

    if not finais:
        print('Nenhuma frente terminou ainda, só fiz os gráficos parciais.')
        return

    finais = pd.DataFrame(finais)
    finais.to_csv(base / 'tabela_todas_execucoes.csv', index=False)
    resumo = finais.drop(columns='seed').groupby('frente').mean()
    resumo['desvio_teste_acc1'] = finais.groupby('frente')['teste_acc1'].std() # fica vazio com 1 seed só
    resumo['repeticoes'] = finais.groupby('frente').size()
    resumo['gsnr_medio'] = gsnr_medio.mean()
    resumo.to_csv(base / 'tabela_resumo.csv')

    texto = ['RESUMO', resumo.T.round(4).to_string(), '']
    if 'baseline' in resumo.index:
        for frente in resumo.index.drop('baseline'):
            dif_acc = resumo.loc[frente, 'teste_acc1'] - resumo.loc['baseline', 'teste_acc1']
            dif_gsnr = 100 * (resumo.loc[frente, 'gsnr_medio'] / resumo.loc['baseline', 'gsnr_medio'] - 1)
            texto.append(f'{frente} x baseline: {dif_acc:+.2f} pontos de acurácia no teste, GSNR {dif_gsnr:+.1f}%')
    if resumo.repeticoes.min() < 3:
        texto.append('ATENÇÃO: com menos de 3 seeds, diferença pequena pode ser só sorte.')
    texto = '\n'.join(texto)
    (base / 'resumo.txt').write_text(texto, encoding='utf-8')
    print(texto)


# ------------------------------------------------------------------------------------------ #
# Parte principal
# ------------------------------------------------------------------------------------------ #

def main(v1): # v1 é o proprio V1.py, com as configurações, o modelo e os dados
    parser = argparse.ArgumentParser()
    parser.add_argument('--frente', choices=v1.VARIANTS)
    parser.add_argument('--seed', type=int, default=v1.SEED)
    parser.add_argument('--baixar', action='store_true')
    parser.add_argument('--teste_rapido', action='store_true')
    parser.add_argument('--analise', action='store_true')
    args = parser.parse_args()

    base = v1.pasta_resultados
    if args.teste_rapido: # tudo bem pequeno, os números não valem nada
        v1.EPOCHS, v1.TRAIN_PER_CLASS, v1.VAL_PER_CLASS = 1, 2, 1
        v1.PROBE_N, v1.GSNR_BATCHES, v1.KNN_N, v1.TESTE_MAX = 4, 1, 64, 200
        base = v1.pasta_resultados / 'teste_rapido'

    if args.analise:
        analisar(v1, base)
        return

    if args.baixar:
        v1.criar_vit(v1.PRETRAINED_VIT)
        datasets.CIFAR100(v1.PASTA_DADOS, train=True, download=True)
        datasets.CIFAR100(v1.PASTA_DADOS, train=False, download=True)
        v1.carregar_llama()
        print('Tudo baixado!')
        return

    if v1.DEVICE.type != 'cuda':
        raise SystemExit('Não achei GPU. Rode dentro de um job com GPU no cluster.')

    pasta = base / f'seed_{args.seed}'
    pasta.mkdir(parents=True, exist_ok=True)

    # salva as configurações usadas, pra lembrar depois (vai pro TCC)
    config = {nome: valor for nome, valor in vars(v1).items()
              if nome.isupper() and isinstance(valor, (int, float, str, list, type(None)))}
    config.update(seed_da_execucao=args.seed, gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, timm=timm.__version__, precisao=str(v1.DTYPE))
    (pasta / 'config.json').write_text(json.dumps(config, indent=2))

    dados = v1.carregar_dados()
    frentes = [args.frente] if args.frente else v1.VARIANTS
    llama = v1.carregar_llama() if any(f != 'baseline' for f in frentes) else None

    for frente in frentes:
        treinar_frente(v1, frente, args.seed, dados, llama, pasta)
        v1.cleanup()

    analisar(v1, base)
