
"""
Projeto: Implementação do Q-learning no jogo "Amongois"
Disciplina: Inteligência Artificial Simbólica 2026.2
 
O robô precisa chegar até a caixa preta usando três ações:
    "left"  -> girar para a esquerda
    "right" -> girar para a direita
    "jump"  -> pular para a frente
 
Como o robô aprende (Q-learning):
    Q[s][a] <- Q[s][a] + alpha * (r + gamma * max(Q[s']) - Q[s][a])
 
Como a Q-table entregue foi gerada (duas etapas):
  1) python3 client.py --porta P --passos 50000 --gamma 0.99 --eps-decay 0.9999 --eps-min 0.05 --saida resultado_novo.txt
  2) python3 client.py --porta P --passos 50000 --gamma 0.99 --alpha 0.1 --eps-inicial 0.3 --eps-decay 0.99995 --eps-min 0.1 --carregar resultado_novo.txt --saida resultado_v3.txt
Recompensas observadas: -1 a -14 por plataforma, -100 ao cair, +300 ao chegar na caixa preta.
"""
 
import argparse
import os
import random
import sys
 
import numpy as np
 
import connection as cn
 
try:
    import matplotlib
    matplotlib.use("Agg")  # gera o gráfico em arquivo, sem abrir janela
    import matplotlib.pyplot as plt
    TEM_MATPLOTLIB = True
except ImportError:
    TEM_MATPLOTLIB = False
 
 
# =====================================================================
# 1. CONSTANTES E PARÂMETROS
# =====================================================================
N_PLATAFORMAS = 24
N_DIRECOES = 4
N_ESTADOS = N_PLATAFORMAS * N_DIRECOES      # 24 x 4 = 96 estados
ACOES = ["left", "right", "jump"]           # ordem das colunas da Q-table
N_ACOES = len(ACOES)
DIRECOES = ["norte", "leste", "sul", "oeste"]   # 00, 01, 10, 11
 
RECOMPENSA_QUEDA = -100     # o jogo devolve -100 quando o robô cai
TAM_BLOCO = 1000            # a cada quantos passos as métricas são calculadas
SALVAR_A_CADA = 5000        # salva a Q-table periodicamente (segurança)
 
# Valores padrão (podem ser trocados pela linha de comando)
PORTA_PADRAO = 2037
ALPHA_INICIAL = 0.3         # taxa de aprendizado inicial
ALPHA_MINIMO = 0.05         # taxa de aprendizado não cai abaixo disso
ALPHA_DECAIMENTO = 0.9999   # alpha diminui aos poucos: estabiliza os valores,
                            # útil porque o pulo é não determinístico
GAMMA = 0.95                # fator de desconto (valoriza recompensas futuras)
EPSILON_INICIAL = 1.0       # começa explorando 100%
EPSILON_MINIMO = 0.05       # nunca explora menos que 5%
EPSILON_DECAIMENTO = 0.9995 # multiplicado a cada passo
NUM_PASSOS_PADRAO = 20000
 
 
# =====================================================================
# 2. FUNÇÕES AUXILIARES
# =====================================================================
def estado_para_indice(estado_str):
    """Converte o estado recebido (ex.: '0b0000100') para um índice de 0 a 95."""
    return int(estado_str, 2)
 
 
def descrever_estado(indice):
    """Mostra o estado de forma legível: plataforma (5 bits) e direção (2 bits)."""
    plataforma = indice >> 2        # 5 bits da esquerda
    direcao = indice & 0b11         # 2 bits da direita
    return f"plataforma {plataforma:2d}, {DIRECOES[direcao]}"
 
 
def melhor_acao(q_table, estado):
    """
    Devolve a ação de maior valor no estado.
    Em caso de empate (comum no início, com a tabela zerada), sorteia entre
    as ações empatadas. Com np.argmax puro, o robô sempre escolheria "left".
    """
    valores = q_table[estado]
    empatadas = np.flatnonzero(valores == valores.max())
    return int(random.choice(empatadas))
 
 
def escolher_acao(q_table, estado, epsilon):
    """
    Estratégia de exploração ε-greedy:
      - com probabilidade epsilon: ação aleatória (explorar);
      - caso contrário: a melhor ação conhecida (aproveitar).
    """
    if random.random() < epsilon:
        return random.randrange(N_ACOES)
    return melhor_acao(q_table, estado)
 
 
def salvar_q_table(q_table, caminho="resultado.txt"):
    """
    Salva a Q-table no formato exigido: somente os dados, 96 linhas ordenadas
    pelo índice do estado, 3 colunas (left, right, jump), sem cabeçalho.
    """
    with open(caminho, "w") as f:
        for linha in q_table:
            f.write(f"{linha[0]:.6f} {linha[1]:.6f} {linha[2]:.6f}\n")
 
 
def gerar_grafico(quedas_por_bloco, recompensa_por_bloco, caminho="metricas.png"):
    """Gera um gráfico com as métricas do treino (quedas e recompensa por bloco)."""
    if not TEM_MATPLOTLIB:
        print("matplotlib não instalado: gráfico não gerado "
              "(sudo apt install python3-matplotlib).")
        return
    blocos = range(1, len(quedas_por_bloco) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(blocos, quedas_por_bloco, color="tab:red")
    ax1.set_ylabel(f"Quedas por {TAM_BLOCO} passos")
    ax1.grid(alpha=0.3)
    ax2.plot(blocos, recompensa_por_bloco, color="tab:blue")
    ax2.set_ylabel(f"Recompensa por {TAM_BLOCO} passos")
    ax2.set_xlabel(f"Bloco de {TAM_BLOCO} passos")
    ax2.grid(alpha=0.3)
    fig.suptitle("Métricas do treino (Q-learning)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    print(f"Gráfico salvo em {caminho}")
 
 
# =====================================================================
# 3. TREINO
# =====================================================================
def treinar(sock, num_passos, alpha_inicial, gamma, arquivo_saida,
            eps_decaimento=EPSILON_DECAIMENTO, eps_minimo=EPSILON_MINIMO,
            q_inicial=None, eps_inicial=EPSILON_INICIAL):
    # Se uma Q-table anterior foi fornecida, continua o treino a partir dela
    # (em vez de recomeçar do zero).
    if q_inicial is not None:
        q_table = q_inicial.copy()
    else:
        q_table = np.zeros((N_ESTADOS, N_ACOES))
    epsilon = eps_inicial
    alpha = alpha_inicial
 
    # O jogo só devolve o estado quando recebe uma ação, então este primeiro
    # "jump" é um passo real do jogo; ele serve só para descobrir o estado
    # inicial e não entra na atualização da Q-table.
    estado_str, _ = cn.get_state_reward(sock, "jump")
    estado = estado_para_indice(estado_str)
 
    # Métricas
    quedas_bloco = 0
    recompensa_bloco = 0
    historico_quedas = []
    historico_recompensa = []
 
    for passo in range(1, num_passos + 1):
        # a) escolhe a ação (ε-greedy)
        acao = escolher_acao(q_table, estado, epsilon)
 
        # b) envia ao jogo e recebe o novo estado e a recompensa
        novo_estado_str, recompensa = cn.get_state_reward(sock, ACOES[acao])
        novo_estado = estado_para_indice(novo_estado_str)
 
        # c) atualiza a Q-table (equação de Bellman)
        melhor_futuro = np.max(q_table[novo_estado])
        q_table[estado][acao] += alpha * (
            recompensa + gamma * melhor_futuro - q_table[estado][acao]
        )
 
        # d) avança para o novo estado
        estado = novo_estado
 
        # e) métricas
        recompensa_bloco += recompensa
        if recompensa == RECOMPENSA_QUEDA:
            quedas_bloco += 1
 
        # f) ajusta os parâmetros que mudam ao longo do tempo
        epsilon = max(eps_minimo, epsilon * eps_decaimento)
        alpha = max(ALPHA_MINIMO, alpha * ALPHA_DECAIMENTO)
 
        # g) relatório a cada bloco
        if passo % TAM_BLOCO == 0:
            print(f"Passo {passo:6d} | eps={epsilon:.3f} | alpha={alpha:.3f} | "
                  f"quedas={quedas_bloco:4d} | recompensa={recompensa_bloco}")
            historico_quedas.append(quedas_bloco)
            historico_recompensa.append(recompensa_bloco)
            quedas_bloco = 0
            recompensa_bloco = 0
 
        # h) salva periodicamente, para não perder o treino se algo travar
        if passo % SALVAR_A_CADA == 0:
            salvar_q_table(q_table, arquivo_saida)
 
    return q_table, historico_quedas, historico_recompensa
 
 
# =====================================================================
# 4. TESTE DA POLÍTICA APRENDIDA (sem explorar e sem atualizar a tabela)
# =====================================================================
def testar(sock, q_table, passos=100):
    print("\n=== Teste da política aprendida (sem exploração) ===")
    estado_str, _ = cn.get_state_reward(sock, "jump")   # lê o estado inicial
    estado = estado_para_indice(estado_str)
    total = 0
    quedas = 0
    recentes = []                                       # últimos estados, p/ detectar loop
    for i in range(1, passos + 1):
        acao = melhor_acao(q_table, estado)             # sempre a de maior valor
        estado_str, recompensa = cn.get_state_reward(sock, ACOES[acao])
        novo_estado = estado_para_indice(estado_str)
        total += recompensa
        if recompensa == RECOMPENSA_QUEDA:
            quedas += 1
        print(f"{i:3d}) {descrever_estado(estado)} -> {ACOES[acao]:5s} "
              f"| recompensa={recompensa} | novo estado: {descrever_estado(novo_estado)}")
        estado = novo_estado
        # Se nos últimos 20 passos o robô ficou na mesma plataforma (só girando),
        # ele está preso em loop: para o teste e avisa.
        recentes.append(estado >> 2)                    # guarda só a plataforma
        if len(recentes) >= 20 and len(set(recentes[-20:])) == 1:
            print(f"\nO robô ficou preso na plataforma {recentes[-1]} por 20 passos "
                  "(só girando). A política ainda não aprendeu a avançar daqui.")
            break
    print(f"\nRecompensa total no teste: {total} | quedas: {quedas}")
 
 
# =====================================================================
# 5. PROGRAMA PRINCIPAL
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Q-learning no jogo Amongois")
    parser.add_argument("--porta", type=int, default=PORTA_PADRAO,
                        help="porta mostrada na janela do jogo")
    parser.add_argument("--passos", type=int, default=NUM_PASSOS_PADRAO,
                        help="número de passos de treino")
    parser.add_argument("--alpha", type=float, default=ALPHA_INICIAL,
                        help="taxa de aprendizado inicial")
    parser.add_argument("--gamma", type=float, default=GAMMA,
                        help="fator de desconto")
    parser.add_argument("--eps-decay", type=float, default=EPSILON_DECAIMENTO,
                        help="decaimento do epsilon por passo (mais perto de 1 = explora por mais tempo)")
    parser.add_argument("--eps-min", type=float, default=EPSILON_MINIMO,
                        help="epsilon mínimo (exploração que nunca some)")
    parser.add_argument("--eps-inicial", type=float, default=EPSILON_INICIAL,
                        help="epsilon no começo do treino (use ex. 0.3 ao continuar um treino)")
    parser.add_argument("--carregar", default=None,
                        help="Q-table (.txt) para continuar o treino a partir dela")
    parser.add_argument("--seed", type=int, default=None,
                        help="semente aleatória (para repetir o resultado)")
    parser.add_argument("--saida", default="resultado.txt",
                        help="arquivo da Q-table")
    parser.add_argument("--sem-teste", action="store_true",
                        help="não roda o teste final")
    args = parser.parse_args()
 
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
 
    # Conecta ao jogo. O connect() devolve 0 quando falha.
    sock = cn.connect(args.porta)
    if sock == 0:
        sys.exit("Não foi possível conectar. Confira se o jogo está aberto "
                 f"e se a porta ({args.porta}) é a mesma da janela do jogo.")
 
    q_inicial = None
    if args.carregar:
        q_inicial = np.loadtxt(args.carregar)
        if q_inicial.shape != (N_ESTADOS, N_ACOES):
            sys.exit(f"{args.carregar} deveria ter {N_ESTADOS} linhas x {N_ACOES} colunas.")
        print(f"Continuando o treino a partir de {args.carregar}")
 
    q, quedas, recompensas = treinar(sock, args.passos, args.alpha,
                                     args.gamma, args.saida,
                                     args.eps_decay, args.eps_min,
                                     q_inicial, args.eps_inicial)
 
    salvar_q_table(q, args.saida)
    print(f"\nQ-table salva em {os.path.abspath(args.saida)}")
    gerar_grafico(quedas, recompensas)
 
    if not args.sem_teste:
        testar(sock, q)
 
 
if __name__ == "__main__":
    main()
 