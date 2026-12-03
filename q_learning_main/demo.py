"""
Demonstração: executa o robô com a Q-table já treinada (sem treinar e sem explorar).

Uso:  python3 demo.py --porta 2037
      python3 demo.py --porta 2037 --passos 300 --tabela resultado.txt

A cada passo o robô escolhe a ação de maior valor da Q-table no estado atual.
Este arquivo é independente do client.py (não o importa).
"""
import argparse
import random
import sys
import time

import numpy as np

import connection as cn

ACOES = ["left", "right", "jump"]          # ordem das colunas da Q-table
DIRECOES = ["norte", "leste", "sul", "oeste"]

parser = argparse.ArgumentParser()
parser.add_argument("--porta", type=int, default=2037)
parser.add_argument("--tabela", default="resultado.txt")
parser.add_argument("--passos", type=int, default=300)
parser.add_argument("--pausa", type=float, default=0.0, help="segundos entre os passos")
args = parser.parse_args()

q = np.loadtxt(args.tabela)
if q.shape != (96, 3):
    sys.exit("A Q-table deveria ter 96 linhas x 3 colunas.")

sock = cn.connect(args.porta)
if sock == 0:
    sys.exit("Não foi possível conectar: confira se o jogo está aberto e a porta.")

# lê o estado inicial (o jogo só devolve o estado ao receber uma ação)
estado_str, _ = cn.get_state_reward(sock, "jump")
estado = int(estado_str, 2)

chegadas = 0
quedas = 0
total = 0
for passo in range(1, args.passos + 1):
    valores = q[estado]
    acao = int(random.choice(np.flatnonzero(valores == valores.max())))   # melhor ação
    estado_str, recompensa = cn.get_state_reward(sock, ACOES[acao])
    novo = int(estado_str, 2)
    total += recompensa
    if recompensa == -100:
        quedas += 1
    elif recompensa == 300:
        chegadas += 1
    print(f"{passo:3d}) plataforma {estado >> 2:2d}, {DIRECOES[estado & 3]:5s} -> "
          f"{ACOES[acao]:5s} | recompensa={recompensa:4d}")
    estado = novo
    if args.pausa:
        time.sleep(args.pausa)

print(f"\nChegadas à caixa preta: {chegadas} | quedas: {quedas} | recompensa total: {total}")
