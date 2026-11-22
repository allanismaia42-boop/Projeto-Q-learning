# Qlearning
 
# Q-learning no jogo "Amongois"

Projeto da disciplina **Inteligência Artificial Simbólica 2026.2**.

**Autor(a):** _Allanis Maia_

## 1. Objetivo

No jogo "Amongois", um robô precisa chegar até a caixa preta usando apenas três ações: girar para a esquerda (`left`), girar para a direita (`right`) e pular para a frente (`jump`). Este projeto implementa o algoritmo **Q-learning** para que o robô aprenda, pelas recompensas recebidas, qual ação escolher em cada estado.

## 2. Arquivos

| Arquivo | Descrição |
|---|---|
| `client.py` | Implementação do Q-learning (treino, teste e salvamento da Q-table). |
| `connection.py` | Funções de comunicação com o jogo, fornecidas pelo professor (não alteradas). |
| `resultado.txt` | Q-table final: 96 linhas (estados) × 3 colunas (`left`, `right`, `jump`). |
| `metricas.png` | Gráfico de quedas e recompensa por bloco de passos (gerado pelo treino). |
| `README.md` | Este arquivo. |

## 3. Requisitos e como executar

Testado no Ubuntu (Linux) com Python 3.

```bash
sudo apt install python3-numpy
sudo apt install python3-matplotlib   # opcional: só para gerar o gráfico
```

**1. Abrir o jogo** (terminal 1) e anotar a porta mostrada na janela:

```bash
cd linux/linux
chmod +x "Aprendizagem por Reforco.x86_64"
./"Aprendizagem por Reforco.x86_64"
```

Mantenha a janela do jogo visível durante o treino (ela pausa se ficar escondida ou minimizada). As teclas `1` e `2` aumentam e reduzem a velocidade do jogo.

**2. Rodar o cliente** (terminal 2), na pasta com `client.py` e `connection.py`:

```bash
python3 client.py --porta 2037
```

Troque `2037` pela porta da janela do jogo.

### Opções da linha de comando

| Opção | Padrão | Descrição |
|---|---|---|
| `--porta` | 2037 | Porta do jogo. |
| `--passos` | 20000 | Número de passos de treino. |
| `--alpha` | 0.3 | Taxa de aprendizado inicial (α). |
| `--gamma` | 0.95 | Fator de desconto (γ). |
| `--eps-inicial` | 1.0 | Epsilon no começo do treino. |
| `--eps-decay` | 0.9995 | Multiplicador do epsilon a cada passo. |
| `--eps-min` | 0.05 | Valor mínimo do epsilon. |
| `--carregar` | — | Q-table (.txt) para continuar um treino a partir dela. |
| `--saida` | `resultado.txt` | Arquivo onde a Q-table é salva. |
| `--seed` | — | Semente aleatória, para repetir resultados. |
| `--sem-teste` | — | Não executa o teste final. |

## 4. Como o algoritmo funciona

### Estado

O jogo envia uma string como `'0b0000100'`. Os 5 bits da esquerda indicam a plataforma (0 a 23) e os 2 bits da direita indicam a direção (`00` norte, `01` leste, `10` sul, `11` oeste). Convertendo com `int(estado, 2)`, obtém-se um índice de **0 a 95** (24 plataformas × 4 direções), usado como linha da Q-table.

### Recompensas observadas

- **-1 a -14** por passo, conforme a plataforma em que o robô fica (as plataformas mais distantes do objetivo penalizam mais).
- **-100** quando o robô cai (ele volta ao início, plataforma 0 virado para o norte).
- **+300** ao chegar na caixa preta. Esse valor não consta no enunciado; foi observado durante os testes. Depois disso o robô volta ao início.

### Q-table e atualização

A Q-table é uma matriz 96 × 3 inicializada com zeros. Após cada ação, o valor é atualizado por:

```
Q[s][a] ← Q[s][a] + α · ( r + γ · max Q[s'] − Q[s][a] )
```

em que `s` é o estado atual, `a` a ação, `r` a recompensa recebida e `s'` o novo estado.

### Estratégia de exploração: ε-greedy com decaimento

Com probabilidade ε o robô escolhe uma ação aleatória (explora); caso contrário, escolhe a ação de maior valor na Q-table (aproveita). O ε começa alto e é multiplicado por um fator menor que 1 a cada passo, até um valor mínimo. O α também decai (multiplicado por 0,9999 a cada passo, até 0,05), o que estabiliza os valores finais, já que o pulo é não determinístico.

Nos empates entre ações (comuns no início, com a tabela zerada), a ação é sorteada entre as empatadas. Com `argmax` puro, o robô sempre escolheria `left`.

### Pontos de implementação

- O jogo só devolve o estado ao receber uma ação, então o primeiro `jump` do treino e do teste serve para ler o estado inicial. Ele é um passo real do jogo, mas não entra na atualização da tabela.
- A Q-table é salva a cada 5000 passos, para não perder o treino se o jogo travar.
- O teste final usa só a política aprendida (sem exploração e sem atualizar a tabela) e para com um aviso se o robô ficar 20 passos seguidos na mesma plataforma.

## 5. Como a Q-table entregue foi gerada

O treino foi feito em duas etapas (a segunda continua a partir da tabela da primeira):

```bash
# Etapa 1: do zero
python3 client.py --porta 2037 --passos 50000 --gamma 0.99 \
    --eps-decay 0.9999 --eps-min 0.05 --saida resultado_novo.txt

# Etapa 2: continuando, com mais exploração perto do objetivo
python3 client.py --porta 2037 --passos 50000 --gamma 0.99 --alpha 0.1 \
    --eps-inicial 0.3 --eps-decay 0.99995 --eps-min 0.1 \
    --carregar resultado_novo.txt --saida resultado_v3.txt
```

O arquivo `resultado_v3.txt` foi copiado para `resultado.txt`.

### Evolução dos testes

| Treino | Resultado do teste (política gulosa) |
|---|---|
| 5000 passos, γ = 0,95 | Quedas por bloco caíram de 107 para 19, mas a política ainda não estava pronta. |
| 30000 passos, γ = 0,95 | O robô ficava girando na plataforma 0 (o ε chegou ao mínimo cedo demais e o começo do caminho não foi aprendido). |
| Etapa 1 (50000 passos, γ = 0,99, exploração mais lenta) | O robô avançou até a plataforma 21, mas parou girando ali. |
| Etapa 2 (+50000 passos, continuando da etapa 1) | O robô completa o percurso e chega à caixa preta. |

## 6. Resultado final

No teste de 100 passos com a política aprendida, o robô **chegou à caixa preta 5 vezes** (recompensa +300). O caminho aprendido tem 15 passos:

```
plataforma 0 → 1 → 17 → 18 → 19 → 20 → 21 → 22 → 23 → caixa preta
```

Ações escolhidas nos estados do caminho:

| Plataforma | Direção | Ação |
|---|---|---|
| 0 | norte | `jump` |
| 1 | norte | `left` |
| 1 | oeste | `jump` |
| 17, 18, 19, 20 | oeste | `jump` |
| 21 | oeste | `right` |
| 21 | norte | `jump` |
| 22 | norte | `jump` |
| 23 | norte | `left` |
| 23 | oeste | `jump` |

Houve 3 quedas (-100) no início do teste e nenhuma depois. Também aparecem alguns passos repetidos (por exemplo, `jump` duas vezes seguidas na plataforma 1). Isso vem do **não determinismo do pulo** descrito no enunciado, e não de falha da política: o robô se recupera e segue o mesmo caminho.

## 7. Formato do `resultado.txt`

- 96 linhas, ordenadas pelo índice do estado (0 a 95), sem cabeçalho e sem número de linha.
- 3 colunas separadas por espaço, na ordem `left`, `right`, `jump`, com 6 casas decimais.
- O índice da linha é `plataforma × 4 + direção` (norte = 0, leste = 1, sul = 2, oeste = 3).

## 8. Limitações

- O resultado varia entre execuções (exploração aleatória e pulo não determinístico). Use `--seed` para repetir a parte aleatória do código; o jogo em si continua não determinístico.
- A política só é confiável nos estados visitados durante o treino. Estados raros podem ter valores pouco refinados.
- O treino exige o jogo aberto, com a janela visível, e leva um tempo considerável (ajuda acelerar com a tecla `1`).