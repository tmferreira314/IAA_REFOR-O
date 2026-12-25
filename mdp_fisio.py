import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def normalizar_pose(X):
    """Escala cada pose pelo comprimento do tronco (distância entre o ponto médio dos ombros,
    marcadores 11 e 12, e o ponto médio das ancas, 23 e 24). """
    X = np.asarray(X, dtype=float)
    P = X.reshape(-1, 33, 2)
    ancas = P[:, [23, 24]].mean(1, keepdims=True)
    ombros = P[:, [11, 12]].mean(1, keepdims=True)
    tronco = np.linalg.norm(ombros - ancas, axis=-1, keepdims=True)
    return (P / np.maximum(tronco, 1e-8)).reshape(X.shape)

def atribuir_estados(seq, ficheiro="estados.npz"):
    """Estado (índice do centróide mais próximo) de cada pose de uma sequência (T, 66).
    As poses são normalizadas com normalizar_poses seguido da aplicação do z-score."""
    E = np.load(ficheiro)
    Z = (normalizar_pose(seq) - E["media"]) / E["escala"]
    return np.argmin(((Z[:, None, :] - E["centroides"][None]) ** 2).sum(-1), axis=1)

# Arestas do esqueleto (Figura  1)
LIGACOES = [
    # cara
    (8, 6), (6, 5), (5, 4), (4, 0), (0, 1), (1, 2), (2, 3), (3, 7), (10, 9),
    # tronco
    (11, 12), (11, 23), (12, 24), (23, 24),
    # braços
    (11, 13), (13, 15), (15, 17), (17, 19), (19, 15), (15, 21),
    (12, 14), (14, 16), (16, 18), (18, 20), (20, 16), (16, 22),
    # pernas
    (23, 25), (25, 27), (27, 29), (29, 31), (31, 27),
    (24, 26), (26, 28), (28, 30), (30, 32), (32, 28),
]

def desenhar_pose(ax, pose, cor="k"):
    for i, j in LIGACOES:
        ax.plot(pose[[i, j], 0], pose[[i, j], 1], color=cor, lw=1.5)
    ax.scatter(pose[:, 0], pose[:, 1], s=6, color=cor)
    ax.scatter(*pose[16], s=40, color="tab:blue", zorder=3)   # pulso ativo

# pegar nos pacientes 1 a 13
df = pd.read_pickle("Xrl.pkl")
sequencias = df[(df["Exercise_Id"] == "E1") & (df["Patient_ID"].between(1, 13))]
sequencias_treino = list(sequencias["Skeleton_Sequence"])    

# PERGUNTA 1.a)
# um estado por pose, sequência a sequência
estados_seq = [atribuir_estados(seq, "estados.npz") for seq in sequencias_treino]

# obter os centróides e redimensionar de (k, 66) para (k, 33, 2) , (u,v)
E = np.load("estados.npz")
K = E["centroides"].shape[0]
cent_pose = E["centroides_pose"].reshape(K, 33, 2) # pose por centroide

# pose final g, estado onde o pulso (16) está mais elevado
g = int(np.argmin(cent_pose[:, 16, 1])) # o valor da altura é menor quanto mais elevado, logo utiliza-se o minimo

# ve qual é a primeira pose em cada sequencia, depois escolhe a com maior frequencia como inicial
primeiros = np.array([z[0] for z in estados_seq])
s0 = int(np.argmax(np.bincount(primeiros, minlength=K)))
print("g =", g, " s0 =", s0)

# imprime as poses, indicando o g e s0
fig, axes = plt.subplots(4, 5, figsize=(12, 11), sharex=True, sharey=True)
for k, ax in enumerate(axes.ravel()):
    cor = "tab:green" if k == g else ("tab:orange" if k == s0 else "k")
    desenhar_pose(ax, cent_pose[k], cor)
    ax.set_title(f"s={k}" + (" (alvo g)" if k == g else "") + (" (inicial s0)" if k == s0 else ""),
                 color=cor, fontsize=10)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].invert_yaxis()      # como os eixos são partilhados, inverte todos
fig.suptitle("Centróides do E1 — pulso ativo (marcador 16) a azul")
plt.tight_layout(); plt.show(); plt.close();

##############################################################################################################
# PERGUNTA 1.b)

def matriz_contagens(estados_seq, K):
    #C[s, s'] = numero de vezes que passa da pose s para a pose s', so dentro da mesma sequencia
    C = np.zeros((K, K), dtype=int)
    for z in estados_seq: # z = estados de só uma sequência
        for s, s_seg in zip(z[:-1], z[1:]): # pares, pose t, pose t+1
            C[s, s_seg] += 1 # conta a transicão
    return C


def matriz_P_emp(C):
    #P_emp[s, s'] = C[s, s'] / soma da linha s. matriz de contagens em probabilidades
    K = C.shape[0]
    P_emp = np.zeros((K, K))
    for s in range(K): # passa por todos os estados
        total = C[s].sum() # soma o numero de transicoes que foram feitas a partir desse estado ( a linha toda)
        if total > 0:
            P_emp[s] = C[s] / total # calcula a probabilidade (passa por cada valor da linha e divide por total)
        else: # se houver um estado onde nao houve nenhuma transição, haveria divisao por zero.
            P_emp[s, s] = 1.0
    return P_emp

# funcao auxiliar
def indice_compensacao(sequencias, ajustar=True, ficheiro="estados.npz"):
    """Índice de compensação c(s) em [0, 1] para cada um dos K estados.

    sequencias: lista de sequências (T, 66) do E1 (por exemplo, as dos pacientes de treino).
    ajustar: se True (por omissão), retira a parte de cada medida explicada pela altura da mão.

    Passos:
      1. para cada pose (normalizada com normalizar_pose), calcula três medidas: inclinação do
         tronco |u_m|, cabeça baixa v_0 - v_m e ombro elevado |v_11 - v_12|, onde (u_m, v_m) é o
         ponto médio dos ombros (marcadores 11 e 12);
      2. se ajustar=True, ajusta cada medida à altura da mão v_16 por regressão linear e fica
         com o resíduo (em 2D, levantar o braço desloca por si só estes marcadores);
      3. calcula a média de cada medida por estado, normaliza-a para [0, 1] entre os K estados
         e devolve a média das três.
    """
    X = normalizar_pose(np.concatenate(sequencias)).reshape(-1, 33, 2)
    z = np.concatenate([atribuir_estados(seq, ficheiro) for seq in sequencias])
    E = np.load(ficheiro)
    K = E["centroides"].shape[0]
    ombros = X[:, [11, 12]].mean(1)
    ombros = X[:, [11, 12]].mean(1)
    F = np.stack([np.abs(ombros[:, 0]),                    # inclinação do tronco
                  X[:, 0, 1] - ombros[:, 1],               # cabeça baixa
                  np.abs(X[:, 11, 1] - X[:, 12, 1])],      # ombro elevado
                 axis=1)
    if ajustar:
        A = np.c_[np.ones(len(X)), X[:, 16, 1]]
        F = F - A @ np.linalg.lstsq(A, F, rcond=None)[0]
    m = np.array([F[z == k].mean(0) for k in range(K)])
    m = (m - m.min(0)) / np.maximum(m.max(0) - m.min(0), 1e-8)
    return m.mean(1)


# das poses em estados s, que fracao vem de sequencias com compensacao
def fracao_compensacao(estados_seq, rotulos, K):
    #rotulos, (n_seq, 3) com 0/1 para ombro, tronco e cabeça de cada sequência
    #Cada pose mantem os rótulos da sua sequência, faz-se a média por estado
    soma = np.zeros((K, 3))
    n = np.zeros(K)
    for z, rot in zip(estados_seq, rotulos): # percorre sequencias e os seus rotulos
        for s in z: # percorre as poses da seq
            soma[s] += rot # conta, por tipo de compensacao, as poses de s vindas de sequências com compensação soma[s] = [n, n, n]
            n[s] += 1      # conta o total de poses no estado s, que tem compensação
    fracao_separado = soma / np.maximum(n, 1)[:, None]  # (K, 3), fração de cada tipo de compensacao
    return fracao_separado, fracao_separado.mean(1)  # mean faz a média das três (K,)


# obtem os matrizes e valores necessários
C = matriz_contagens(estados_seq, K)
P_emp = matriz_P_emp(C)

rotulos = sequencias[["Compensação_Ombro", "Compensação_Tronco", "Compensação_Cabeça"]].to_numpy()
frac_tipo, frac = fracao_compensacao(estados_seq, rotulos, K)

c = indice_compensacao(sequencias_treino, ficheiro="estados.npz")

#imprime os valores
np.set_printoptions(precision=2, suppress=True)
print("Diagonal de P_emp:", np.diag(P_emp))
print("Ações exequíveis (C >= 2) por estado:", (C >= 2).sum(1))
print("c(s):   ", c)
print("fração: ", frac)

# Heatmap de P_emp
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(P_emp, cmap="viridis")
fig.colorbar(im, ax=ax, label="P_emp(s' | s)")
ax.set_xticks(range(K)); ax.set_yticks(range(K))
ax.set_xlabel("Estado seguinte s'"); ax.set_ylabel("Estado atual s")
ax.set_title("Dinâmica empírica P_emp")
plt.tight_layout(); plt.show(); plt.close();

# Barras: c(s) vs. fração anotada
x = np.arange(K); w = 0.4
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - w/2, c, w, label="c(s)  (indice_compensacao)")
ax.bar(x + w/2, frac, w, label="fração média anotada")
ax.set_xticks(x); ax.set_xlabel("Estado s"); ax.set_ylim(0, 1.1)
ax.legend(ncol=2, loc="upper left")
ax.set_title(f"Índice de compensação vs. anotações (g = {g})")
plt.tight_layout(); plt.show(); plt.close();

##############################################################################################################
# PERGUNTA 1.c)

# indice de compensacao sem ajustar
c_sem = indice_compensacao(sequencias_treino, ajustar=False, ficheiro="estados.npz")

print("c(s) sem ajuste:", c_sem)
print("c(g) com ajuste:", c[g], " sem ajuste:", c_sem[g])
print("Estados do maior para o menor c sem ajuste:", np.argsort(-c_sem))