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
plt.tight_layout(); plt.savefig("PartI1a.png", dpi=200)
plt.show();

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
plt.tight_layout(); plt.show(); plt.savefig("PartI1b_Pemp.png", dpi=200)
plt.close();

# Barras c(s) e fração anotada
x = np.arange(K); w = 0.4
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(x - w/2, c, w, label="c(s)  (indice_compensacao)")
ax.bar(x + w/2, frac, w, label="fração média anotada")
ax.set_xticks(x); ax.set_xlabel("Estado s"); ax.set_ylim(0, 1.1)
ax.legend(ncol=2, loc="upper left")
ax.set_title(f"Índice de compensação vs. anotações (g = {g})")
plt.tight_layout(); plt.show(); plt.savefig("PartI1b_barras.png", dpi=200)
plt.close();

##############################################################################################################
# PERGUNTA 1.c)

# indice de compensacao sem ajustar
c_sem = indice_compensacao(sequencias_treino, ajustar=False, ficheiro="estados.npz")

print("c(s) sem ajuste:", c_sem)
print("c(g) com ajuste:", c[g], " sem ajuste:", c_sem[g])
print("Estados do maior para o menor c sem ajuste:", np.argsort(-c_sem))


##############################################################################################################
# PERGUNTA 1.d)

def construir_mdp(P_emp, C, c, g, ro=0.8, w_c=20, R_g=20, n_min=2):
    K = C.shape[0]
    P = np.zeros((K, K, K)) # P[a, s, s']
    R = np.zeros((K, K))  # R[s, a]

    # recompensa de entrar em cada estado s'
    r = -1 - w_c * c
    r[g] += R_g # bonus por chegar ao alvo

    # percorre cada estado
    for s in range(K):
        for a in range(K): # percorre cada acao em cada estado
            if s == g: # ja está no alvo, acabou o exercicio, a probabilidade de manter-se ai é 100%
                P[a, s, g] = 1.0
                continue # qualquer recompensa é nula
            if C[s, a] >= n_min: # ve se a instrucao e exequivel
                P[a, s] = (1 - ro) * P_emp[s] 
                P[a, s, a] += ro   # no caso que a ação é comprida (a = s'), soma ro
            else: # instrucao nao exequivel
                P[a, s] = P_emp[s]
            R[s, a] = np.sum(P[a, s] * r) # recompensas
    return P, R


P, R = construir_mdp(P_emp, C, c, g)

print("Dimensões de P:", P.shape, " de R:", R.shape)
print("Todas as linhas de P somam 1:", np.allclose(P.sum(axis=2), 1))

##############################################################################################################
# PERGUNTA 1.e)

# cria a politica
def modelo_politica(pi, P, R):
    K = R.shape[0]
    P_pi = np.zeros((K, K))
    R_pi = np.zeros(K)
    for s in range(K):  # cada pose
        for a in range(K):   # cada instrucao
            P_pi[s] += pi[s, a] * P[a, s] # probabilidade de dar a instrucao x para onde ela leva
            R_pi[s] += pi[s, a] * R[s, a] # probabilidade de dar a instrucao x recompensa dela
    return P_pi, R_pi

# i) avaliacao por sistema linear
def avaliar_linear(pi, P, R, g, gamma=0.95):
    P_pi, R_pi = modelo_politica(pi, P, R)
    P_pi[g] = 0 # g final, V(g) = 0
    R_pi[g] = 0
    return np.linalg.solve(np.eye(len(R_pi)) - gamma * P_pi, R_pi)

# ii) avaliacao iterativa
def avaliar_iterativa(pi, P, R, g, gamma=0.95, tol=1e-6):
    P_pi, R_pi = modelo_politica(pi, P, R)
    V = np.zeros(len(R_pi)) # V começa nulo
    n = 0
    while True:
        V_novo = R_pi + gamma * P_pi @ V # equacao de Bellman
        V_novo[g] = 0 # g final, V[g] = 0
        n += 1 # +1 iteracao
        if np.max(np.abs(V_novo - V)) < tol: # continua ate o valor de V variar menos que tol
            return V_novo, n
        V = V_novo

# valor de dar cada instrucao em cada estado, Q[s, a]
def calcular_Q(V, P, R, gamma=0.95):
    return R + gamma * (P @ V).T # transposta par trocar para (s, a)

# iii) iteracao de valor
def iteracao_valor(P, R, g, gamma=0.95, tol=1e-6):
    V = np.zeros(R.shape[0]) # V comeca nulo
    difs = [] # maior variacao de V em cada iteracao
    while True:
        V_novo = np.max(calcular_Q(V, P, R, gamma), axis=1) # melhor instrucao
        V_novo[g] = 0
        difs.append(np.max(np.abs(V_novo - V))) # guarda a variacao
        if difs[-1] < tol: # difs[-1] é a ultima variacao, acaba quando variar pouco
            politica = np.argmax(calcular_Q(V_novo, P, R, gamma), axis=1)
            return V_novo, politica, difs
        V = V_novo

# iv) iteracao de politica
def iteracao_politica(P, R, g, gamma=0.95, tol=1e-6):
    S, A = R.shape
    politica = np.zeros(S, dtype=int) # politica inicial qualquer
    V = np.zeros(S)
    n = 0
    while True:
        pi = np.eye(A)[politica] #indexa com identidade, 1 na instrucao escolhida
        V_novo, _ = avaliar_iterativa(pi, P, R, g, gamma, tol)  # avaliar
        politica = np.argmax(calcular_Q(V_novo, P, R, gamma), axis=1) # melhorar
        n += 1
        if np.max(np.abs(V_novo - V)) < tol: # ieracao ate nao variar
            return V_novo, politica, n
        V = V_novo


# testar
pi_unif = np.ones((K, K)) / K # politica aleatoria
V_lin = avaliar_linear(pi_unif, P, R, g)
V_it, n_it = avaliar_iterativa(pi_unif, P, R, g)
V_vi, pol_vi, n_vi = iteracao_valor(P, R, g)
V_pi, pol_pi, n_pi = iteracao_politica(P, R, g)

print("Linear e iterativa iguais:", np.allclose(V_lin, V_it, atol=1e-4), " iterações:", n_it)
print("Iterações Valor:", n_vi, " Politica:", n_pi)
print("Mesmo V:", np.allclose(V_vi, V_pi, atol=1e-4), " mesma política:", np.array_equal(pol_vi, pol_pi))
print("V(s0) aleatória:", V_lin[s0], " ótima:", V_vi[s0])

##############################################################################################################
# PERGUNTA 2.a)

# politica aleatória
pi_unif = np.ones((K, K)) / K # todas as instrucoes com a mesma probabilidade
V_lin = avaliar_linear(pi_unif, P, R, g)
V_it, n_it = avaliar_iterativa(pi_unif, P, R, g)

print("V(s0) linear:", V_lin[s0], " iterativa:", V_it[s0])
print("Diferença máxima:", np.max(np.abs(V_lin - V_it)))
print("Iterações:", n_it)

##############################################################################################################
# PERGUNTA 2.b)

V_vi, pol_vi, difs_valor = iteracao_valor(P, R, g)
V_itpol, pol_itpol, n_itpol = iteracao_politica(P, R, g)

print("Iterações valor:", len(difs_valor), " política:", n_itpol)
print("Diferença máxima entre os V:", np.max(np.abs(V_vi - V_itpol)))
print("Políticas iguais:", np.array_equal(pol_vi, pol_itpol))
print("Política ótima:", pol_vi)

plt.figure(figsize=(7, 4))
plt.semilogy(range(len(difs_valor)), difs_valor, marker="o", ms=4)
plt.axhline(1e-6, color="tab:red", ls="--", label="valor de paragem")
plt.xlabel("Iteração k"); plt.ylabel("max |V_k+1 - V_k|")
plt.title("Convergência da iteração de valor")
plt.legend(); plt.tight_layout(); plt.savefig("PartI2b.png", dpi=200)
plt.show()

##############################################################################################################
# PERGUNTA 2.c)
from funcoes_aux_proj_rl import trajetoria_greedy

# segue a politica otima de s0 ate g, com o paciente a cumprir sempre
traj = trajetoria_greedy(pol_vi, P, s0, g)
print("Trajetória:", traj)


# desenha as poses por ordem
fig, axes = plt.subplots(1, len(traj), figsize=(2 * len(traj), 4), sharex=True, sharey=True)
for i, (ax, s) in enumerate(zip(axes, traj)):
    cor = "tab:green" if s == g else ("tab:orange" if s == s0 else "k")
    desenhar_pose(ax, cent_pose[s], cor)
    ax.set_title(f"passo {i}\ns={s}", color=cor, fontsize=10)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
axes[0].invert_yaxis()
plt.tight_layout(); plt.savefig("PartI2c.png", dpi=200)
plt.show()

##############################################################################################################
# PERGUNTA 2.d)

plt.figure(figsize=(7, 4))
for w in [0, 20, 50]:
    P_w, R_w = construir_mdp(P_emp, C, c, g, w_c=w)
    V_w, pol_w, difs_w = iteracao_valor(P_w, R_w, g)
    V_p, pol_p, n_p = iteracao_politica(P_w, R_w, g)
    traj_w = trajetoria_greedy(pol_w, P_w, s0, g)

    print("w_c =", w, " V*(s0) =", V_w[s0].round(2), " trajetória:", traj_w)
    print("   iterações valor:", len(difs_w), " política:", n_p, " iguais:", np.array_equal(pol_w, pol_p))
    print("   ficar sempre em s0:", (-(1 + w * c[s0]) / (1 - 0.95)).round(2))
    plt.semilogy(range(len(difs_w)), difs_w, marker="o", ms=3, label=f"w_c = {w}")

plt.axhline(1e-6, color="tab:red", ls="--", label="valor de paragem")
plt.xlabel("Iteração k"); plt.ylabel("max |V_k+1 - V_k|")
plt.legend(); plt.tight_layout(); plt.savefig("PartI2d.png", dpi=200)
plt.show()