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
plt.tight_layout(); plt.show()


# PERGUNTA 1.b)