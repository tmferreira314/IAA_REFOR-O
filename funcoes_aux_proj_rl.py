"""
Introdução à Aprendizagem Automática 2026/2027
Mini Projeto de Laboratório III - Aprendizagem por Reforço
Funções auxiliares (NÃO MODIFICAR)
"""
import numpy as np
import matplotlib.pyplot as plt


def normalizar_pose(X):
    """Escala cada pose pelo comprimento do tronco (distância entre o ponto médio dos ombros,
    marcadores 11 e 12, e o ponto médio das ancas, 23 e 24). """
    X = np.asarray(X, dtype=float)
    P = X.reshape(-1, 33, 2)
    ancas = P[:, [23, 24]].mean(1, keepdims=True)
    ombros = P[:, [11, 12]].mean(1, keepdims=True)
    tronco = np.linalg.norm(ombros - ancas, axis=-1, keepdims=True)
    return (P / np.maximum(tronco, 1e-8)).reshape(X.shape)


class AmbienteFisio:
    """Simulador do MDP do fisioterapeuta virtual.

    O agente só deve interagir com o ambiente através de reset() e step(a).
    P: ndarray (|A|, |S|, |S|) com P[a, s, s'] = P(s'|s,a)
    c: ndarray (|S|,) índice de compensação de cada estado
    g: estado-alvo (terminal); s0: estado inicial
    """

    def __init__(self, P, c, g, s0, w_c=10.0, R_g=20.0, H=50, seed=None):
        self._P = np.asarray(P, dtype=float)
        self._c = np.asarray(c, dtype=float)
        self._g, self._s0 = int(g), int(s0)
        self._w_c, self._R_g, self._H = float(w_c), float(R_g), int(H)
        self._rng = np.random.default_rng(seed)
        self.n_estados = self._P.shape[1]
        self.n_acoes = self._P.shape[0]
        self._s, self._t = None, 0

    def reset(self):
        """Inicia um episódio e devolve o estado inicial."""
        self._s, self._t = self._s0, 0
        return self._s

    def step(self, a):
        """Executa a instrução a. Devolve (s_seguinte, recompensa, terminado)."""
        if self._s is None:
            raise RuntimeError("Chame reset() antes de step().")
        s_seg = int(self._rng.choice(self.n_estados, p=self._P[a, self._s]))
        r = -1.0 - self._w_c * self._c[s_seg] + (self._R_g if s_seg == self._g else 0.0)
        self._t += 1
        terminado = (s_seg == self._g) or (self._t >= self._H)
        self._s = s_seg
        return s_seg, r, terminado


def trajetoria_greedy(politica, P, s0, g, max_passos=20):
    """Trajetória de s0 até g assumindo que o paciente cumpre a instrução sempre
    que esta é exequível (P[a, s, a] > 0); caso contrário segue a transição mais provável.
    politica: ndarray (|S|,) com a ação de cada estado."""
    s, traj = int(s0), [int(s0)]
    for _ in range(max_passos):
        if s == g:
            break
        a = int(politica[s])
        s = a if P[a, s, a] > 0 else int(np.argmax(P[a, s]))
        traj.append(s)
    return traj


def plot_curvas(curvas, nomes, janela=50, titulo="", ylabel="Retorno por episódio"):
    """curvas: lista de ndarrays (n_sementes, n_episodios). Desenha média móvel ± 1 d.p."""
    plt.figure(figsize=(7, 4))
    k = np.ones(janela) / janela
    for C, nome in zip(curvas, nomes):
        C = np.atleast_2d(C)
        m = np.convolve(C.mean(0), k, mode="valid")
        sd = np.convolve(C.std(0), k, mode="valid")
        x = np.arange(janela, C.shape[1] + 1)
        plt.plot(x, m, label=nome)
        plt.fill_between(x, m - sd, m + sd, alpha=0.2)
    plt.xlabel("Episódio")
    plt.ylabel(ylabel)
    plt.title(titulo)
    plt.legend()
    plt.tight_layout()


def plot_politica(politica, c, g, titulo=""):
    """Mostra a ação escolhida em cada estado e o índice de compensação c(s)."""
    S = len(c)
    fig, ax = plt.subplots(figsize=(7, 3))
    cores = ["tab:green" if s == g else plt.cm.Reds(0.2 + 0.8 * c[s]) for s in range(S)]
    ax.bar(range(S), c, color=cores)
    for s in range(S):
        if s != g:
            ax.annotate(f"→{int(politica[s])}", (s, c[s]), ha="center", va="bottom")
    ax.set_xticks(range(S))
    ax.set_xlabel("Estado s (centróide)")
    ax.set_ylabel("c(s)")
    ax.set_title(titulo + f"  (alvo g = {g})")
    plt.tight_layout()

def atribuir_estados(seq, ficheiro="estados.npz"):
    """Estado (índice do centróide mais próximo) de cada pose de uma sequência (T, 66).
    As poses são normalizadas com normalizar_poses seguido da aplicação do z-score."""
    E = np.load(ficheiro)
    Z = (normalizar_pose(seq) - E["media"]) / E["escala"]
    return np.argmin(((Z[:, None, :] - E["centroides"][None]) ** 2).sum(-1), axis=1)


# --------------------------------------------------------------------------------------------
# Índice de compensação c(s)
# --------------------------------------------------------------------------------------------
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
