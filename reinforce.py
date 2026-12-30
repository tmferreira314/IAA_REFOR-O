import numpy as np
import matplotlib.pyplot as plt
from mdp_fisio import P, R, c, g, s0, avaliar_linear, V_vi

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
    
######################################################################################################
# PERGUNTA 5

# usa softmax para as probabilidades de cada instrucao no estado s
def softmax(theta, s): # e^teta / soma(e^teta)
    e = np.exp(theta[s]) 
    return e / np.sum(e)


# gradiente do log da politica, e_a - pi
def gradiente_log(theta, s, a):
    grad = -softmax(theta, s) # pi
    grad[a] += 1 # e_a 
    return grad


# faz um episodio completo 
def gerar_episodio(env, theta, rng):
    estados, acoes, recompensas = [], [], []
    s = env.reset() # comeca o episodio
    terminado = False
    while not terminado: # enquanto nao acabar o episodeo
        a = rng.choice(env.n_acoes, p=softmax(theta, s)) # instrucao aleatoria
        s_seg, r, terminado = env.step(a) # obtem a pose seguinte, recompensa, e flag se chegou ao final
        estados.append(s)
        acoes.append(a)
        recompensas.append(r)
        s = s_seg
    return estados, acoes, recompensas


# retorno futuro de cada passo
def retornos_futuros(recompensas, gamma):
    G = np.zeros(len(recompensas))
    soma = 0 # guarda o retorno do passo seguinte
    for t in range(len(recompensas) - 1, -1, -1): # percorre os passos do ultimo para o primeiro
        soma = recompensas[t] + gamma * soma # recompensa deste passo + gamma × recompensa do passo seguinte
        G[t] = soma # guarda o retorno futuro
    return G


def reinforce(env, alpha, gamma, n_episodios, seed, com_baseline, beta=0.1):
    rng = np.random.default_rng(seed) 
    theta = np.zeros((env.n_estados, env.n_acoes)) # politica inicial uniforme
    b = np.zeros(env.n_estados) # sem baseline fica sempre a 0
    retornos = []

    for _ in range(n_episodios): 
        estados, acoes, recompensas = gerar_episodio(env, theta, rng)
        G = retornos_futuros(recompensas, gamma)

        for t in range(len(estados)):
            s, a = estados[t], acoes[t]
            theta[s] += alpha * gamma**t * (G[t] - b[s]) * gradiente_log(theta, s, a)
            if com_baseline:
                b[s] += beta * (G[t] - b[s])

        retornos.append(np.sum(recompensas))
    return theta, b, np.array(retornos)

######################################################################################################
# Pergunta 5.a)

thetas_sem_baseline, retornos_sem_baseline = [], []
thetas_com_baseline, retornos_com_baseline = [], []

for i in range(10): # 10 seeds
    env = AmbienteFisio(P, c, g, s0, w_c=20, seed=100 + i)
    theta, b, ret = reinforce(env, 0.01, 0.95, 3000, seed=i, com_baseline=False)
    thetas_sem_baseline.append(theta); retornos_sem_baseline.append(ret)

    env = AmbienteFisio(P, c, g, s0, w_c=20, seed=100 + i)
    theta, b, ret = reinforce(env, 0.01, 0.95, 3000, seed=i, com_baseline=True)
    thetas_com_baseline.append(theta); retornos_com_baseline.append(ret)


######################################################################################################
# Pergunta 5.b)    

# passa as preferencias para uma tabela de probabilidades, como pi(a|s)
def politica_softmax(theta):
    K = theta.shape[0]
    return np.array([softmax(theta, s) for s in range(K)])

print("V*(s0) =", V_vi[s0].round(2)) # V otimo

for nome, thetas in [("Sem baseline", thetas_sem_baseline), ("Com baseline", thetas_com_baseline)]:
    V_s0, p_max = [], []
    for theta in thetas: # um theta por seed
        pi = politica_softmax(theta)
        V_s0.append(avaliar_linear(pi, P, R, g)[s0]) # V_so por seed e com/sem baseline
        p_max.append(np.max(pi, axis=1)) # maior probabilidade em cada estado

    print(nome)
    print("   V(s0) por seed:", np.round(V_s0, 2))
    print("   média:", np.mean(V_s0).round(2), " desvio padrão:", np.std(V_s0).round(2))
    print("   maior probabilidade por estado:", np.mean(p_max, axis=0).round(2))