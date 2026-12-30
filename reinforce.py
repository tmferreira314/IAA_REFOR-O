import numpy as np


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