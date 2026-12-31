import numpy as np
from funcoes_aux_proj_rl import AmbienteFisio, trajetoria_greedy

def epsilon_greedy(Q, s, eps, rng):
    randomValue = rng.random()
    if randomValue < eps:
        a = rng.integers(Q.shape[1])
    else:
        a =  np.argmax(Q[s,:])
    return a

def q_learning(env, alpha, eps, gamma, numberEpisodios, seed, Q_est):
    Q = np.zeros((env.n_estados, env.n_acoes))
    retornos = []
    erros = []
    rng = np.random.default_rng(seed=seed)
    
    for episode in range(numberEpisodios):
        s = env.reset()
        retorno = 0 
        terminado = False 
        
        while not terminado:
            a = epsilon_greedy(Q, s, eps, rng )
            s_linha , r , terminado = env.step(a) # Pose seguinte e a recompensa
            alvo = r + gamma * np.max(Q[s_linha, :]) #Usa a melhor ação em s'
            Q[s, a] += alpha * (alvo - Q[s, a]) #Aproxima Q(s, a) do alvo
            retorno += r
            s = s_linha # Avança para a pose seguinte
    
        retornos.append(retorno)
        erro = np.max(np.abs(Q - Q_est))
        erros.append(erro)
        
    return Q, retornos, erros

def SARSA(env, alpha, eps, gamma, numberEpisodios, seed, Q_est):
    Q = np.zeros((env.n_estados, env.n_acoes))
    retornos = []
    erros = []
    rng = np.random.default_rng(seed=seed)
    
    for episode in range(numberEpisodios):
        s = env.reset()
        a = epsilon_greedy(Q, s, eps, rng )
        retorno = 0 
        terminado = False 
        
        while not terminado:
            s_linha , r , terminado = env.step(a)
            a_linha = epsilon_greedy(Q, s_linha, eps, rng ) # Pose seguinte e a recompensa
            alvo = r + gamma * Q[s_linha, a_linha] #Usa a ação que vai mesmo executar
            Q[s, a] +=alpha * (alvo - Q[s, a])# Aproxima Q(s, a) do alvo
            retorno += r
            s = s_linha
            a = a_linha # Executa a ação já escolhida no passo seguinte
    
        retornos.append(retorno)
        erro = np.max(np.abs(Q - Q_est))
        erros.append(erro)
      
    return Q, retornos, erros