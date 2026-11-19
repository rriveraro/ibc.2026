import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from matplotlib import pyplot as plt
from scipy.stats import betabinom, beta


# Datos: conversiones (n) y tamaño (N) de cada grupo, por mes
data = pd.read_csv("datos/01-Incrementalidad.csv", encoding="utf-8-sig")

def serie(tipo):
    return data[data["Tipo"] == tipo]["online_schedules"].to_numpy()


meses = data["Mes"].unique()
T = len(meses)

#[ conversiones , tamaño del grupo] C: control, T: tratamiento :
n_C, N_C = serie("Eventos CG"), serie("Usuarios CG")
n_T, N_T = serie("Eventos Tratamiento"), serie("Usuarios Tratamiento")

#likehood (p_t):
likelihood_cg = np.column_stack([n_C, N_C-n_C])
likelihood_tg = np.column_stack([n_T, N_T-n_T])


#1.1 pasaje de mensajes

def forward(likelihood, lam, prior0=(1,20)):
    T = len(likelihood)
    forward_prior = np.zeros((T, 2))
    forward_posterior = np.zeros((T, 2))
    
    forward_prior[0] = prior0
    
    for t in range(T):
        forward_posterior[t] = forward_prior[t] + likelihood[t]
        if t+1 < T:
            forward_prior[t+1] = lam * forward_posterior[t]
    return forward_prior, forward_posterior

def backward(likelihood, lam, prior0=(0,0)):
    T=len(likelihood)
    backward_posterior=np.zeros((T,2))
    backward_prior = np.zeros((T,2))
    
    backward_prior[T-1]=prior0
    
    for t in range(T-1, -1, -1):
        backward_posterior[t] = backward_prior[t] + likelihood[t]
        if t > 0:
            backward_prior[t-1] = lam * backward_posterior[t]
    return backward_prior, backward_posterior

#----------------------------------------------------------------------------
#Calculamos el lamba
#----------------------------------------------------------------------------

#lam_grid=np.linspace(0.01, 1, 100)
lam_grid = np.logspace(-6, 0, 200)

#----------------------------------------------------------------------------
#CG
#----------------------------------------------------------------------------

evidencias_cg = []

for lam in lam_grid:
    forwardPrior_cg, forwardPosterior_cg = forward(likelihood_cg, lam)    
    backwardPrior_cg, backwardPosterior_cg = backward(likelihood_cg, lam)

    withinPrior_cg = forwardPrior_cg + backwardPrior_cg
    
    ev = np.sum(betabinom.logpmf(n_C, N_C, withinPrior_cg[:, 0], withinPrior_cg[:, 1]))   
    
    evidencias_cg.append(ev)

lam_cg = lam_grid[np.argmax(evidencias_cg)]

plt.plot(lam_grid, evidencias_cg)
plt.axvline(lam_cg, color="gray", ls="--")
plt.xlabel("lambda"); plt.ylabel("log-evidencia_cg")
plt.show()


#----------------------------------------------------------------------------
#TG
#----------------------------------------------------------------------------

evidencias_tg = []

for lam in lam_grid:
    forwardPrior_tg, forwardPosterior_tg = forward(likelihood_tg, lam)    
    backwardPrior_tg, backwardPosterior_tg = backward(likelihood_tg, lam)

    withinPrior_tg = forwardPrior_tg + backwardPrior_tg
    
    ev = np.sum(betabinom.logpmf(n_C, N_C, withinPrior_tg[:, 0], withinPrior_tg[:, 1]))   
    
    evidencias_tg.append(ev)

lam_tg = lam_grid[np.argmax(evidencias_tg)]

plt.plot(lam_grid, evidencias_tg)
plt.axvline(lam_tg, color="gray", ls="--")
plt.xlabel("lambda"); plt.ylabel("log-evidencia_tg")
plt.show()

#print(lam_tg, np.argmax(evidencias_tg))
'''
plt.plot(lam_grid, evidencias_tg)
plt.axvline(lam_tg, color="gray", ls="--")
plt.xscale("log")
plt.xlabel("lambda (escala log)"); plt.ylabel("log-evidencia_tg")
plt.show()
'''

#----------------------------------------------------------------------------
#Pasaje de mensajes
#----------------------------------------------------------------------------


#----------------------------------------------------------------------------
#CG
#----------------------------------------------------------------------------
    
forwardPrior_cg, forwardPosterior_cg = forward(likelihood_cg, lam_cg)    
backwardPrior_cg, backwardPosterior_cg = backward(likelihood_cg, lam_cg)

withinPrior_cg = forwardPrior_cg + backwardPrior_cg
posterior_cg = withinPrior_cg + likelihood_cg


#----------------------------------------------------------------------------
#TG
#----------------------------------------------------------------------------
    
forwardPrior_tg, forwardPosterior_tg = forward(likelihood_tg, lam_tg)    
backwardPrior_tg, backwardPosterior_tg = backward(likelihood_tg, lam_tg)

withinPrior_tg = forwardPrior_tg + backwardPrior_tg
posterior_tg = withinPrior_tg + likelihood_tg


x = np.arange(T)

fig, ax = plt.subplots(figsize=(8, 4.5))
for c, (nombre, post, n, N) in enumerate([
    ("Control", posterior_cg, n_C, N_C),
    ("Tratamiento", posterior_tg, n_T, N_T),
]):
    a, b = post[:, 0], post[:, 1]
    media = a / (a + b)
    bajo = beta.ppf(0.025, a, b)
    alto = beta.ppf(0.975, a, b)

    ax.plot(x, media, color=f"C{c}", lw=2, label=f"{nombre} (media posterior)")
    ax.fill_between(x, bajo, alto, color=f"C{c}", alpha=0.2)
    ax.plot(x, n / N, "o", color=f"C{c}", label=f"{nombre} (frecuencia observada)")

ax.set_xticks(x, meses)
ax.set_ylabel("Desempeño")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()


#----------------------------------------------------------------------------
#P(q_t > p_t | Datos)
#----------------------------------------------------------------------------

M= 100000
p=np.random.beta(posterior_cg[:,0], posterior_cg[:,1],(M,T))
q=np.random.beta(posterior_tg[:,0], posterior_tg[:,1], (M,T))

p_pasaje = (q>p).mean(axis=0)  # un valor por mes: P(q_t > p_t | datos)


p_sep = np.random.beta(1 + n_C, 20 + N_C - n_C, (M, T))
q_sep = np.random.beta(1 + n_T, 20 + N_T - n_T, (M, T))
p_mes = (q_sep > p_sep).mean(axis=0)

print("Mes     P(q>p) pasaje   P(q>p) mes por separado")
for t, mes in enumerate(meses):
    print(f"{mes}  {p_pasaje[t]:13.3f}  {p_mes[t]:23.3f}")


x = np.arange(T)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(x, p_pasaje, "k-o", label="Pasaje de mensajes")
ax.plot(x, p_mes, "o--", color="gray", label="Mes por separado")
ax.axhline(0.95, color="k", ls=":", lw=1)
ax.set_xticks(x, meses)
ax.set_ylim(0, 1.02)
ax.set_ylabel("P(q > p | datos)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()


'''
al analizar cada mes por separado, la empresa solo vería evidencia 
fuerte de que el tratamiento rinde más en algunos meses; 
con el modelo temporal ganan un mes más (marzo) y la conclusión 
se vuelve más estable, pero enero, febrero y agosto siguen sin 
alcanzar el 0,95.
'''


'''
#likelihood_cg = [(int(n), int(N-n)) for n, N in zip(n_C, N_C)]
forward_cg = (1,20)
forwardPosterior_cg = [(0,0)]*(T-1) #posterior de c/ paramtro en el tiempo
for t in range(T-1):
    forwardPosterior_cg[t] = likelihood_cg
'''