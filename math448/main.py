import numpy as np
import matplotlib.pyplot as plt
import math
import scipy.stats as stats


def theta_func(T,dt):
   # Number of time points (including 0)
    N = math.floor(T/dt) + 1

    # Generate list of time points
    t = np.arange(N) * dt
    f = np.zeros(t.shape)

    m = 10
    a = -5
    p = 1/3 #note this would mean 3 peaks in a cycle (period vs frequency always trips me up lol)
    t_peak = 0.1
    for i in range(N):
        f[i] = m + a * np.cos(2 * np.pi / p * (t[i] - t_peak))
    return f
    


def sim_OU_meanReverting(k,sig,x0,T,dt): 
    # Number of time points (including 0)
    N = math.floor(T/dt) + 1

    # Generate list of time points
    t = np.arange(N) * dt

    # set up array for holding solution 
    x = np.zeros(t.shape)   # initialized to all 0

    # set initial point
    x[0] = x0
    theta_t = theta_func(T,dt)
    # solve SDE numerically
    for i in range(1, N):
        x[i] = x[i-1] + k*(theta_t[i-1]-x[i-1])*dt + sig*np.sqrt(dt)*np.random.normal()    

    return x,t,theta_t

def forwardPrice(spot,T,dt,K,r):
    # Number of time points (including 0)
    N = math.floor(T/dt) + 1


    # Generate list of time points
    t = np.arange(N) * dt
    u = np.zeros(t.shape)


    for i in range(N):
        u[i] = spot-K*np.exp(-r*(T-t[i]))

    return u




if __name__ == "__main__":
    path,t,theta_t = sim_OU_meanReverting(k=100, sig=20, x0=10, T = 1, dt = 0.01)
    plt.plot(t,path,label="snow spot price")
    plt.plot(t,theta_t,label="mean reverting theta function")
    forwardCurve = forwardPrice(spot=10,T=1,dt = 0.01,K=9,r=0.04)
    plt.plot(t,forwardCurve,label="forward curve")
    plt.legend()
    plt.ylim([-1,25])
    plt.show()