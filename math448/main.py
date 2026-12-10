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

    m = 2500
    a = 750
    for i in range(N):
        day = 365 * t[i]  # Days since November 1, 2035
        if day < 26:  # Rise from the November 1 baseline to the first peak
            f[i] = m + a * (1 - np.cos(np.pi * day / 26)) / 2
        elif day <= 54:  # November 27 to December 25: 28-day cycle
            f[i] = m + a * np.cos(2 * np.pi * (day - 26) / 28)
        else:  # December 25 to March 27: 93-day cycle
            f[i] = m + a * np.cos(2 * np.pi * (day - 54) / 93)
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
        u[i] = spot[i]-K*np.exp(-r*(T-t[i]))

    return u


# One unit delivers 30 cm over one hectare; Vail covers about 2,152 hectares.
UNITS_PER_DELIVERY = 2152


def spot_strategy_cost(daily_spot, peak_days):
    total_cost = 0.0
    for peak_day in peak_days:
        for offset in (-1, 0, 1):
            total_cost += UNITS_PER_DELIVERY * daily_spot[peak_day + offset]
    return total_cost


def forward_strategy_cost(daily_spot, peak_days, annual_rate):
    signing_day = 14  # November 1 is day zero. so therefore nov 15th is 14
    signing_spot = daily_spot[signing_day]
    total_cost = 0.0
    for peak_day in peak_days:
        for offset in (-1, 0, 1):
            years_to_delivery = (peak_day + offset - signing_day)/365 #which is just T-t but put in years for intrest rate param
            delivery_price = signing_spot * np.exp(annual_rate * years_to_delivery) # using the u(t,X_t)=0 assumption
            total_cost += UNITS_PER_DELIVERY * delivery_price
    return total_cost

if __name__ == "__main__":
    dt = 1/365 # 365 days
    T = 170 * dt  # November 1, 2035 through April 19, 2036, inclusive
    path,t,theta_t = sim_OU_meanReverting(k=100, sig=4000, x0=2500, T = T, dt = dt)
    dates = np.datetime64("2035-11-01") + np.rint(t * 365).astype("timedelta64[D]")
    plt.plot(dates, path, label="Snow spot price", alpha=0.7)
    plt.plot(dates, theta_t, label="Seasonal target")


    peak_days = [26, 54, 147]
    total_cost = spot_strategy_cost(path, peak_days)
    print(f"Strategy 1 (buy at spot), nine-delivery cost: ${total_cost:,.2f}")
    forward_cost = forward_strategy_cost(path, peak_days, annual_rate=0.04)
    print(f"Strategy 2 (lock in on Nov 15), nine-delivery cost: ${forward_cost:,.2f}")


    plt.scatter(dates[peak_days], theta_t[peak_days], color="tab:orange", zorder=3)
    plt.xticks(dates[[0, 26, 54, 147, -1]], ["Nov 1", "Nov 27", "Dec 25", "Mar 27", "Apr 19"])
    plt.ylabel("Price (model units)")
    # forwardCurve = forwardPrice(spot=path,T=1,dt = 0.01,K=9,r=0.04)
    # plt.plot(t,forwardCurve,label="forward curve")
    plt.legend()
    plt.show()
