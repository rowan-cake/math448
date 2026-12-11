import numpy as np
import matplotlib.pyplot as plt
import math
import scipy.stats as stats

from matplotlib import patheffects

# One unit delivers 30 cm over one hectare; Whistler-blackcomb covers about 3307 hectares.
UNITS_PER_DELIVERY = 3307

def theta_func(T,dt):
   # Number of time points (including 0)
    N = math.floor(T/dt) + 1

    # Generate list of time points
    t = np.arange(N) * dt
    f = np.zeros(t.shape)

    m = 1600
    a = 561
    for i in range(N):
        day = 365 * t[i]  # Days since November 1, 2035
        if day < 26:  # Rise from the November 1 baseline to the first peak
            f[i] = m + a * (1 - np.cos(np.pi * day / 26)) / 2
        elif day <= 54:  # November 27 to December 25: 28-day cycle
            f[i] = m + a * np.cos(2 * np.pi * (day - 26) / 28)
        else:  # December 25 to March 27: 93-day cycle
            f[i] = m + a * np.cos(2 * np.pi * (day - 54) / 93)
    return f
    


def sim_OU_meanReverting(k,sig,x0,T,dt,rng=None): 
    # Number of time points (including 0)
    N = math.floor(T/dt) + 1

    # Generate list of time points
    t = np.arange(N) * dt

    # set up array for holding solution 
    x = np.zeros(t.shape)   # initialized to all 0

    # set initial point
    x[0] = x0
    theta_t = theta_func(T,dt)
    normal = np.random.normal if rng is None else rng.normal
    # solve SDE numerically
    for i in range(1, N):
        x[i] = x[i-1] + k*(theta_t[i-1]-x[i-1])*dt + sig*np.sqrt(dt)*normal()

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




def spot_strategy_cost(daily_spot, peak_days):
    total_cost = 0.0
    for peak_day in peak_days:
        for offset in (-1, 0, 1):
            total_cost += UNITS_PER_DELIVERY * daily_spot[peak_day + offset]
    return total_cost


def forward_strategy_cost(daily_spot, peak_days, r):
    signing_day = 14  # November 1 is day zero. so therefore nov 15th is 14
    signing_spot = daily_spot[signing_day]
    total_cost = 0.0
    for peak_day in peak_days:
        for offset in (-1, 0, 1):
            years_to_delivery = (peak_day + offset - signing_day)/365 #which is just T-t but put in years for intrest rate param
            delivery_price = signing_spot * np.exp(r * years_to_delivery) # using the u(t,X_t)=0 assumption
            total_cost += UNITS_PER_DELIVERY * delivery_price
    return total_cost


if __name__ == "__main__":
    dt = 1/365 # 365 days
    T = 170 * dt  # November 1, 2035 through April 19, 2036, inclusive
    path,t,theta_t = sim_OU_meanReverting(k=100, sig=4500, x0=1600, T = T, dt = dt,rng=np.random.default_rng(448))
    dates = np.datetime64("2035-11-01") + np.rint(t * 365).astype("timedelta64[D]")
    plt.plot(dates, path, label="Snow spot price(X_t)", alpha=0.7)
    plt.plot(dates, theta_t, label="theta(t)")


    peak_days = [26, 54, 147]
    total_cost = spot_strategy_cost(path, peak_days)
    #print(f"Strategy 1 (buy at spot), nine-delivery cost: ${total_cost:,.2f}")

    fig, ax = plt.subplots(figsize=(6.1, 3.4), layout="constrained")
    spot_color = "#17365D"
    target_color = "#94601C"

    ax.plot(dates, path, color=spot_color, linewidth=2,
            label=r"Spot price $X_t$")
    ax.plot(dates, theta_t, color=target_color, linewidth=2.5,
            linestyle="--", label=r"Time dependant mean $\theta(t)$")
    ax.scatter(dates[peak_days], theta_t[peak_days], marker="D", s=36,
               facecolor="white", edgecolor=target_color, linewidth=1.5,
               zorder=3)

    ax.set_xticks(dates[[0, *peak_days, -1]],
                  ["Nov 1", "Nov 27", "Dec 25", "Mar 27", "Apr 19"])
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Snow price ($ per unit)", fontsize=12)
    ax.tick_params(labelsize=11)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1),
              ncols=2, fontsize=11, frameon=False)

    fig.savefig("figure1.pdf")



   ## PLOT 2

    forward_cost = forward_strategy_cost(path, peak_days, r=0.04)
    print(f"Strategy 2 (lock in on Nov 15), nine-delivery cost: ${forward_cost:,.2f}")




    plt.scatter(dates[peak_days], theta_t[peak_days], color="tab:orange", zorder=3)
    plt.xticks(dates[[0, 26, 54, 147, -1]], ["Nov 1", "Nov 27", "Dec 25", "Mar 27", "Apr 19"])
    plt.ylabel("Price (model units)")
    # forwardCurve = forwardPrice(spot=path,T=1,dt = 0.01,K=9,r=0.04)
    # plt.plot(t,forwardCurve,label="forward curve")
    plt.legend()

    # Simulate both strategies on the same 1000 price paths
    num_simulations = 10000
    spot_costs = np.zeros(num_simulations)
    forward_costs = np.zeros(num_simulations)
    for i in range(num_simulations):
        simulated_path, _, _ = sim_OU_meanReverting(k=100, sig=4500, x0=1700, T=T, dt=dt)
        spot_costs[i] = spot_strategy_cost(simulated_path, peak_days)
        forward_costs[i] = forward_strategy_cost(simulated_path, peak_days, r=0.04)

    print(f"spot cost mean = {spot_costs.mean():,.2f}")
    print(f"forward cost mean = {forward_costs.mean():,.2f}")
        

    spot_millions = spot_costs / 1e6
    forward_millions = forward_costs / 1e6
    bins = np.histogram_bin_edges(
        np.concatenate([spot_millions, forward_millions]), bins=50
    )

    fig2, (ax_spot, ax_forward) = plt.subplots(
        1, 2, figsize=(6.1, 3.4), sharex=True, sharey=True,
        layout="constrained",
    )

    for ax, costs, title, color in [
        (ax_spot, spot_millions, "Buy at spot", "#17365D"),
        (ax_forward, forward_millions, "Lock in on Nov 15", "#94601C"),
    ]:
        mean = costs.mean()
        ax.hist(costs, bins=bins, color=color, edgecolor="white", linewidth=0.4)

        mean_line = ax.axvline(
            mean, color="black", linestyle=":", linewidth=2.5, zorder=3
        )
        mean_line.set_path_effects([
            patheffects.withStroke(linewidth=4, foreground="white")
        ])
        ax.set_title(f"{title}\nMean: ${mean:.2f}M", fontsize=11)
        ax.tick_params(labelsize=11)

    ax_spot.set_ylabel("Simulated winters", fontsize=12)
    fig2.supxlabel("Total cost ($ millions)", fontsize=12)
    fig2.savefig("figure2.pdf")
    plt.show()
