import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
import os

def generate_pv_output(days, raw_PV, time_interval_minutes=60, max_output=4, noise_std=0.5):
    """
    Generate a PV output profile for a given number of days.
    """
    samples_per_day = int((24 * 60) / time_interval_minutes)
    time = np.linspace(0, 24 - (time_interval_minutes / 60), samples_per_day)

    sunrise_hour = 6
    sunset_hour = 18
    pv_day = np.zeros(samples_per_day)
    daylight_mask = np.array((time >= sunrise_hour) & (time <= sunset_hour))
    pv_day = max_output * raw_PV * daylight_mask

    pv_week_list = []
    for d in range(days):
        daily_noise = np.random.normal(0, noise_std * max_output, samples_per_day)
        # Adding a noise factor
        pv_week_list.extend(list(pv_day*0.9 + (pv_day * daily_noise)*0.1))
    
    pv_week = np.array(pv_week_list)
    pv_week[pv_week < 0] = 0  # No negative values
    return pv_week

class HEMS_BESS_EV_Env(gym.Env):
    def __init__(self, raw_PV, raw_demand, seed=None):
        super().__init__()
        self.time_step_minutes = 60
        self.total_duration_hours = 3*24  # 3 days
        self.steps = int((self.total_duration_hours * 60) / self.time_step_minutes)

        # System parameters
        self.raw_PV = raw_PV
        self.raw_demand = raw_demand
        self.bess_capacity = 13.0
        self.ev_capacity = 60.0
        self.bess_charge_efficiency = 0.9
        self.ev_charge_efficiency = 0.9
        self.max_bess_charge_rate = 6.0
        self.max_ev_charge_rate = 7.0
        self.bess_soc_target = 0.9
        self.bess_target_penalty = 20

        # EV constraints
        self.arrival_hour = 17
        self.departure_hour = 8
        self.arrival_soc_fraction = 0.5
        self.departure_soc_target = 0.9
        self.departure_penalty = 90
        self.charge_penalty = 0.01

        # Spaces
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0, high=100, shape=(5,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self._precompute_profiles()
        self.reset(seed=seed)

    def _generate_pv_output(self, days, raw_PV, time_interval_minutes=60, max_output=4, noise_std=0.5):
        return generate_pv_output(days, raw_PV, time_interval_minutes, max_output, noise_std)
    
    def _precompute_profiles(self):
        intervals_15min = 60 // self.time_step_minutes
        steps_in_day = 24 * intervals_15min
        self._ev_availability = np.array([
            ((t % steps_in_day) >= (self.arrival_hour * intervals_15min)) or 
            ((t % steps_in_day) < (self.departure_hour * intervals_15min))
            for t in range(self.steps)
        ])

        Off_peak_tou = 8.7 / 50
        Mid_peak_tou = 12.2 / 50
        On_peak_tou  = 18.2 / 50
        TOU_pattern = (
            [Off_peak_tou]*7*intervals_15min +
            [Mid_peak_tou]*4*intervals_15min +
            [On_peak_tou]*6*intervals_15min +
            [Mid_peak_tou]*2*intervals_15min +
            [Off_peak_tou]*5*intervals_15min
        )
        self._grid_price = np.array(TOU_pattern * (self.total_duration_hours // 24))

        # PV and load profiles
        self._renewable_gen = self._generate_pv_output(self.total_duration_hours // 24, raw_PV=self.raw_PV)
        self._load_demand = np.tile(self.raw_demand, self.total_duration_hours // 24) + np.random.normal(2, 1, self.steps)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.time_step = 0
        self.bess_state_of_charge = self.bess_capacity * 0.5
        self.ev_state_of_charge = self.ev_capacity * 0.5
        return self._get_observation(), {}

    def _get_observation(self):
        return np.array([
            self.bess_state_of_charge,
            self.ev_state_of_charge,
            self._load_demand[self.time_step],
            self._renewable_gen[self.time_step],
            self._grid_price[self.time_step]
        ], dtype=np.float32)

    def step(self, action):
        bess_action, ev_action = action
        intervals_15min = 60 // self.time_step_minutes
        steps_in_day = 24 * intervals_15min

        bess_charge_rate = self.max_bess_charge_rate * bess_action
        ev_charge_rate = self.max_ev_charge_rate * ev_action if self._ev_availability[self.time_step] else 0.0

        time_factor = self.time_step_minutes / 60.0
        bess_energy = bess_charge_rate * time_factor * self.bess_charge_efficiency
        ev_energy = ev_charge_rate * time_factor * self.ev_charge_efficiency

        # EV arrival
        if (self.time_step % steps_in_day) == (self.arrival_hour * intervals_15min):
            self.ev_state_of_charge = self.ev_capacity * self.arrival_soc_fraction
        else:
            self.ev_state_of_charge = np.clip(
                self.ev_state_of_charge + ev_energy, 0, self.ev_capacity
            )

        # BESS SoC
        self.bess_state_of_charge = np.clip(
            self.bess_state_of_charge + bess_energy, 0, self.bess_capacity
        )

        bess_target_reward = 0.0
        if ((self.time_step % steps_in_day) == (3 * intervals_15min)) or ((self.time_step % steps_in_day) == (6 * intervals_15min)):
            if self.bess_state_of_charge < self.bess_capacity * self.bess_soc_target:
                bess_target_reward = -self.bess_target_penalty

        # Departure penalties
        ev_departure_penalty_2 = 0.0
        if (self.time_step % steps_in_day) == (self.departure_hour * intervals_15min):
            if self.ev_state_of_charge < self.ev_capacity * self.departure_soc_target:
                ev_departure_penalty_2 = self.departure_penalty

        ev_departure_penalty_1 = 0.0
        if (self.time_step % steps_in_day) == (4 * intervals_15min):
            if self.ev_state_of_charge < self.ev_capacity * self.departure_soc_target * 0.5:
                ev_departure_penalty_1 = self.departure_penalty * 0.5

        charge_reward = -self.charge_penalty * (np.abs(bess_charge_rate) + np.abs(ev_charge_rate))
        
        net_load = (
            self._load_demand[self.time_step] -
            self._renewable_gen[self.time_step] +
            bess_charge_rate +
            ev_charge_rate
        )
        grid_cost = max(0, net_load) * self._grid_price[self.time_step] * time_factor
        reward = (-grid_cost - ev_departure_penalty_1 - ev_departure_penalty_2 + charge_reward + bess_target_reward) / 100

        done = self.time_step >= self.steps - 1
        truncated = False

        if not done:
            self.time_step += 1

        return self._get_observation(), reward, done, truncated, {}

    def render(self):
        print(f"Time step: {self.time_step}")
        print(f"BESS SoC: {self.bess_state_of_charge:.2f} kWh")
        print(f"EV SoC: {self.ev_state_of_charge:.2f} kWh")

if __name__ == "__main__":
    # raw PV data
    raw_PV = np.load('raw_PV_data.npy')
    # raw demand data
    raw_demand = np.load('raw_demand_data.npy')
    env = HEMS_BESS_EV_Env(raw_PV=raw_PV, raw_demand=raw_demand, seed=8)
    eval_env = HEMS_BESS_EV_Env(raw_PV=raw_PV, raw_demand=raw_demand, seed=8)
    log_path = "./logs/"
    os.makedirs(log_path, exist_ok=True)
    #Create Evalcallback
    eval_callback = EvalCallback(
        eval_env,
        eval_freq=2000,               # Evaluate every 5000 timesteps
        n_eval_episodes=5,            # Evaluate over 5 episodes
        log_path=log_path,
        best_model_save_path="./best_model/",
        deterministic=True,
        render=False
    )
    model = SAC("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=1_000, callback= eval_callback)
    # model.learn(total_timesteps=500_000, callback= eval_callback)
    # model.save("bess_ev_scheduling_model")


