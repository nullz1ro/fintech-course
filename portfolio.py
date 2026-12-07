import csv
import json
import math
import random


config_file = "example.json"
output_file = "portfolio.csv"


def draw_noise(params, rng):
    if "min" in params:
        return [rng.uniform(a, b) for a, b in zip(params["min"], params["max"], strict=True)]
    return [rng.gauss(mean, math.sqrt(var)) for mean, var in zip(params["mean"], params["variance"], strict=True)]


def simulate(config):
    T = config["T"]
    initial = config["initial"]
    b, phi, kappa = (list(initial[key]) for key in ("b", "phi", "kappa"))
    gamma = initial["gamma"]
    noise = config["noise"]
    jumps = {jump["t"]: jump["delta_kappa"] for jump in config["jumps"]}
    rng = random.Random(config.get("seed"))

    yield [0, *b, *phi, gamma, *kappa]

    for t in range(T):
        rho = draw_noise(noise["rho"], rng)
        dphi = draw_noise(noise["delta_phi"], rng)
        dgamma = draw_noise(noise["delta_gamma"], rng)[0]

        next_b = [(1 - phi[0] - gamma) * b[0] + rho[0]]
        next_b.extend(phi[i - 1] * b[i - 1] + rho[i] for i in range(1, 8))
        b = next_b
        phi = [p + delta for p, delta in zip(phi, dphi, strict=True)]
        phi[0] += kappa[0]
        gamma += kappa[1] + dgamma
        kappa = [k + d for k, d in zip(kappa, jumps.get(t, (0, 0)))]
        yield [t + 1, *b, *phi, gamma, *kappa]


with open(config_file, encoding="utf-8") as file:
    config = json.load(file)

columns = ["t"] + [f"b{i}" for i in range(8)] + [f"phi{i}" for i in range(7)] + ["gamma", "kappa1", "kappa2"]

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    writer.writerows(simulate(config))
