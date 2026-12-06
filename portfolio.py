"""Моделирование миграций кредитного портфеля."""

import argparse
import csv
import json
import math
import random


def samplers(spec):
    """Отдельное распределение для каждой компоненты группы."""
    kind = spec["type"]
    if kind == "uniform":
        bounds = list(zip(spec["min"], spec["max"], strict=True))
        if any(lo > hi for lo, hi in bounds):
            raise ValueError("Минимум больше максимума")
        return [lambda rng, a=a, b=b: rng.uniform(a, b) for a, b in bounds]
    if kind == "normal":
        params = zip(spec["mean"], spec["variance"], strict=True)
        return [lambda rng, m=m, s=s: rng.gauss(m, s)
                for m, s in ((m, math.sqrt(v)) for m, v in params)]
    raise ValueError("Тип распределения должен быть uniform или normal")


def simulate(config):
    T = config["T"]
    if type(T) is not int or T < 0:
        raise ValueError("T должно быть целым неотрицательным числом")
    initial = config["initial"]
    b, phi, kappa = (list(initial[key]) for key in ("b", "phi", "kappa"))
    gamma = initial["gamma"]
    rho, dphi, dgamma = (samplers(config["noise"][key])
                         for key in ("rho", "delta_phi", "delta_gamma"))
    if tuple(map(len, (b, phi, kappa, rho, dphi, dgamma))) != (8, 7, 2, 8, 7, 1):
        raise ValueError("Проверьте размерности параметров в конфигурации")
    jumps = {}
    for jump in config["jumps"]:
        t, delta = jump["t"], jump["delta_kappa"]
        if type(t) is not int or not 0 <= t < T or t in jumps or len(delta) != 2:
            raise ValueError("Некорректный момент или размер скачка")
        jumps[t] = delta
    rng = random.Random(config.get("seed"))
    yield [0, *b, *phi, gamma, *kappa]
    for t in range(T):
        next_b = [(1 - phi[0] - gamma) * b[0] + rho[0](rng)]
        next_b.extend(phi[i-1] * b[i-1] + rho[i](rng) for i in range(1, 8))
        b = next_b
        phi = [p + draw(rng) for p, draw in zip(phi, dphi)]
        phi[0] += kappa[0]
        gamma += kappa[1] + dgamma[0](rng)
        kappa = [k + d for k, d in zip(kappa, jumps.get(t, (0, 0)))]
        yield [t + 1, *b, *phi, gamma, *kappa]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Файл параметров JSON")
    parser.add_argument("-o", "--output", default="portfolio.csv")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as file:
        rows = simulate(json.load(file))
    with open(args.output, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["t", *(f"b{i}" for i in range(8)),
                         *(f"phi{i}" for i in range(7)), "gamma", "kappa1", "kappa2"])
        writer.writerows(rows)
