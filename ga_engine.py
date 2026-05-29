"""
================================================================================
GYMWEIGHT-GA: Motor del Algoritmo Genetico
================================================================================
Logica del AG extraida de main.py para separar motor de interfaz.
Todas las funciones de optimizacion, evaluacion y visualizacion CLI.
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Callable


# ============================================================================
# 1. CONFIGURACION DEL PROBLEMA
# ============================================================================
@dataclass
class GymConfig:
    """Parametros fisicos y logicos del gimnasio."""
    W: float = 30.0
    H: float = 20.0
    R: int = 5
    C_max: float = 500.0
    rho: float = 1.5

    machines: np.ndarray = field(default_factory=lambda: np.array([
        [ 2.0,  3.0, 180.0, 10.0],
        [ 5.0,  3.0, 140.0,  8.0],
        [ 8.0,  3.0,  60.0,  6.0],
        [12.0,  3.0,  80.0,  7.0],
        [ 2.0, 10.0, 120.0,  9.0],
        [ 6.0, 10.0,  90.0,  8.0],
        [10.0, 10.0,  70.0,  7.0],
        [15.0, 10.0,  50.0,  6.0],
        [20.0,  5.0,  40.0,  5.0],
        [25.0, 12.0,  25.0,  5.0],
        [20.0, 15.0,  35.0,  4.0],
    ]))

    exclusion_zones: List[Tuple[float, float, float, float]] = field(
        default_factory=lambda: [
            (13.0, 12.0, 18.0, 18.0),
            ( 0.0, 17.0, 30.0, 20.0),
            (27.0,  0.0, 30.0, 10.0),
        ]
    )

    traffic_zones: List[Tuple[float, float, float, float]] = field(
        default_factory=lambda: [
            (13.0, 12.0, 18.0, 18.0),
            ( 0.0, 17.0, 30.0, 20.0),
        ]
    )


# ============================================================================
# 2. INDIVIDUO
# ============================================================================
@dataclass
class Individual:
    coords: np.ndarray
    assign: np.ndarray
    fitness: float = 0.0
    f1: float = 0.0
    f2: float = 0.0
    f3: float = 0.0


# ============================================================================
# 3. FUNCION DE APTITUD
# ============================================================================
def evaluate_fitness(ind: Individual, cfg: GymConfig) -> None:
    machines = cfg.machines
    xm = machines[:, 0]
    ym = machines[:, 1]
    dm = machines[:, 2]
    fm = machines[:, 3]

    Xr = ind.coords[ind.assign, 0]
    Yr = ind.coords[ind.assign, 1]

    delta = np.sqrt((xm - Xr) ** 2 + (ym - Yr) ** 2)
    f1 = float(np.sum(fm * dm * delta))

    C_r = np.zeros(cfg.R)
    for r in range(cfg.R):
        C_r[r] = np.sum(dm[ind.assign == r])

    f2 = float(np.std(C_r))

    f3 = 0.0
    for r in range(cfg.R):
        x, y = ind.coords[r]
        for (x0, y0, x1, y1) in cfg.traffic_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                mask = ind.assign == r
                f3 += float(np.sum(fm[mask] * dm[mask]))
            else:
                dx = max(x0 - x, 0, x - x1)
                dy = max(y0 - y, 0, y - y1)
                d_edge = np.hypot(dx, dy)
                if d_edge < 1.0:
                    f3 += (1.0 - d_edge) * 50.0

    f4 = 0.0
    for r in range(cfg.R):
        x, y = ind.coords[r]
        if not (0 <= x <= cfg.W and 0 <= y <= cfg.H):
            f4 += 1000.0
    for r in range(cfg.R):
        x, y = ind.coords[r]
        for (x0, y0, x1, y1) in cfg.exclusion_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                f4 += 800.0
    for r in range(cfg.R):
        if C_r[r] > cfg.C_max:
            f4 += (C_r[r] - cfg.C_max) * 5.0
    for i in range(cfg.R):
        for j in range(i + 1, cfg.R):
            d_ij = np.linalg.norm(ind.coords[i] - ind.coords[j])
            if d_ij < cfg.rho:
                f4 += (cfg.rho - d_ij) * 200.0

    # --- Normalizar objetivos para que contribuyan equitativamente ---
    # f1_scale: esfuerzo teorico si cada maquina estuviera a media diagonal
    half_diag = np.hypot(cfg.W, cfg.H) / 2.0
    f1_scale = float(np.sum(fm * dm)) * half_diag
    if f1_scale < 1.0:
        f1_scale = 1.0
    # f2_scale: maximo desbalance posible (toda la carga en 1 rack)
    total_demand = float(np.sum(dm))
    f2_scale = total_demand / cfg.R  # desv. estandar si 1 rack tiene todo
    if f2_scale < 1.0:
        f2_scale = 1.0
    # f3_scale: penalizacion de referencia
    f3_scale = float(np.sum(fm * dm)) * 0.1
    if f3_scale < 1.0:
        f3_scale = 1.0

    Phi1 = 1.0 / (1.0 + f1 / f1_scale)
    Phi2 = 1.0 / (1.0 + f2 / f2_scale)
    Phi3 = 1.0 / (1.0 + f3 / f3_scale)
    Phi4 = 1.0 / (1.0 + f4)   # penalizacion sin normalizar (debe ser cero)

    ind.f1 = f1
    ind.f2 = f2
    ind.f3 = f3
    ind.fitness = Phi1 * Phi2 * Phi3 * Phi4


# ============================================================================
# 4. INICIALIZACION
# ============================================================================
def initialize_population(pop_size: int, cfg: GymConfig,
                          rng: np.random.Generator) -> List[Individual]:
    M = cfg.machines.shape[0]
    population = []
    for _ in range(pop_size):
        coords = np.column_stack([
            rng.uniform(0, cfg.W, cfg.R),
            rng.uniform(0, cfg.H, cfg.R),
        ])
        assign = rng.integers(0, cfg.R, size=M)
        ind = Individual(coords=coords, assign=assign)
        evaluate_fitness(ind, cfg)
        population.append(ind)
    return population


# ============================================================================
# 5. SELECCION POR TORNEO
# ============================================================================
def generate_pairs(pop: List[Individual], n_pairs: int,
                   rng: np.random.Generator, k: int = 3
                   ) -> List[Tuple[Individual, Individual]]:
    pairs = []
    for _ in range(n_pairs):
        parents = []
        for _ in range(2):
            contenders = rng.choice(len(pop), size=k, replace=False)
            winner = max(contenders, key=lambda i: pop[i].fitness)
            parents.append(pop[winner])
        pairs.append((parents[0], parents[1]))
    return pairs


# ============================================================================
# 6. CRUZA
# ============================================================================
def crossover(p1: Individual, p2: Individual, cfg: GymConfig,
              rng: np.random.Generator) -> Tuple[Individual, Individual]:
    alpha = rng.random()
    c1_coords = alpha * p1.coords + (1 - alpha) * p2.coords
    c2_coords = (1 - alpha) * p1.coords + alpha * p2.coords

    M = p1.assign.shape[0]
    mask = rng.random(M) < 0.5
    c1_assign = np.where(mask, p1.assign, p2.assign)
    c2_assign = np.where(mask, p2.assign, p1.assign)

    child1 = Individual(coords=c1_coords, assign=c1_assign)
    child2 = Individual(coords=c2_coords, assign=c2_assign)
    evaluate_fitness(child1, cfg)
    evaluate_fitness(child2, cfg)
    return child1, child2


# ============================================================================
# 7. MUTACION
# ============================================================================
def mutate(ind: Individual, cfg: GymConfig, rng: np.random.Generator,
           p_coord: float = 0.2, p_assign: float = 0.15,
           sigma: float = 1.0) -> None:
    for r in range(cfg.R):
        if rng.random() < p_coord:
            ind.coords[r, 0] += rng.normal(0, sigma)
            ind.coords[r, 1] += rng.normal(0, sigma)
            ind.coords[r, 0] = np.clip(ind.coords[r, 0], 0, cfg.W)
            ind.coords[r, 1] = np.clip(ind.coords[r, 1], 0, cfg.H)
    for m in range(ind.assign.shape[0]):
        if rng.random() < p_assign:
            ind.assign[m] = rng.integers(0, cfg.R)
    evaluate_fitness(ind, cfg)


# ============================================================================
# 8. PODA
# ============================================================================
def prune(pop: List[Individual], pop_size: int) -> List[Individual]:
    pop.sort(key=lambda ind: ind.fitness, reverse=True)
    return pop[:pop_size]


# ============================================================================
# 9. BUCLE PRINCIPAL DEL AG
# ============================================================================
def run_ga(
    cfg: GymConfig,
    pop_size: int = 80,
    n_generations: int = 200,
    n_pairs: int = 40,
    seed: int = 42,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> Tuple[List[Individual], List[float], dict]:
    rng = np.random.default_rng(seed)
    population = initialize_population(pop_size, cfg, rng)
    history = []

    # Estadisticas de la poblacion inicial (linea base para comparacion)
    initial_f1_avg = float(np.mean([ind.f1 for ind in population]))
    initial_f1_best = float(min(ind.f1 for ind in population))
    initial_f2_avg = float(np.mean([ind.f2 for ind in population]))

    # Inmigracion: cada N generaciones reemplazar los peores con individuos frescos
    immigration_interval = max(10, n_generations // 10)
    immigration_count = max(2, pop_size // 10)

    for gen in range(n_generations):
        pairs = generate_pairs(population, n_pairs, rng)
        offspring = []
        for p1, p2 in pairs:
            c1, c2 = crossover(p1, p2, cfg, rng)
            # Mutacion adaptativa: mas agresiva al inicio, moderada despues
            progress = gen / n_generations
            p_c = 0.3 * (1 - progress) + 0.1
            p_a = 0.25 * (1 - progress) + 0.1
            sig = 2.0 * (1 - progress) + 0.5
            mutate(c1, cfg, rng, p_coord=p_c, p_assign=p_a, sigma=sig)
            mutate(c2, cfg, rng, p_coord=p_c, p_assign=p_a, sigma=sig)
            offspring.extend([c1, c2])
        population.extend(offspring)

        # Inmigracion periodica para mantener diversidad
        if gen % immigration_interval == 0 and gen > 0:
            immigrants = initialize_population(immigration_count, cfg, rng)
            population.extend(immigrants)

        population = prune(population, pop_size)
        best = population[0]
        history.append(best.fitness)

        if progress_callback is not None:
            progress_callback(gen, n_generations, best.fitness)
        elif gen % 20 == 0 or gen == n_generations - 1:
            print(f"Gen {gen:3d} | fitness={best.fitness:.6e} "
                  f"| f1={best.f1:8.1f} | f2={best.f2:6.2f} | f3={best.f3:6.1f}")

    stats = {
        "initial_f1_avg": initial_f1_avg,
        "initial_f1_best": initial_f1_best,
        "initial_f2_avg": initial_f2_avg,
    }
    return population, history, stats


def run_ga_diverse(
    cfg: GymConfig,
    pop_size: int = 100,
    n_generations: int = 200,
    n_pairs: int = 40,
    seed: int = 42,
    n_islands: int = 3,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> Tuple[List[Individual], List[float], dict]:
    """Ejecuta n_islands corridas independientes del AG con diferentes semillas.
    Retorna una poblacion combinada donde los primeros n_islands individuos
    son los mejores de cada isla (garantiza diversidad en el top 3).
    """
    best_per_island = []
    best_history = []
    best_stats = None
    best_global_fitness = -1.0

    gens_per_island = n_generations
    total_work = n_islands * gens_per_island

    for island in range(n_islands):
        island_seed = seed + island * 1000

        def island_callback(gen, total, fit):
            if progress_callback:
                global_gen = island * gens_per_island + gen
                progress_callback(global_gen, total_work, fit)

        pop, history, stats = run_ga(
            cfg, pop_size=pop_size, n_generations=gens_per_island,
            n_pairs=n_pairs, seed=island_seed,
            progress_callback=island_callback,
        )
        best_per_island.append(pop[0])

        if pop[0].fitness > best_global_fitness:
            best_global_fitness = pop[0].fitness
            best_history = history
            best_stats = stats

    # Ordenar islas por fitness
    best_per_island.sort(key=lambda ind: ind.fitness, reverse=True)

    # Construir poblacion final: top de cada isla primero, luego relleno
    combined = best_per_island
    return combined, best_history, best_stats


# ============================================================================
# 10. VISUALIZACION CLI (Matplotlib)
# ============================================================================
def plot_convergence(history: List[float], path: str) -> None:
    plt.figure(figsize=(9, 4.5))
    plt.plot(history, linewidth=2, color="#1A3C6E")
    plt.title("Convergencia del Fitness - GymWeight-GA")
    plt.xlabel("Generacion")
    plt.ylabel("Fitness del mejor individuo")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_layout(best: Individual, cfg: GymConfig, path: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, cfg.W)
    ax.set_ylim(0, cfg.H)
    ax.set_aspect("equal")
    ax.set_title("Distribucion optima de racks - GymWeight")

    for (x0, y0, x1, y1) in cfg.exclusion_zones:
        ax.add_patch(patches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            facecolor="#ffdddd", edgecolor="#cc0000",
            hatch="//", alpha=0.6, label="_Zona exclusion"))

    machines = cfg.machines
    ax.scatter(machines[:, 0], machines[:, 1],
               c="#1A3C6E", s=120, marker="s", label="Maquinas", zorder=3)
    for i, (x, y, d, f) in enumerate(machines):
        ax.annotate(f"M{i}\n{int(d)}kg", (x, y),
                    textcoords="offset points", xytext=(8, 5), fontsize=8)

    ax.scatter(best.coords[:, 0], best.coords[:, 1],
               c="#e67300", s=250, marker="*", label="Racks", zorder=4,
               edgecolors="black", linewidths=1)
    for r, (x, y) in enumerate(best.coords):
        ax.annotate(f"R{r}", (x, y),
                    textcoords="offset points", xytext=(10, -5),
                    fontsize=10, fontweight="bold")

    for m in range(machines.shape[0]):
        r = best.assign[m]
        ax.plot([machines[m, 0], best.coords[r, 0]],
                [machines[m, 1], best.coords[r, 1]],
                color="gray", linewidth=0.8, alpha=0.6, zorder=1)

    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def report_top_3(population: List[Individual], cfg: GymConfig) -> str:
    lines = ["=" * 70,
             "REPORTE: TOP 3 INDIVIDUOS",
             "=" * 70]
    for rank, ind in enumerate(population[:3], 1):
        lines.append(f"\n--- Puesto #{rank} ---")
        lines.append(f"Fitness = {ind.fitness:.6e}")
        lines.append(f"  f1 (esfuerzo traslado)    : {ind.f1:12.2f}")
        lines.append(f"  f2 (desbalance de carga)  : {ind.f2:12.2f}")
        lines.append(f"  f3 (riesgo congestion)    : {ind.f3:12.2f}")
        lines.append("  Coordenadas de racks:")
        for r, (x, y) in enumerate(ind.coords):
            C_r = float(np.sum(cfg.machines[ind.assign == r, 2]))
            lines.append(f"    R{r}: ({x:5.2f}, {y:5.2f})  "
                         f"carga={C_r:6.1f} kg")
    lines.append("=" * 70)
    return "\n".join(lines)
