"""
================================================================================
GYMWEIGHT-GA: Punto de entrada CLI
================================================================================
Ejecuta el algoritmo genetico desde la terminal y genera reportes/graficas.
Para la interfaz web, usar: streamlit run app.py
================================================================================
"""

from ga_engine import GymConfig, run_ga, plot_convergence, plot_layout, report_top_3


if __name__ == "__main__":
    cfg = GymConfig()
    print("Ejecutando GymWeight-GA...")
    final_pop, history, _stats = run_ga(cfg, pop_size=80, n_generations=200, n_pairs=40)

    plot_convergence(history, "gymweight_convergence.png")
    plot_layout(final_pop[0], cfg, "gymweight_layout.png")

    report = report_top_3(final_pop, cfg)
    print("\n" + report)
    with open("gymweight_report.txt", "w") as f:
        f.write(report)
