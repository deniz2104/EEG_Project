from src.eda.eda_orchestrator import EDAOrchestrator

def run():
    eda = EDAOrchestrator()
    eda.run_initial_visuals()
    eda.run_general_visuals()
    eda.run_final_visuals()

if __name__ == "__main__": run()