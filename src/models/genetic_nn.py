import numpy as np
import tensorflow as tf

try:
    import pygad
    import pygad.kerasga
    PYGAD_AVAILABLE = True
except ImportError:
    pygad = None
    PYGAD_AVAILABLE = False


def build_ga_classifier_model(input_dim: int, hidden_units: int = 8) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(hidden_units, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])


def build_ga_regressor_model(input_dim: int, hidden_units: int = 8) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(hidden_units, activation="relu"),
        tf.keras.layers.Dense(1, activation="linear"),
    ])


def train_model_with_ga(
    model: tf.keras.Model,
    X_data: np.ndarray,
    y_data: np.ndarray,
    is_regression: bool = False,
    num_generations: int = 40,
    sol_per_pop: int = 12,
    num_parents_mating: int = 6,
    stop_callback=None,
):
    if not PYGAD_AVAILABLE:
        raise ImportError(
            "Бібліотека 'pygad' не встановлена. Встановіть її командою: pip install pygad"
        )

    if num_parents_mating > sol_per_pop:
        num_parents_mating = max(2, sol_per_pop // 2)

    X_arr = np.asarray(X_data, dtype=np.float32)
    y_arr = np.asarray(y_data, dtype=np.float32).reshape(-1, 1)

    keras_ga = pygad.kerasga.KerasGA(model=model, num_solutions=sol_per_pop)
    fitness_history: list[float] = []

    def fitness_func(_ga_instance, solution, _sol_idx):
        weights_matrix = pygad.kerasga.model_weights_as_matrix(
            model=model,
            weights_vector=solution,
        )
        model.set_weights(weights=weights_matrix)
        preds = model(X_arr, training=False).numpy()

        if is_regression:
            error = float(np.mean(np.abs(y_arr - preds)))
        else:
            probs = np.clip(preds, 1e-7, 1.0 - 1e-7)
            bce = -np.mean(y_arr * np.log(probs) + (1.0 - y_arr) * np.log(1.0 - probs))
            error = float(bce)

        return 1.0 / (error + 1e-6)

    def on_generation(ga_instance):
        best_sol, best_fit, _ = ga_instance.best_solution()
        fitness_history.append(float(best_fit))
        if callable(stop_callback) and stop_callback():
            return "stop"
        return None

    ga_instance = pygad.GA(
        num_generations=num_generations,
        num_parents_mating=num_parents_mating,
        initial_population=keras_ga.population_weights,
        fitness_func=fitness_func,
        on_generation=on_generation,
        suppress_warnings=True,
    )
    ga_instance.run()

    best_solution, best_fitness, best_idx = ga_instance.best_solution()
    best_weights_matrix = pygad.kerasga.model_weights_as_matrix(
        model=model,
        weights_vector=best_solution,
    )
    model.set_weights(weights=best_weights_matrix)

    final_preds = model(X_arr, training=False).numpy()
    if is_regression:
        mae = float(np.mean(np.abs(y_arr - final_preds)))
        metrics = {"best_fitness": float(best_fitness), "mae": mae}
    else:
        pred_labels = (final_preds >= 0.5).astype(np.float32)
        acc = float(np.mean(pred_labels == y_arr))
        metrics = {"best_fitness": float(best_fitness), "accuracy": acc}

    return {
        "model": model,
        "fitness_history": fitness_history,
        "best_fitness": float(best_fitness),
        "best_solution_idx": int(best_idx),
        "metrics": metrics,
        "predictions": final_preds,
    }