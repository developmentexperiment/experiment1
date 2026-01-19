import pprint

import experiment1.optimizer.sdk as sdk
import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.grid_search.grid_search_options as gs_options


# решаемая задача
# x^2 + y^2 - 1 -> minimize

def equation(x: float, y: float) -> float:
    return x * x + y * y - 1

def estimate_func(candidates) -> list:
    result = []
    for candidate in candidates:
        candidate = com_type.get_parameters(candidate)
        result.append(
            com_type.build_parameters_and_estimation(
                parameters=candidate,
                estimation=equation(candidate["x"], candidate["y"]) # mse
            )
        )
    return result


# параметры запуска
N_COMBINATIONS = 100
N_STEP_COMBINATIONS = 3
OBJECTIVE = sdk.STRATEGY_TYPES.MAXIMIZE
ALGORITHM = sdk.ALGORITHM_TYPES.GRID_SEARCH
VOCABS = {
    "x": list(range(-10, 10, 1)), # [-10, 10)
    "y": list(range(-10, 10, 1))
}


# создание опций
options = gs_options.create_grid_search_options(vocabularies=VOCABS,
                                                n_step_combinations=N_STEP_COMBINATIONS,
                                                n_combinations=None,
                                                objective_type=OBJECTIVE)

# первый цикл алгоритма
candidates, state = sdk.first_generate(algorithm=ALGORITHM,
                                       vocabularies=VOCABS,
                                       options=options)

estimate_candidates = estimate_func(candidates)

result, state = sdk.optimize(algorithm=ALGORITHM,
                             vocabularies=VOCABS,
                             estimated_candidates=estimate_candidates,
                             state=state)

# остальные циклы алгоритма

while not sdk.is_optimization_done(ALGORITHM, state):
    candidates, state = sdk.next_generate(algorithm=ALGORITHM,
                                          vocabularies=VOCABS,
                                          state=state)
    
    estimate_candidates = estimate_func(candidates)

    result, state = sdk.optimize(algorithm=ALGORITHM,
                                 vocabularies=VOCABS,
                                 estimated_candidates=estimate_candidates,
                                 state=state)

print("done")

if result is not None:
    pprint.pprint(com_type.get_parameters(result))
    pprint.pprint(com_type.get_estimation(result))
