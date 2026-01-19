import pprint
import random

import experiment1.optimizer.sdk as sdk
import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.grid_search.grid_search_options as gs_options
from experiment1.optimizer.common.common_types import MINIMIZE, MAXIMIZE, STRATEGY


def estimate_func(candidates) -> list:
    result = []
    for candidate in candidates:
        candidate = com_type.get_parameters(candidate)
        result.append(
            com_type.build_parameters_and_estimation(
                parameters=candidate,
                estimation=random.random()
            )
        )
    return result

N_COMBINATIONS = 10000
# N_COMBINATIONS = None
N_STEP_COMBINATIONS = 10
OBJECTIVE = STRATEGY[MAXIMIZE]
ALGORITHM = sdk.ALGORITHM_TYPES[sdk.GRID_SEARCH]
VOCABS = {
    "growth": ['linear', 'flat', 'logistic'],
    "n_changepoints": [10, 20, 30, 40, 50],
    "changepoint_range": [0.1, 0.2, 0.3, 0.5],
    "seasonality_mode": ["additive", 'multiplicative'],
    # "seasonalities": {"monthly": {"name": "monthly", "period": 30.5, "fourier_order": 5}},
    "seasonality_prior_scale": [0.01, 0.05, 1.0, 10.0],
    "changepoint_prior_scale": [0.001, 0.01, 0.1, 1.0],
    "mcmc_samples": [100, 200, 300, 500, 1000],
    "interval_width": [0.2, 0.3, 0.4, 0.5, 0.8, 1.0],
    "uncertainty_samples": [100, 200, 300, 500, 1000],
    "scaling": ['absmax', 'minmax'],
    "smooth": [False, True],
    # yearly_seasonality / weekly_seasonality / daily_seasonality: 'auto' | bool | int (int = число Фурье-термов).
    "yearly_seasonality": [False, True],
    "weekly_seasonality": [False, True],
    "daily_seasonality": [False, True],
    "history": [30, 60, 90, 120, 150, 180],
    "granularity": ["D"]
}

# создание опций
options = gs_options.create_grid_search_options(vocabularies=VOCABS,
                                                n_step_combinations=N_STEP_COMBINATIONS,
                                                n_combinations=N_COMBINATIONS,
                                                objective_type=OBJECTIVE)
pprint.pprint("options")
pprint.pprint(options)


# первый цикл алгоритма
candidates, state = sdk.first_generate(algorithm=ALGORITHM,
                                       vocabularies=VOCABS,
                                       options=options)

pprint.pprint("candidates")
pprint.pprint(candidates)
pprint.pprint("state")
pprint.pprint(state)


estimate_candidates = estimate_func(candidates)

result, state = sdk.optimize(algorithm=ALGORITHM,
                             vocabularies=VOCABS,
                             estimated_candidates=estimate_candidates,
                             state=state)

pprint.pprint("result")
pprint.pprint(result)
pprint.pprint("state")
pprint.pprint(state)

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