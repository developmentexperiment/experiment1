import pprint

import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.genetic_search.genetic_search_options as gen_options
import experiment1.optimizer.sdk as sdk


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
                estimation=equation(candidate["x"], candidate["y"])
            )
        )
    return result

BEST_GENOME_SIZE = 10
MUTANTS_SIZE = 10
CROSSOVER_SIZE = 10
NEWS_SIZE = 10
N_EPOCHS = 10
MUTATION_RATE_PROBABILITY = 0.1
RNG_SEED = 43
OBJECTIVE = sdk.STRATEGY_TYPES.MAXIMIZE
ALGORITHM = sdk.ALGORITHM_TYPES.GENETIC_SEARCH
VOCABS = {
    "x": list(range(-10, 11, 1)), # [-10, 10)
    "y": list(range(-10, 11, 1))
}

options = gen_options.create_genetic_search_options(vocabularies=VOCABS,
                                                    best_genome_size=BEST_GENOME_SIZE,
                                                    mutants_size=MUTANTS_SIZE,
                                                    crossover_size=CROSSOVER_SIZE,
                                                    news_size=NEWS_SIZE,
                                                    n_epochs=N_EPOCHS,
                                                    mutation_gene_probability=MUTATION_RATE_PROBABILITY,
                                                    objective_type=OBJECTIVE,
                                                    rng_seed=RNG_SEED)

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
