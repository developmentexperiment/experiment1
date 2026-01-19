import random
from typing import Iterable

import experiment1.optimizer.genetic_search.genetic_search_options as gas_options
import experiment1.optimizer.genetic_search.genetic_search_state as gas_state
import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.common.common_errors as com_err


def first_generate(vocabularies: dict[str, list],
                   options: dict) -> tuple[list[dict], dict]:

    state = __build_state_from_options(options)

    population_size = gas_options.get_population_size(options)
    rng_seed = gas_options.get_rng_seed(options)
    
    random.seed(rng_seed)
        
    population = __create_population(vocabularies, population_size)
    result = list(map(com_type.build_parameters_and_estimation, population))

    return result, state

def __build_state_from_options(options: dict) -> dict:
    population_size = gas_options.get_population_size(options)
    best_genome_size = gas_options.get_best_genome_size(options)
    mutants_size = gas_options.get_mutants_size(options)
    crossover_size = gas_options.get_crossover_size(options)
    news_size = gas_options.get_news_size(options)
    n_epochs = gas_options.get_n_epochs(options)
    mutation_gene_probability = gas_options.get_mutation_gene_probability(options)
    objective_type = gas_options.get_objective_type(options)
    rng_seed = gas_options.get_rng_seed(options)

    state = gas_state.build_state(population_size=population_size,
                                  best_genome_size=best_genome_size,
                                  mutants_size=mutants_size,
                                  crossover_size=crossover_size,
                                  news_size=news_size,
                                  n_epochs=n_epochs,
                                  epoch=1,
                                  mutation_gene_probability=mutation_gene_probability,
                                  objective_type=objective_type,
                                  rng_seed=rng_seed)
    return state

def __create_population(vocab: dict, population: int) -> list:
    pop = list()
    for i in range(population):
        indiv = {k: random.choice(v) for k, v in vocab.items()}
        pop.append(indiv)
    return pop

def next_generate(vocabularies: dict[str, list],
                  state: dict) -> tuple[list[dict], dict]:
    mutants_size = gas_state.get_mutants_size(state)
    crossover_size = gas_state.get_crossover_size(state)
    news_size = gas_state.get_news_size(state)

    gene_mutation_ration = gas_state.get_mutation_gene_probability(state)

    parents = gas_state.get_best_vectors(state)
    
    mutation_candidates = __choose_mutation_candidates(parents, mutants_size)
    mutation_parents = __mutation_population(mutation_candidates,
                                             vocabularies,
                                             gene_mutation_ration)

    crossover_parents = __choose_crossover_candidates(parents, crossover_size)
    crossover_children = __crossover_population(crossover_parents,
                                                vocabularies)

    new_children = __create_population(vocabularies, news_size)
    parents.extend(mutation_parents)
    parents.extend(crossover_children)
    parents.extend(new_children)

    state = __next_epoch(state)

    result = list(map(com_type.build_parameters_and_estimation, parents))

    return result, state

def __next_epoch(state: dict) -> dict:
    state = gas_state.build_state(best_vectors=gas_state.get_best_vectors(state),
                                  population_size=gas_state.get_population_size(state),
                                  best_genome_size=gas_state.get_best_genome_size(state),
                                  mutants_size=gas_state.get_mutants_size(state),
                                  crossover_size=gas_state.get_crossover_size(state),
                                  news_size=gas_state.get_news_size(state),
                                  n_epochs=gas_state.get_n_epochs(state),
                                  epoch=gas_state.get_epoch(state) + 1,
                                  mutation_gene_probability=gas_state.get_mutation_gene_probability(state),
                                  objective_type=gas_state.get_objective_type(state),
                                  rng_seed=gas_state.get_rng_seed(state))
    return state


def __choose_mutation_candidates(population: list[dict],
                                 n_candidates: int) -> list[dict]:
    return [random.choice(population) for _ in range(n_candidates)]

def __mutation_population(mutation_population: list[dict],
                          vocabs: dict[str, list],
                          gene_mutation_ratio: float = 0.1,
                          ) -> list[dict]:

    mutants = []
    
    for candidate in mutation_population:
        mutant = __mutate_genome(vocabs, 
                                 candidate, 
                                 gene_mutation_ratio)
        mutants.append(mutant)
    
    return mutants
    

def __mutate_genome(vocabs: dict[str, list],
                    candidate: dict,
                    gene_mutation_ratio: float = 0.1) -> dict:
    result = {}
    for gene, gene_list in vocabs.items():
        if random.random() <= gene_mutation_ratio:            
            result[gene] = __mutate_gene(gene_list)
        else:
            result[gene] = candidate[gene]
    return result

def __mutate_gene(gene_list: list[any]) -> any:
    return random.choice(gene_list)

def __get_parents_for_crossover(parents: list[dict]) -> tuple[dict, dict]:
    
    if len(parents) > 1:
        return random.sample(parents, 2)
    else:
        return parents[0], parents[0]

def __choose_crossover_candidates(population: list[dict],
                                  n_child_pairs: int) -> list[tuple[dict, dict]]:
    result = []    
    for _ in range(n_child_pairs):
        parent1, parent2 = __get_parents_for_crossover(population)
        result.append((parent1, parent2))
    return result

def __crossover_population(parents: list[tuple[dict, dict]],
                           vocabs: dict[str, list]) -> list[dict]:
    children = []
    for parent1, parent2 in parents:
        child = __crossover_genome(parent1, parent2, vocabs)
        children.append(child)
    return children

def __crossover_genome(parent1: dict,
                       parent2: dict,
                       vocabs: dict[str, list]) -> dict:
    child = dict()
    for gene, gene_list in vocabs.items():
        child[gene] = __crossover_gene(parent1[gene], 
                                       parent2[gene], 
                                       gene_list)
    return child

def __crossover_gene(gene1: any,
                     gene2: any,
                     gene_list: list[any]) -> any:
    return random.choice([gene1, gene2])

def optimize(vocabulary: dict[str, Iterable],
             results: list,
             state: dict) -> tuple[dict, dict]:

    obj_type = gas_state.get_objective_type(state)

    sorted_result = __sort_estimated_candidates(results, obj_type)

    top_parents = gas_state.get_best_genome_size(state)
    result = sorted_result[: top_parents]
    vectors = [com_type.get_parameters(i) for i in result]

    best_candidate = __get_best_candidate(result)

    state = gas_state.build_state(best_vectors=vectors,
                                  population_size=gas_state.get_population_size(state),
                                  best_genome_size=gas_state.get_best_genome_size(state),
                                  mutants_size=gas_state.get_mutants_size(state),
                                  crossover_size=gas_state.get_crossover_size(state),
                                  news_size=gas_state.get_news_size(state),
                                  n_epochs=gas_state.get_n_epochs(state),
                                  epoch=gas_state.get_epoch(state),
                                  mutation_gene_probability=gas_state.get_mutation_gene_probability(state),
                                  objective_type=gas_state.get_objective_type(state),
                                  rng_seed=gas_state.get_rng_seed(state))

    result = com_type.build_parameters_and_estimation(
        parameters=com_type.get_parameters(best_candidate),
        estimation=com_type.get_estimation(best_candidate))

    return result, state


def __sort_estimated_candidates(results: list, objective_type: com_type.Strategy) -> list:
    if not results:
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                        "Результаты для оптимизации не могут быть пустыми")
    sort_result = []
    if com_type.check_minimize(objective_type):
        sort_result = sorted(results, key=com_type.get_estimation)
    elif com_type.check_maximize(objective_type):
        sort_result = sorted(results, key=com_type.get_estimation, reverse=True)
    return sort_result

def __get_best_candidate(results: list) -> dict:
    if not results:
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                        "Результаты для оптимизации не могут быть пустыми")
    return results[0]
