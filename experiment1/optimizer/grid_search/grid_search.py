from typing import Iterable

import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.grid_search.grid_search_state as gs_state
import experiment1.optimizer.grid_search.grid_search_options as gs_options
import experiment1.optimizer.common.common_errors as com_err


def cartesian_product_size(vocabs):
    if not vocabs:
        return 0

    result = 1
    for seq in vocabs:
        seq = vocabs[seq]
        result *= len(seq)
    return result

def index_to_product(vocabs: dict,
                     index: int) -> tuple:
    if index > cartesian_product_size(vocabs):
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                         "Индекс выходит за диапазон количества комбинаций в функции index_to_product")
    result = []
    for seq in reversed(vocabs):
        seq = vocabs[seq]
        index, pos = divmod(index, len(seq))
        result.append(seq[pos])
    return tuple(reversed(result))

def product_to_index(vocabs: dict,
                     combination: Iterable) -> int:
    index = 0
    multiplier = 1
    for seq, elem in zip(reversed(vocabs), reversed(combination)):
        seq = vocabs[seq]
        elem = combination[elem]
        pos = list(seq).index(elem)
        index += pos * multiplier
        multiplier *= len(seq)
    return index

def first_generate(vocabularies: dict[str, list],
                   options: dict) -> tuple[list, dict]:
    n_step_combinations = gs_options.get_n_step_combinations(options)
    n_combinations = gs_options.get_n_combinations(options)
    objective_type = gs_options.get_objective_type(options)

    state = gs_state.build_state(vocabs=vocabularies,
                                 n_combinations=n_combinations,
                                 n_step_combinations=n_step_combinations,
                                 objective_type=objective_type)

    candidates, state = next_generate(vocabulary=vocabularies,
                                      state=state)

    return candidates, state

def next_generate(vocabulary: dict[str, Iterable],
                  state: dict) -> tuple[list[dict], dict]:
    n_step = gs_state.get_n_step_combination(state)
    n_combinations = gs_state.get_n_combinations(state)
    cart_prod = gs_state.get_n_cartesian_product(state)
    index = gs_state.get_index(state)
    n_step = min(n_step, min(n_combinations, cart_prod) - index)

    result = []
    for i in range(index, index + n_step):
        values = index_to_product(vocabulary, i)
        idx_dict = dict(zip(vocabulary.keys(), values))
        idx_estimate_dict = com_type.build_parameters_and_estimation(parameters=idx_dict)
        result.append(idx_estimate_dict)

    state = gs_state.build_state(vocabs=vocabulary,
                                 best_vectors=gs_state.get_best_vectors(state),
                                 n_combinations=n_combinations,
                                 n_step_combinations=n_step,
                                 index=index + n_step,
                                 objective_type=gs_state.get_objective_type(state))
    return result, state

def optimize(vocabulary: dict[str, Iterable],
             results: Iterable,
             state: dict) -> tuple[dict, dict]:
    obj_type = gs_state.get_objective_type(state)
    vectors = gs_state.get_best_vectors(state)

    if not results:
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                        "results не могут быть пустыми в функции optimize")
    if com_type.check_minimize(obj_type):
        best_result = min(results, key=com_type.get_estimation)
    elif com_type.check_maximize(obj_type):
        best_result = max(results, key=com_type.get_estimation)

    if len(vectors) != 0:
        last_best = vectors[0]
        if com_type.check_minimize(obj_type):
            if com_type.get_estimation(last_best) < com_type.get_estimation(best_result):
                best_result = last_best
        elif com_type.check_maximize(obj_type):
            if com_type.get_estimation(last_best) > com_type.get_estimation(best_result):
                best_result = last_best

    vectors = [best_result]
    n_combinations = gs_state.get_n_combinations(state)
    state_idx = gs_state.get_index(state)

    state = gs_state.build_state(vocabs=vocabulary,
                                 best_vectors=vectors,
                                 n_combinations=n_combinations,
                                 n_step_combinations=gs_state.get_n_step_combination(state),
                                 index=state_idx,
                                 objective_type=obj_type)

    result = com_type.build_parameters_and_estimation(
        parameters=com_type.get_parameters(best_result),
        estimation=com_type.get_estimation(best_result))

    return result, state
