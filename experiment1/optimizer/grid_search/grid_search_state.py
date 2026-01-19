from pydantic import TypeAdapter, PositiveInt
from dataclasses import dataclass
from typing import (
    Dict, List,
    TypeAlias, Any, TypedDict
)

from experiment1.optimizer.common.common_types import STRATEGY_TYPES, Strategy, is_in_class
import experiment1.optimizer.grid_search.grid_search as grid_search

import experiment1.optimizer.common.common_errors as com_err

class GRID_SEARCH_STATE_FIELD:
    INDEX_FIELD = "index"
    BEST_VECTORS_FIELD = "best_vectors"
    N_COMBINATIONS_FIELD = "n_combinations"
    N_STEP_COMBINATIONS_FIELD = "n_step_combinations"
    N_CARTESIAN_PRODUCT_FIELD = "n_cartesian_product"
    OBJECTIVE_TYPE_FIELD = "objective_type"

EstimatorVectors: TypeAlias = List[Dict[str, Any]]

@dataclass
class GridSearchState:
    best_vectors: EstimatorVectors
    n_combinations: int
    n_step_combinations: int
    index: int
    n_cartesian_product: int
    objective_type: Strategy


def build_state(vocabs: dict,
                best_vectors: EstimatorVectors = None,
                n_combinations: int = 100,
                n_step_combinations: int = 1,
                index: int = 0,
                objective_type: Strategy = STRATEGY_TYPES.MINIMIZE) -> Dict:
    if best_vectors is None:
        best_vectors = []
    return {GRID_SEARCH_STATE_FIELD.BEST_VECTORS_FIELD: best_vectors,
            GRID_SEARCH_STATE_FIELD.N_COMBINATIONS_FIELD: n_combinations,
            GRID_SEARCH_STATE_FIELD.N_STEP_COMBINATIONS_FIELD: n_step_combinations,
            GRID_SEARCH_STATE_FIELD.INDEX_FIELD: index,
            GRID_SEARCH_STATE_FIELD.N_CARTESIAN_PRODUCT_FIELD: grid_search.cartesian_product_size(vocabs),
            GRID_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD: objective_type}


def is_optimization_done(state: dict) -> bool:
    index = get_index(state)
    n_combinations = get_n_combinations(state)
    n_cartesian_product = get_n_cartesian_product(state)
    return index >= min(n_combinations, n_cartesian_product)


def get_best_vectors(state: dict) -> EstimatorVectors:
    return state[GRID_SEARCH_STATE_FIELD.BEST_VECTORS_FIELD]


def get_n_combinations(state: dict) -> int:
    return state[GRID_SEARCH_STATE_FIELD.N_COMBINATIONS_FIELD]


def get_n_step_combination(result: dict) -> int:
    return result[GRID_SEARCH_STATE_FIELD.N_STEP_COMBINATIONS_FIELD]


def get_index(state: dict) -> int:
    return state[GRID_SEARCH_STATE_FIELD.INDEX_FIELD]


def get_n_cartesian_product(result: dict) -> int:
    return result[GRID_SEARCH_STATE_FIELD.N_CARTESIAN_PRODUCT_FIELD]


def get_objective_type(state: dict) -> Strategy:
    return state[GRID_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD]


def validate_state_dict(state: dict,
                        f_name: str
                        ) -> None:
    
    try:
        adapter = TypeAdapter(GridSearchState)
        validated_data = adapter.validate_python(state)
    except Exception as e:
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат типа State: {state} в функции {f_name}")
        

def check_state_parameters_in_dict(state: dict,
                                  f_name: str
                                  ) -> None:
    
    if state[GRID_SEARCH_STATE_FIELD.N_COMBINATIONS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_combinations: {state} в функции {f_name}",
        )
        
    if state[GRID_SEARCH_STATE_FIELD.N_STEP_COMBINATIONS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_step_combinations: {state} в функции {f_name}",
        )

    if state[GRID_SEARCH_STATE_FIELD.INDEX_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра index: {state} в функции {f_name}",
        )

    if state[GRID_SEARCH_STATE_FIELD.N_CARTESIAN_PRODUCT_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_cartesian_product: {state} в функции {f_name}",
        )

    if not is_in_class(STRATEGY_TYPES, state[GRID_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD]):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра objective_type: {state} в функции {f_name}",
        )
