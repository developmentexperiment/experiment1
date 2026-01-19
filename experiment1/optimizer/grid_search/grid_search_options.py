from pydantic import TypeAdapter
from typing import Optional, TypedDict
from dataclasses import dataclass

from experiment1.optimizer.common.common_types import STRATEGY_TYPES, Strategy, is_in_class
import experiment1.optimizer.common.common_errors as com_err
import experiment1.optimizer.common.common_types as com_type


class GRID_SEARCH_FIELDS:
    GRID_SEARCH_ALGORITHM = "grid_search_algorithm"
    N_STEP_COMBINATIONS_FIELD = "n_step_combinations"
    N_COMBINATIONS_FIELD = "n_combinations"
    OBJECTIVE_TYPE_FIELD = "objective_type"
    VOCABULARIES_FIELD = "vocabularies"


def cartesian_product_size(vocabs):
    if not vocabs:
        return 0

    result = 1
    for seq in vocabs:
        seq = vocabs[seq]
        result *= len(seq)
    return result

@dataclass
class GridSearchOptions:
    vocabularies: dict
    n_step_combinations: int
    n_combinations: int
    objective_type: Strategy


def get_vocabularies(options: dict) -> dict:
    return options[GRID_SEARCH_FIELDS.VOCABULARIES_FIELD]


def get_n_combinations(options: dict) -> int:
    return options[GRID_SEARCH_FIELDS.N_COMBINATIONS_FIELD]


def get_n_step_combinations(options: dict) -> int:
    return options[GRID_SEARCH_FIELDS.N_STEP_COMBINATIONS_FIELD]


def get_objective_type(options: dict) -> Strategy:
    return options[GRID_SEARCH_FIELDS.OBJECTIVE_TYPE_FIELD]


def create_grid_search_options(vocabularies: dict[str, list],
                               n_step_combinations: int = 10,
                               n_combinations: Optional[int] = None,
                               objective_type: Strategy = STRATEGY_TYPES.MINIMIZE, ) -> dict:
    if n_combinations is None:
        n_combinations = cartesian_product_size(vocabularies)

    return {GRID_SEARCH_FIELDS.VOCABULARIES_FIELD: vocabularies,
            GRID_SEARCH_FIELDS.N_STEP_COMBINATIONS_FIELD: n_step_combinations,
            GRID_SEARCH_FIELDS.N_COMBINATIONS_FIELD: n_combinations,
            GRID_SEARCH_FIELDS.OBJECTIVE_TYPE_FIELD: objective_type}


def validate_options_dict(options: dict, 
                          f_name: str) -> None:
    try:
        adapter = TypeAdapter(GridSearchOptions)
        validated_data = adapter.validate_python(options)
    except Exception as e:
        raise com_err.OptimizerError(
            com_err.VALIDATION_ERROR_CODE,
            f"Неверный формат типа Options: {options} в функции {f_name}",
        )

def check_option_parameters_in_dict(options: dict,
                                    f_name: str
                                    ) -> None:
    
    if options[GRID_SEARCH_FIELDS.N_STEP_COMBINATIONS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_step_combinations: {options} в функции {f_name}",
        )
        
    if options[GRID_SEARCH_FIELDS.N_COMBINATIONS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_combinations: {options} в функции {f_name}",
        )

    if not is_in_class(STRATEGY_TYPES, options[GRID_SEARCH_FIELDS.OBJECTIVE_TYPE_FIELD]):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра objective_type: {options} в функции {f_name}",
        )
    com_type.validate_vocabularies(options[GRID_SEARCH_FIELDS.VOCABULARIES_FIELD], f_name)
    com_type.check_vocabularies_parameters_in_dict(options[GRID_SEARCH_FIELDS.VOCABULARIES_FIELD], f_name)
