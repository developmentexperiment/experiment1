from pydantic import TypeAdapter
from typing import Literal, TypedDict
from dataclasses import dataclass

import experiment1.optimizer.common.common_errors as com_err


class ALGORITHM_TYPES:
    GRID_SEARCH = "grid_search"
    GENETIC_SEARCH = "genetic_search"

type Algorithm = Literal["grid_search", "genetic_search"]

class PARAMETER_AND_ESTIMATION_FIELD:
    INDEX_FIELD = "index"
    PARAMETERS_FIELD = "parameters"
    ESTIMATION_FIELD = "estimation"

class STRATEGY_TYPES:
    MAXIMIZE = "maximize"
    MINIMIZE = "minimize"

type Strategy = Literal["maximize", "minimize"]

def check_maximize(type_: Strategy) -> bool:
    return type_ == STRATEGY_TYPES.MAXIMIZE

def check_minimize(type_: Strategy) -> bool:
    return type_ == STRATEGY_TYPES.MINIMIZE

def validate_algorithm(algorithm: Algorithm,
                       f_name: str
                       ) -> None:
    if not isinstance(algorithm, str):
        raise com_err.OptimizerError(
            com_err.VALIDATION_ERROR_CODE,
            f"Неверный формат типа algorithm: {algorithm} в функции {f_name}",
        )
        
def check_algorithm(algorithm: Algorithm,
                    f_name: str
                    ) -> None:
    if not is_in_class(ALGORITHM_TYPES, algorithm):
        raise com_err.OptimizerError(
            com_err.VALIDATION_ERROR_CODE,
            f"Неверный формат типа algorithm: {algorithm} в функции {f_name}",
        )

def is_in_class(cls, value):
    return value in cls.__dict__.values()

@dataclass
class ParameterAndEstimation:
    parameters: dict
    estimation: float

def build_parameters_and_estimation(parameters: dict = None,
                                    estimation: float = -1.0) -> dict:
    if parameters is None:
        parameters = {}
    return {
        PARAMETER_AND_ESTIMATION_FIELD.PARAMETERS_FIELD: parameters,
        PARAMETER_AND_ESTIMATION_FIELD.ESTIMATION_FIELD: estimation,
    }

def get_parameters(result: dict) -> dict:
    return result[PARAMETER_AND_ESTIMATION_FIELD.PARAMETERS_FIELD]

def get_estimation(result: dict) -> float:
    return result[PARAMETER_AND_ESTIMATION_FIELD.ESTIMATION_FIELD]

@dataclass
class ParametersAndEstimations:
    values: list[ParameterAndEstimation]


def validate_parameters_and_estimations_in_dict(pars_ests: list,
                                                f_name: str
                                                ) -> None:
    if not isinstance(pars_ests, list):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат списка типа ParametersAndEstimation: {pars_ests} в функции {f_name}")
    for par_est in pars_ests:
        try:
            adapter = TypeAdapter(ParameterAndEstimation)
            validated_data = adapter.validate_python(par_est)
        except Exception as e:
            raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                            f"Неверный формат типа ParametersAndEstimation: {par_est} в функции {f_name}")
        

def check_parameters_and_estimations_parameters_in_dict(pars_ests: list,
                                                        f_name: str
                                                        ) -> None:
    if len(pars_ests) == 0:
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                        f"Параметр estimated_candidates не может быть пустым: "
                        f"{pars_ests} в функции {f_name}")
    for par_est in pars_ests:
        try:
            adapter = TypeAdapter(ParameterAndEstimation)
            validated_data = adapter.validate_python(par_est)
        except Exception as e:
            raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                            f"Неверный формат типа ParametersAndEstimation: {par_est} в функции {f_name}")

def validate_vocabularies(vocab: dict,
                          f_name: str,
                          ) -> None:
    
    # базовая проверка типа
    if not isinstance(vocab, dict):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат параметра vocabularies: {vocab} в функции {f_name}")

    # проверка что все значения в словаре - list
    if not all(isinstance(item, list) for item in vocab.values()):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат значений в параметре vocabularies: "
                        f"{vocab} в функции {f_name}")
    
    # проверка что все ключи в словаре - str
    if not all(isinstance(item, str) for item in vocab.keys()):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат ключей в параметре vocabularies: "
                        f"{vocab} в функции {f_name}")

def check_vocabularies_parameters_in_dict(vocab: dict,
                                          f_name: str,
                                          ) -> None:
    # проверка что в словаре есть значения
    if len(vocab) == 0:
        raise com_err.OptimizerError(com_err.PARAMETER_ERROR_CODE,
                        f"Параметр vocabularies не может быть пустым: "
                        f"{vocab} в функции {f_name}")

    # проверка что все значения в словаре - list
    if not all(isinstance(item, list) and len(item) != 0 for item in vocab.values()):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат значений в параметре vocabularies: "
                        f"{vocab} в функции {f_name}")

    # проверка что все ключи в словаре - str
    if not all(isinstance(item, str) for item in vocab.keys()):
        raise com_err.OptimizerError(com_err.VALIDATION_ERROR_CODE,
                        f"Неверный формат ключей в параметре vocabularies: "
                        f"{vocab} в функции {f_name}")
