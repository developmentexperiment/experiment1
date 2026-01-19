from pydantic import TypeAdapter, PositiveInt, confloat
from dataclasses import dataclass
from typing import (
    Dict, List, Tuple,
    TypeAlias, Any, Optional, TypedDict
)

from experiment1.optimizer.common.common_types import STRATEGY_TYPES, Strategy, is_in_class
import experiment1.optimizer.common.common_errors as com_err
import experiment1.optimizer.common.common_types as com_type

class GENETIC_SEARCH_OPTIONS_FIELD:
    VOCABULARIES_FIELD = "vocabularies"
    POPULATION_SIZE_FIELD = "population_size"
    BEST_GENOME_SIZE_FIELD = "best_genome_size"
    MUTANTS_SIZE_FIELD = "mutants_size"
    CROSSOVER_SIZE_FIELD = "crossover_size"
    NEWS_SIZE_FIELD = "news_size"
    N_EPOCHS_FIELD = "n_epochs"
    MUTATION_RATE_PROBABILITY_FIELD = "mutation_gene_probability"
    OBJECTIVE_TYPE_FIELD = "objective_type"
    RNG_SEED_FIELD = "rng_seed"

EstimatorVectors: TypeAlias = List[Tuple[float, Dict[str, Any]]]

@dataclass
class GeneticSearchOptions:
    vocabularies: dict
    population_size: PositiveInt

    best_genome_size: PositiveInt
    mutants_size: PositiveInt
    crossover_size: PositiveInt
    news_size: PositiveInt

    n_epochs: PositiveInt
    mutation_gene_probability: confloat(ge=0.0, le=1.0)
    objective_type: Strategy
    rng_seed: Optional[int]

def create_genetic_search_options(vocabularies: dict,
                                  best_genome_size: int = 100,
                                  mutants_size: int = 100,
                                  crossover_size: int = 100,
                                  news_size: int = 100,
                                  n_epochs: int = 50,
                                  mutation_gene_probability: float = 0.1,
                                  objective_type: Strategy = STRATEGY_TYPES.MINIMIZE,
                                  rng_seed: Optional[int] = None) -> dict:

    population_size = best_genome_size + mutants_size + crossover_size + news_size

    return {GENETIC_SEARCH_OPTIONS_FIELD.VOCABULARIES_FIELD: vocabularies,
            GENETIC_SEARCH_OPTIONS_FIELD.POPULATION_SIZE_FIELD: population_size,
            GENETIC_SEARCH_OPTIONS_FIELD.BEST_GENOME_SIZE_FIELD: best_genome_size,
            GENETIC_SEARCH_OPTIONS_FIELD.MUTANTS_SIZE_FIELD: mutants_size,
            GENETIC_SEARCH_OPTIONS_FIELD.CROSSOVER_SIZE_FIELD: crossover_size,
            GENETIC_SEARCH_OPTIONS_FIELD.NEWS_SIZE_FIELD: news_size,
            GENETIC_SEARCH_OPTIONS_FIELD.N_EPOCHS_FIELD: n_epochs,
            GENETIC_SEARCH_OPTIONS_FIELD.MUTATION_RATE_PROBABILITY_FIELD: mutation_gene_probability,
            GENETIC_SEARCH_OPTIONS_FIELD.OBJECTIVE_TYPE_FIELD: objective_type,
            GENETIC_SEARCH_OPTIONS_FIELD.RNG_SEED_FIELD: rng_seed}

def get_vocabularies(options: dict) -> dict:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.VOCABULARIES_FIELD]

def get_population_size(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.POPULATION_SIZE_FIELD]

def get_best_genome_size(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.BEST_GENOME_SIZE_FIELD]

def get_mutants_size(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.MUTANTS_SIZE_FIELD]

def get_crossover_size(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.CROSSOVER_SIZE_FIELD]

def get_news_size(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.NEWS_SIZE_FIELD]

def get_n_epochs(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.N_EPOCHS_FIELD]

def get_mutation_gene_probability(options: dict) -> float:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.MUTATION_RATE_PROBABILITY_FIELD]

def get_objective_type(options: dict) -> Strategy:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.OBJECTIVE_TYPE_FIELD]

def get_rng_seed(options: dict) -> int:
    return options[GENETIC_SEARCH_OPTIONS_FIELD.RNG_SEED_FIELD]

def validate_options_dict(options: dict,
                          f_name: str) -> None:
    try:
        adapter = TypeAdapter(GeneticSearchOptions)
        validated_data = adapter.validate_python(options)
    except Exception as e:
        raise com_err.OptimizerError(
            com_err.VALIDATION_ERROR_CODE,
            f"Неверный формат типа Options: {options} в функции {f_name}",
        )

def check_option_parameters_in_dict(options: dict,
                                    f_name: str) -> None:
    if options[GENETIC_SEARCH_OPTIONS_FIELD.POPULATION_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра population_size: {options} в функции {f_name}",
        )
    if options[GENETIC_SEARCH_OPTIONS_FIELD.BEST_GENOME_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра best_genome_size: {options} в функции {f_name}",
        )
    if options[GENETIC_SEARCH_OPTIONS_FIELD.MUTANTS_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра mutants_size: {options} в функции {f_name}",
        )
    if options[GENETIC_SEARCH_OPTIONS_FIELD.CROSSOVER_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра crossover_size: {options} в функции {f_name}",
        )

    if options[GENETIC_SEARCH_OPTIONS_FIELD.NEWS_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра news_size: {options} в функции {f_name}",
        )

    if options[GENETIC_SEARCH_OPTIONS_FIELD.N_EPOCHS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_epochs: {options} в функции {f_name}",
        )

    if (options[GENETIC_SEARCH_OPTIONS_FIELD.MUTATION_RATE_PROBABILITY_FIELD] > 1 or
            options[GENETIC_SEARCH_OPTIONS_FIELD.MUTATION_RATE_PROBABILITY_FIELD] < 0):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_epochs: {options} в функции {f_name}",
        )

    if not is_in_class(STRATEGY_TYPES, options[GENETIC_SEARCH_OPTIONS_FIELD.OBJECTIVE_TYPE_FIELD]):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра objective_type: {options} в функции {f_name}",
        )
    com_type.validate_vocabularies(options[GENETIC_SEARCH_OPTIONS_FIELD.VOCABULARIES_FIELD], f_name)
    com_type.check_vocabularies_parameters_in_dict(options[GENETIC_SEARCH_OPTIONS_FIELD.VOCABULARIES_FIELD], f_name)
