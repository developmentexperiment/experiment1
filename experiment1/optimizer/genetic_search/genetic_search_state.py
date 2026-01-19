from pydantic import TypeAdapter
from typing import Dict, List, Any, Optional, TypeAlias, TypedDict
from dataclasses import dataclass

from experiment1.optimizer.common.common_types import STRATEGY_TYPES, Strategy, is_in_class
import experiment1.optimizer.common.common_errors as com_err


class GENETIC_SEARCH_STATE_FIELD:
    VOCABULARIES_FIELD = "vocabularies"
    BEST_VECTORS_FIELD = "best_vectors"
    POPULATION_SIZE_FIELD = "population_size"
    BEST_GENOME_SIZE_FIELD = "best_genome_size"
    MUTANTS_SIZE_FIELD = "mutants_size"
    CROSSOVER_SIZE_FIELD = "crossover_size"
    NEWS_SIZE_FIELD = "news_size"
    N_EPOCHS_FIELD = "n_epochs"
    EPOCH_FIELD = "epoch"
    MUTATION_GENE_PROBABILITY_FIELD = "mutation_gene_probability"
    OBJECTIVE_TYPE_FIELD = "objective_type"
    RNG_SEED_FIELD = "rng_seed"

PopulationVectors: TypeAlias = List[Dict[str, Any]]

@dataclass
class GeneticSearchState:
    best_vectors: PopulationVectors
    population_size: int
    best_genome_size: int
    mutants_size: int
    crossover_size: int
    news_size: int
    n_epochs: int
    epoch: int
    mutation_gene_probability: float
    objective_type: Strategy
    rng_seed: Optional[int]

def build_state(best_vectors: PopulationVectors = None,
                population_size: int = 100,
                best_genome_size: int = 100,
                mutants_size: int = 100,
                crossover_size: int = 100,
                news_size: int = 100,
                n_epochs: int = 50,
                epoch: int = 0,
                mutation_gene_probability: float = 0.1,
                objective_type: Strategy = STRATEGY_TYPES.MINIMIZE,
                rng_seed: Optional[int] = None) -> dict:
    if best_vectors is None:
        best_vectors = []
    return {GENETIC_SEARCH_STATE_FIELD.BEST_VECTORS_FIELD: best_vectors,
            GENETIC_SEARCH_STATE_FIELD.POPULATION_SIZE_FIELD: population_size,
            GENETIC_SEARCH_STATE_FIELD.BEST_GENOME_SIZE_FIELD: best_genome_size,
            GENETIC_SEARCH_STATE_FIELD.MUTANTS_SIZE_FIELD: mutants_size,
            GENETIC_SEARCH_STATE_FIELD.CROSSOVER_SIZE_FIELD: crossover_size,
            GENETIC_SEARCH_STATE_FIELD.NEWS_SIZE_FIELD: news_size,
            GENETIC_SEARCH_STATE_FIELD.N_EPOCHS_FIELD: n_epochs,
            GENETIC_SEARCH_STATE_FIELD.EPOCH_FIELD: epoch,
            GENETIC_SEARCH_STATE_FIELD.MUTATION_GENE_PROBABILITY_FIELD: mutation_gene_probability,
            GENETIC_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD: objective_type,
            GENETIC_SEARCH_STATE_FIELD.RNG_SEED_FIELD: rng_seed}

def is_optimization_done(state: dict) -> bool:
    index = get_epoch(state)
    n_epochs = get_n_epochs(state)
    return index >= n_epochs

def get_best_vectors(state: dict) -> PopulationVectors:
    return state[GENETIC_SEARCH_STATE_FIELD.BEST_VECTORS_FIELD]

def get_population_size(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.POPULATION_SIZE_FIELD]

def get_best_genome_size(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.BEST_GENOME_SIZE_FIELD]

def get_mutants_size(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.MUTANTS_SIZE_FIELD]

def get_crossover_size(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.CROSSOVER_SIZE_FIELD]

def get_news_size(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.NEWS_SIZE_FIELD]

def get_n_epochs(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.N_EPOCHS_FIELD]

def get_epoch(state: dict) -> int:
    return state[GENETIC_SEARCH_STATE_FIELD.EPOCH_FIELD]

def get_mutation_gene_probability(state: dict) -> float:
    return state[GENETIC_SEARCH_STATE_FIELD.MUTATION_GENE_PROBABILITY_FIELD]

def get_objective_type(state: dict) -> Strategy:
    return state[GENETIC_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD]

def get_rng_seed(state: dict) -> Optional[int]:
    return state[GENETIC_SEARCH_STATE_FIELD.RNG_SEED_FIELD]


def validate_state_dict(state: dict,
                        f_name: str) -> None:
    try:
        adapter = TypeAdapter(GeneticSearchState)
        validated_data = adapter.validate_python(state)
    except Exception as e:
        raise com_err.OptimizerError(
            com_err.VALIDATION_ERROR_CODE,
            f"Неверный формат типа State: {state} в функции {f_name}",
        )

def check_state_parameters_in_dict(state: dict,
                                   f_name: str) -> None:
    if state[GENETIC_SEARCH_STATE_FIELD.POPULATION_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра population_size: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.BEST_GENOME_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра best_genome_size: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.MUTANTS_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра mutants_size: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.CROSSOVER_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра crossover_size: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.NEWS_SIZE_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра news_size: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.N_EPOCHS_FIELD] < 1:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_epochs: {state} в функции {f_name}",
        )

    if state[GENETIC_SEARCH_STATE_FIELD.EPOCH_FIELD] < 0:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра epoch: {state} в функции {f_name}",
        )

    if (state[GENETIC_SEARCH_STATE_FIELD.MUTATION_GENE_PROBABILITY_FIELD] > 1
            or state[GENETIC_SEARCH_STATE_FIELD.MUTATION_GENE_PROBABILITY_FIELD] < 0):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра n_epochs: {state} в функции {f_name}",
        )

    if not is_in_class(STRATEGY_TYPES, state[GENETIC_SEARCH_STATE_FIELD.OBJECTIVE_TYPE_FIELD]):
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE,
            f"Неверное значение параметра objective_type: {state} в функции {f_name}",
        )
