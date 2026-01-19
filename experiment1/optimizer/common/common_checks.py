import experiment1.optimizer.common.common_errors as com_err
import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.grid_search.grid_search_options as grid_opt
import experiment1.optimizer.grid_search.grid_search_state as grid_state
import experiment1.optimizer.genetic_search.genetic_search_options as genetic_opt
import experiment1.optimizer.genetic_search.genetic_search_state as genetic_state


class PARAMETER_FIELDS:
    VOCABS = "vocabularies"
    OPTIONS = "options"
    STATE = "state"
    ESTIMATED_CANDIDATES = "estimated_candidates"

class CHECK_FIELDS:
    VALIDATION_FUNCS_FIELD = "validation"
    CHECK_PARAMETERS_FIELD = "check_parameters"

OPTIONS_VALIDATION_FUNCTIONS = {
    com_type.ALGORITHM_TYPES.GRID_SEARCH:{
        CHECK_FIELDS.VALIDATION_FUNCS_FIELD: grid_opt.validate_options_dict,
        CHECK_FIELDS.CHECK_PARAMETERS_FIELD: grid_opt.check_option_parameters_in_dict,
    },
    com_type.ALGORITHM_TYPES.GENETIC_SEARCH: {
        CHECK_FIELDS.VALIDATION_FUNCS_FIELD: genetic_opt.validate_options_dict,
        CHECK_FIELDS.CHECK_PARAMETERS_FIELD: genetic_opt.check_option_parameters_in_dict,
    }
}

STATE_VALIDATION_FUNCTIONS = {
    com_type.ALGORITHM_TYPES.GRID_SEARCH: {
        CHECK_FIELDS.VALIDATION_FUNCS_FIELD: grid_state.validate_state_dict,
        CHECK_FIELDS.CHECK_PARAMETERS_FIELD: grid_state.check_state_parameters_in_dict
    },
    com_type.ALGORITHM_TYPES.GENETIC_SEARCH: {
        CHECK_FIELDS.VALIDATION_FUNCS_FIELD: genetic_state.validate_state_dict,
        CHECK_FIELDS.CHECK_PARAMETERS_FIELD: genetic_state.check_state_parameters_in_dict
    }
}

def algorithm_check(algorithm: com_type.Algorithm,
                    f_name: str
                    ) -> None:
    com_type.validate_algorithm(algorithm, f_name)
    com_type.check_algorithm(algorithm, f_name)

def vocabularies_check(vocabularies: dict, 
                       f_name: str
                       ) -> None:
    com_type.validate_vocabularies(vocabularies, f_name)
    com_type.check_vocabularies_parameters_in_dict(vocabularies, f_name)

def estimated_candidates_check(estimated_candidates: list, 
                               f_name: str
                               ) -> None:
    com_type.validate_parameters_and_estimations_in_dict(estimated_candidates, 
                                                        f_name)
    com_type.check_parameters_and_estimations_parameters_in_dict(estimated_candidates, 
                                                                f_name)

def options_check(algorithm: com_type.Algorithm,
                  options: dict, 
                  f_name: str
                  ) -> None:
    if algorithm not in OPTIONS_VALIDATION_FUNCTIONS:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE, 
            f"Тип алгоритм {algorithm} не поддерживается в функции {f_name}"
        )
    OPTIONS_VALIDATION_FUNCTIONS[algorithm][CHECK_FIELDS.VALIDATION_FUNCS_FIELD](options, f_name)
    OPTIONS_VALIDATION_FUNCTIONS[algorithm][CHECK_FIELDS.CHECK_PARAMETERS_FIELD](options, f_name)

def state_check(algorithm: com_type.Algorithm,
                state: dict, 
                f_name: str
                ) -> None:
    if algorithm not in STATE_VALIDATION_FUNCTIONS:
        raise com_err.OptimizerError(
            com_err.PARAMETER_ERROR_CODE, 
            f"Тип алгоритм {algorithm} не поддерживается в функции {f_name}"
        )
    STATE_VALIDATION_FUNCTIONS[algorithm][CHECK_FIELDS.VALIDATION_FUNCS_FIELD](state, f_name)
    STATE_VALIDATION_FUNCTIONS[algorithm][CHECK_FIELDS.CHECK_PARAMETERS_FIELD](state, f_name)
