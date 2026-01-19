import experiment1.optimizer.grid_search.grid_search as grid_search
import experiment1.optimizer.grid_search.grid_search_state as grid_state
import experiment1.optimizer.genetic_search.gentic_search as genetic_search
import experiment1.optimizer.genetic_search.genetic_search_state as genetic_state

import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.common.common_checks as com_check
import experiment1.optimizer.common.common_errors as com_err

from experiment1.optimizer.common.common_types import (
    ALGORITHM_TYPES,
    Algorithm,
    STRATEGY_TYPES,
    Strategy
)

class SDK_FIELD:
    IS_OPTIMIZATION_DONE_FIELD = 'is_optimization_done'
    FIRST_GENERATE_FIELD = 'first_generate'
    NEXT_GENERATE_FIELD = 'next_generate'
    OPTIMIZE_FIELD = 'optimizer'

algo_hash = {
    com_type.ALGORITHM_TYPES.GRID_SEARCH: {
        SDK_FIELD.IS_OPTIMIZATION_DONE_FIELD: grid_state.is_optimization_done,
        SDK_FIELD.FIRST_GENERATE_FIELD: grid_search.first_generate,
        SDK_FIELD.NEXT_GENERATE_FIELD: grid_search.next_generate,
        SDK_FIELD.OPTIMIZE_FIELD: grid_search.optimize
    },
    com_type.ALGORITHM_TYPES.GENETIC_SEARCH: {
        SDK_FIELD.IS_OPTIMIZATION_DONE_FIELD: genetic_state.is_optimization_done,
        SDK_FIELD.FIRST_GENERATE_FIELD: genetic_search.first_generate,
        SDK_FIELD.NEXT_GENERATE_FIELD: genetic_search.next_generate,
        SDK_FIELD.OPTIMIZE_FIELD: genetic_search.optimize
    }
}

'''
    Параметры для функций optimize, first_generate, next_generate, is_optimization_done

    Параметр algorithm: алгоритм перебора
    Пример:

    ALGORITHM = {
        GRID_SEARCH: GRID_SEARCH,
        GA_SEARCH: GA_SEARCH
    }


    Параметр vocabularies: список параметров для перебора, зависят от того что перебираем
    Пример:
    {
        'changepoint_prior_scale': [0.001, 0.01, 0.1, 1.0],
        'changepoint_range': [0.1, 0.2, 0.3, 0.5],
        'daily_seasonality': [False, True],
        'granularity': ['D'],
        'growth': ['linear', 'flat', 'logistic'],
        'history': [30, 60, 90, 120, 150, 180],
        'interval_width': [0.2, 0.3, 0.4, 0.5, 0.8, 1.0],
        'mcmc_samples': [100, 200, 300, 500, 1000],
        'n_changepoints': [10, 20, 30, 40, 50],
        'scaling': ['absmax', 'minmax'],
        'seasonality_mode': ['additive', 'multiplicative'],
        'seasonality_prior_scale': [0.01, 0.05, 1.0, 10.0],
        'smooth': [False, True],
        'uncertainty_samples': [100, 200, 300, 500, 1000],
        'weekly_seasonality': [False, True],
        'yearly_seasonality': [False, True]
    }

    Параметр options: зависит от модели, стартовая инициализация перебора
    Пример для Grid Search:
    {
        'n_combinations': 100,
        'n_step_combinations': 3,
        'objective_type': 'minimize',
        'vocabularies': 
            {
                'changepoint_prior_scale': [0.001, 0.01, 0.1, 1.0],
                'changepoint_range': [0.1, 0.2, 0.3, 0.5],
                'daily_seasonality': [False, True],
                'granularity': ['D'],
                'growth': ['linear', 'flat', 'logistic'],
                'history': [30, 60, 90, 120, 150, 180],
                'interval_width': [0.2, 0.3, 0.4, 0.5, 0.8, 1.0],
                'mcmc_samples': [100, 200, 300, 500, 1000],
                'n_changepoints': [10, 20, 30, 40, 50],
                'scaling': ['absmax', 'minmax'],
                'seasonality_mode': ['additive', 'multiplicative'],
                'seasonality_prior_scale': [0.01, 0.05, 1.0, 10.0],
                'smooth': [False, True],
                'uncertainty_samples': [100, 200, 300, 500, 1000],
                'weekly_seasonality': [False, True],
                'yearly_seasonality': [False, True]
            }
    }

    Параметр candidates: кандидаты с их оценкой
    [
        {
            'estimation': -1.0,
            'parameters': 
            {
                'changepoint_prior_scale': 0.001,
                'changepoint_range': 0.1,
                'daily_seasonality': False,
                'granularity': 'D',
                'growth': 'linear',
                'history': 30,
                'interval_width': 0.2,
                'mcmc_samples': 100,
                'n_changepoints': 10,
                'scaling': 'absmax',
                'seasonality_mode': 'additive',
                'seasonality_prior_scale': 0.01,
                'smooth': False,
                'uncertainty_samples': 100,
                'weekly_seasonality': False,
                'yearly_seasonality': False
                }
            },
        {
            'estimation': -1.0,
            'parameters': 
            {
                'changepoint_prior_scale': 0.001,
                'changepoint_range': 0.1,
                'daily_seasonality': False,
                'granularity': 'D',
                'growth': 'linear',
                'history': 60,
                'interval_width': 0.2,
                'mcmc_samples': 100,
                'n_changepoints': 10,
                'scaling': 'absmax',
                'seasonality_mode': 'additive',
                'seasonality_prior_scale': 0.01,
                'smooth': False,
                'uncertainty_samples': 100,
                'weekly_seasonality': False,
                'yearly_seasonality': False
            }
        },
        {
            'estimation': -1.0,
            'parameters': 
            {
                'changepoint_prior_scale': 0.001,
                'changepoint_range': 0.1,
                'daily_seasonality': False,
                'granularity': 'D',
                'growth': 'linear',
                'history': 90,
                'interval_width': 0.2,
                'mcmc_samples': 100,
                'n_changepoints': 10,
                'scaling': 'absmax',
                'seasonality_mode': 'additive',
                'seasonality_prior_scale': 0.01,
                'smooth': False,
                'uncertainty_samples': 100,
                'weekly_seasonality': False,
                'yearly_seasonality': False
            }
        }
    ]


    Параметр state: состояние алгоритма, зависит от алгоритма перебора    
    Пример для Grid Search:
    {
        'best_vectors': [],
        'index': 3,
        'n_cartesian_product': 55296000,
        'n_combinations': 100,
        'n_step_combination': 3,
        'objective_type': 'minimize'
    }

    Параметр result: лучший результат
    {
        'estimation': 0.4943228018983046,
        'parameters': 
        {   
            'changepoint_prior_scale': 0.001,
            'changepoint_range': 0.1,
            'daily_seasonality': False,
            'granularity': 'D',
            'growth': 'linear',
            'history': 90,
            'interval_width': 0.2,
            'mcmc_samples': 100,
            'n_changepoints': 10,
            'scaling': 'absmax',
            'seasonality_mode': 'additive',
            'seasonality_prior_scale': 0.01,
            'smooth': False,
            'uncertainty_samples': 100,
            'weekly_seasonality': False,
            'yearly_seasonality': False
        }
    }

'''


def first_generate(algorithm: Algorithm,
                   vocabularies: dict[str, list],
                   options: dict) -> tuple[list, dict]:
    '''
    Параметры:
        algorithm: алгоритм перебора
        vocabularies: список параметров для перебора
        options: зависит от модели, стартовая инициализация перебора

    Возвращаемое значение:
        candidates: список кандидатов, у всех кандидатов оценка -1
        state: новое состояние алгоритма
    '''
    com_check.algorithm_check(algorithm, "first_generate")
    com_check.vocabularies_check(vocabularies, "first_generate")
    com_check.options_check(algorithm, options, "first_generate")
    
    if algorithm not in algo_hash:
        raise Exception(
            com_err.UNKNOWN_ERROR_CODE,
            f"Тип алгоритм {algorithm} не поддерживается в функции first_generate"
        )
        
    return algo_hash[algorithm][SDK_FIELD.FIRST_GENERATE_FIELD](vocabularies, options)


def is_optimization_done(algorithm: Algorithm,
                         state: dict) -> bool:
    '''
    Параметры:
        algorithm: алгоритм перебора
        state: зависящее от модели состояние цикла перебора
    Возвращаемое значение:
        True, если перебор завершён, False - в противном случае
    '''
    com_check.algorithm_check(algorithm, "is_optimization_done")
    com_check.state_check(algorithm, state, "is_optimization_done")

    if algorithm not in algo_hash:
        raise Exception(
            com_err.UNKNOWN_ERROR_CODE,
            f"Тип алгоритм {algorithm} не поддерживается в функции is_optimization_done"
        )
    
    return algo_hash[algorithm][SDK_FIELD.IS_OPTIMIZATION_DONE_FIELD](state)


def next_generate(algorithm: Algorithm,
                  vocabularies: dict[str, list],
                  state: dict = None) -> tuple[list, dict]:
    '''
    Параметры:
        algorithm: алгоритм перебора
        vocabularies: список параметров для перебора
        state: зависящая от модели состояние цикла перебора
    Возвращаемое значение:
        candidates: список кандидатов, у всех кандидатов оценка -1
        state: новое состояние алгоритма
    '''
    com_check.algorithm_check(algorithm, "next_generate")
    com_check.vocabularies_check(vocabularies, "next_generate")
    com_check.state_check(algorithm, state, "next_generate")
    
    if algorithm not in algo_hash:
        raise Exception(
            com_err.UNKNOWN_ERROR_CODE,
            f"Тип алгоритм {algorithm} не поддерживается в функции next_generate"
        )

    return algo_hash[algorithm][SDK_FIELD.NEXT_GENERATE_FIELD](vocabularies, state)


def optimize(algorithm: Algorithm,
             vocabularies: dict[str, list],
             estimated_candidates: list,
             state: dict) -> tuple[dict, dict]:
    '''
    Параметры:
        algorithm: алгоритм перебора
        vocabularies: список параметров для перебора
        estimated_candidates: кандидаты после их оценки
        state: зависящая от модели состояние цикла перебора
    Возвращаемое значение:
        result: лучший результат
        state: новое состояние алгоритма
    '''
    com_check.algorithm_check(algorithm, "optimize")
    com_check.vocabularies_check(vocabularies, "optimize")
    com_check.estimated_candidates_check(estimated_candidates, "optimize")
    com_check.state_check(algorithm, state, "optimize")
    
    if algorithm not in algo_hash:
        raise Exception(
            com_err.UNKNOWN_ERROR_CODE,
            f"Тип алгоритм {algorithm} не поддерживается в функции optimize"
        )

    return algo_hash[algorithm][SDK_FIELD.OPTIMIZE_FIELD](vocabularies, estimated_candidates, state)
