import json
import subprocess
import sys
import os
from pathlib import Path
import shutil
import pprint

import pandas as pd

import experiment1.optimizer.sdk as sdk
import experiment1.optimizer.common.common_types as com_type
import experiment1.optimizer.genetic_search.genetic_search_options as genetic_options
from experiment1.optimizer.common.common_types import MINIMIZE, MAXIMIZE, STRATEGY


OPTIONS_TEMPLATE = {
    "seasonalities": {
        "monthly": {
            "name": "monthly",
            "period": 30.5,
            "fourier_order": 5
        }
    }
}

def process_command(flags: list, cwd: Path):
    cmd = [sys.executable, "-m", "experiment1.predictor.main"]
    cmd.extend(flags)
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise Exception(result.stderr)

def fit(metric_name: str,
        date_from_column: str,
        date_to_column: str,
        value_column: str,
        model_options: str,
        input_url: str,
        output_url: str,
        model_type: str,
        granularity: str,
        model_options_file_name: str = "option.json",
        model_dump_file_name: str = "model.pkl"):
    '''
    fit
    -mn "metric"
    -df "date_from"
    -dt "date_to"
    -v "count"
    -mo "./data/option.json"
    -i "./data/data.csv"
    -o "./data/model_state.tar"
    -m "prophet"
    -f "D"
    --model-dump-file-name "model.pkl"
    '''
    flags = ["fit",
           "--metric-name",
           metric_name,
           "--date-from-column",
           date_from_column,
           "--date-to-column",
           date_to_column,
           "--value-column",
           value_column,
           "--model-options",
           model_options,
           "--input",
           input_url,
           "--output",
           output_url,
           "--model-type",
           model_type,
           "--freq",
           granularity,
           "--model-options-file-name",
           model_options_file_name,
           "--model-dump-file-name",
           model_dump_file_name]
    process_command(flags, PROJECT_ROOT)

def __test(date_from_column: str,
         date_to_column: str,
         history_value_column: str,
         sample_value_column: str,
         model_state: str,
         history_data_url: str,
         sample_data_url: str,
         output_report_md_url: str,
         output_report_png_url: str,
         output_url: str,
         model_type: str,
         granularity: str,
         horizon: str,
         model_options_file_name: str = "options.json",
         model_dump_file_name: str = "model.pkl"):
    '''
    test
    -df "date_from"
    -dt "date_to"
    --history-value-column "count"
    --sample-value-column "value"
    --model-state "./data/model_state.tar"
    --history-data "./data/data.csv"
    --sample-data "./data/sample.csv"
    --output "./data/result.csv"
    --output-md "./data/report.md"
    --output-png "./data/report.png"
    --model-type "prophet"
    --model-options-file-name "options.json"
    --model-dump-file-name "model.pkl"
    --freq "D"
    --horizon 30
    '''
    flags = ["test",
            "--date-from-column",
            date_from_column,
            "--date-to-column",
            date_to_column,
            "--history-value-column",
            history_value_column,
            "--sample-value-column",
            sample_value_column,
            "--model-state",
            model_state,
            "--history-data",
            history_data_url,
            "--sample-data",
            sample_data_url,
            "--output-md",
            output_report_md_url,
            "--output-png",
            output_report_png_url,
            "--model-type",
            model_type,
            "--freq",
            granularity,
            "--horizon",
            horizon,
            "--model-options-file-name",
            model_options_file_name,
            "--model-dump-file-name",
            model_dump_file_name,
            "-o",
            output_url,]
    process_command(flags, PROJECT_ROOT)


def save_options(params: dict, path: str) -> None:
    with open(path, 'w', encoding="utf-8") as f:
        json.dump(OPTIONS_TEMPLATE | params, f, indent=4)

def get_estimation(path: str, metric: str) -> float:
    with open(path, 'r', encoding="utf-8") as f:
        data = json.load(f)
        return float(data[metric])

def cut_end_df(df: pd.DataFrame,
               cut_size: int) -> tuple[pd.DataFrame, pd.DataFrame]:

    n_total = len(df)
    cut_df = df.iloc[-cut_size:].copy()
    after_cut_df = df.iloc[: n_total - cut_size].copy()
    return after_cut_df, cut_df

def build_train_test_df(df: pd.DataFrame,
                        train_size: int,
                        test_size: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df, test_df = cut_end_df(df, test_size)
    _, train_df = cut_end_df(df, train_size)
    return df, train_df, test_df

def build_train_test_lists(df: pd.DataFrame,
                           n_periods: int,
                           train_size: int,
                           test_size: int) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    train_list = []
    test_list = []
    for _ in range(n_periods):
        df, train_df, test_df = build_train_test_df(df, train_size, test_size)
        train_list.append(train_df)
        test_list.append(test_df)
    return train_list, test_list

def build_csvs(data_list: list[pd.DataFrame],
               path_to_dir: str,
               format_name: str) -> list[str]:
    path_list = []
    for idx, df in enumerate(data_list):
        df_path = os.path.join(path_to_dir, format_name.format(idx=idx))
        df.to_csv(df_path, index=False)
        path_list.append(df_path)
    return path_list

def build_train_test_csvs(df: pd.DataFrame,
                          n_periods: int,
                          train_size: int,
                          test_size: int,
                          path_to_dir: str,
                          train_csv_name: str,
                          test_csv_name: str) -> tuple[list[str], list[str]]:
    train_data, test_data = build_train_test_lists(df,
                                                   n_periods,
                                                   train_size,
                                                   test_size)
    train_names = build_csvs(train_data, path_to_dir, train_csv_name)
    test_names = build_csvs(test_data, path_to_dir, test_csv_name)
    return train_names, test_names

def create_dir_path(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def move_paths(*file_paths: str, dest_dir: str) -> None:
    dest = Path(dest_dir)
    for file in map(Path, file_paths):
        shutil.move(str(file), str(dest / file.name))



METRIC_NAME = "metric"
DATE_FROM_COLUMN = "date_from"
DATE_TO_COLUMN = "date_to"
HISTORY_VALUE_COLUMN = "count"
SAMPLE_VALUE_COLUMN = "count"
# SAMPLE_VALUE_COLUMN = "value"

MODEL_OPTIONS = "option.json"
MODEL_STATE = "model_state.tar"

HISTORY_DATA = "./data/daily.csv"
SAMPLE_DATA = "./data/sample.csv"

OUTPUT = "result.csv"
OUTPUT_MD = "report.md"
OUTPUT_PNG = "report.png"

MODEL_TYPE = "prophet"
MODEL_OPTIONS_FILE_NAME = "options.json"
MODEL_DUMP_FILE_NAME = "model.pkl"
FREQ = "D"
HORIZON = "30"

OUTPUT_JSON = "report.json"
METRIC = "MAPE"
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# METRIC = "MAPE over"
# METRIC = "MAPE under"
# METRIC = "Asymmetric WMAPE"

REPORT_ROOT_DIR = "./data/optimizer_report_genetic"

TMP_DIR = "tmp"

EPOCHS_DIR = "epochs"
EPOCH_DIR = "{idx}_epoch"
CANDIDATE_DIR = "{avg_est}_candidate_{idx}"

PART_DIR = "{est}_part_{idx}"

DATA_DIR = "data"
ORIGINAL_DATA = "./data/daily.csv"
N_PERIODS = 12
TRAIN_SIZE = 90
TEST_SIZE = 30
TRAIN_CSV_NAME = "{idx}_train.csv"
TEST_CSV_NAME = "{idx}_test.csv"

def estimation(params: dict, epoch: int, candidate: int) -> float:

    root_dir = REPORT_ROOT_DIR
    create_dir_path(root_dir)
    tmp_dir = os.path.join(REPORT_ROOT_DIR, TMP_DIR)
    create_dir_path(tmp_dir)

    data_dir = os.path.join(os.getcwd(), root_dir, DATA_DIR)
    create_dir_path(data_dir)

    df = pd.read_csv(ORIGINAL_DATA)
    train_csvs, test_csvs = build_train_test_csvs(df,
                                                  N_PERIODS,
                                                  TRAIN_SIZE,
                                                  TEST_SIZE,
                                                  data_dir,
                                                  TRAIN_CSV_NAME,
                                                  TEST_CSV_NAME)

    options_path = os.path.join(os.getcwd(), tmp_dir, MODEL_OPTIONS)
    model_state_path = os.path.join(os.getcwd(), tmp_dir, MODEL_STATE)

    output_csv_path = os.path.join(os.getcwd(), tmp_dir, OUTPUT)
    output_json_path = os.path.join(os.getcwd(), tmp_dir, OUTPUT_JSON)
    output_png_path = os.path.join(os.getcwd(), tmp_dir, OUTPUT_PNG)
    output_md_path = os.path.join(os.getcwd(), tmp_dir, OUTPUT_MD)

    save_options(params, options_path)

    part_list = []
    avg_estimation = 0.0
    for idx, paths in enumerate(zip(train_csvs, test_csvs)):
        train_path, test_path = paths
        fit(metric_name=METRIC_NAME,
            date_from_column=DATE_FROM_COLUMN,
            date_to_column=DATE_TO_COLUMN,
            value_column=HISTORY_VALUE_COLUMN,
            model_options=options_path,
            input_url=train_path,
            output_url=model_state_path,
            model_type=MODEL_TYPE,
            granularity=FREQ,
            model_options_file_name=MODEL_OPTIONS_FILE_NAME,
            model_dump_file_name=MODEL_DUMP_FILE_NAME)

        __test(date_from_column=DATE_FROM_COLUMN,
               date_to_column=DATE_TO_COLUMN,
               history_value_column=HISTORY_VALUE_COLUMN,
               sample_value_column=SAMPLE_VALUE_COLUMN,
               model_state=model_state_path,
               history_data_url=train_path,
               sample_data_url=test_path,
               output_report_md_url=output_md_path,
               output_report_png_url=output_png_path,
               output_url=output_csv_path,
               model_type=MODEL_TYPE,
               granularity=FREQ,
               horizon=HORIZON,
               model_options_file_name=MODEL_OPTIONS_FILE_NAME,
               model_dump_file_name=MODEL_DUMP_FILE_NAME)

        result_estimation = get_estimation(output_json_path, METRIC)

        part_name = PART_DIR.format(est=result_estimation, idx=idx).replace(".", ",")
        part_path = os.path.join(tmp_dir, part_name)
        create_dir_path(part_path)
        part_list.append(part_path)
        move_paths(output_csv_path,
                   output_json_path,
                   output_png_path,
                   output_md_path,
                   dest_dir=part_path)

        avg_estimation += result_estimation

    avg_estimation /= N_PERIODS

    epoch_name = EPOCH_DIR.format(idx=epoch)
    candidate_name = CANDIDATE_DIR.format(avg_est=avg_estimation,
                                          idx=candidate).replace(".", ",")
    result_candidate_path = os.path.join(REPORT_ROOT_DIR,
                                         EPOCHS_DIR,
                                         epoch_name,
                                         candidate_name)
    create_dir_path(result_candidate_path)

    move_paths(options_path,
               model_state_path,
               *part_list,
               dest_dir=result_candidate_path)

    return avg_estimation

def estimate_func(candidates, epoch: int) -> list:
    result = []
    for idx, candidate in enumerate(candidates):
        candidate = com_type.get_parameters(candidate)
        result.append(
            com_type.build_parameters_and_estimation(
                parameters=candidate,
                estimation=estimation(candidate, epoch, idx)  # mse
            )
        )
    return result


BEST_GENOME_SIZE = 10
MUTANTS_SIZE = 10
CROSSOVER_SIZE = 10
NEWS_SIZE = 10
N_EPOCHS = 5
MUTATION_RATE_PROBABILITY = 0.1
RNG_SEED = 43
OBJECTIVE = STRATEGY[MINIMIZE]
ALGORITHM = sdk.GENETIC_SEARCH
# VOCABS = {
#     # "growth": ['linear', 'flat', 'logistic'], # ['linear', 'flat', 'logistic']
#     "changepoint_prior_scale": [0.001, 0.01, 0.1, 1.0],
#     # "seasonality_mode": ["additive", 'multiplicative'],
#     # "seasonality_prior_scale": [0.01, 0.05, 1.0, 10.0],
#     # "yearly_seasonality": [False, True],
#     # "weekly_seasonality": [False, True],
#     # "n_changepoints": [10, 20, 30, 40, 50],
#     "changepoint_range": [0.1, 0.2, 0.3, 0.5],
#     # "smooth": [False, True]
# }

VOCABS = {
    "growth": ['linear'], # ['linear', 'flat', 'logistic']
    "changepoint_prior_scale": [0.001, 0.01, 0.1, 1.0],
    "seasonality_mode": ["additive"],
    "seasonality_prior_scale": [0.05],
    "yearly_seasonality": [True, False],
    "weekly_seasonality": [True, False],
    "n_changepoints": [10, 20, 30, 40, 50],
    "changepoint_range": [0.1, 0.2, 0.3, 0.5],
    "smooth": [False]
}

# создание опций
options = genetic_options.create_genetic_search_options(vocabularies=VOCABS,
                                                        best_genome_size=BEST_GENOME_SIZE,
                                                        mutants_size=MUTANTS_SIZE,
                                                        crossover_size=CROSSOVER_SIZE,
                                                        news_size=NEWS_SIZE,
                                                        n_epochs=N_EPOCHS,
                                                        mutation_gene_probability=MUTATION_RATE_PROBABILITY,
                                                        objective_type=OBJECTIVE,
                                                        rng_seed=RNG_SEED)

pprint.pprint("options")
pprint.pprint(options)

# первый цикл алгоритма
candidates, state = sdk.first_generate(algorithm=ALGORITHM,
                                       vocabularies=VOCABS,
                                       options=options)

pprint.pprint("candidates")
pprint.pprint(candidates)
pprint.pprint("state")
pprint.pprint(state)

epoch_count = 1

estimate_candidates = estimate_func(candidates, epoch_count)

result, state = sdk.optimize(algorithm=ALGORITHM,
                             vocabularies=VOCABS,
                             estimated_candidates=estimate_candidates,
                             state=state)

pprint.pprint("result")
pprint.pprint(result)
pprint.pprint("state")
pprint.pprint(state)


# остальные циклы алгоритма

while not sdk.is_optimization_done(ALGORITHM, state):
    candidates, state = sdk.next_generate(algorithm=ALGORITHM,
                                          vocabularies=VOCABS,
                                          state=state)

    pprint.pprint("candidates")
    pprint.pprint(candidates)
    pprint.pprint("state")
    pprint.pprint(state)

    epoch_count += 1

    estimate_candidates = estimate_func(candidates, epoch_count)

    result, state = sdk.optimize(algorithm=ALGORITHM,
                                 vocabularies=VOCABS,
                                 estimated_candidates=estimate_candidates,
                                 state=state)

    pprint.pprint("result")
    pprint.pprint(result)
    pprint.pprint("state")
    pprint.pprint(state)

print("done")

if result is not None:
    pprint.pprint(com_type.get_parameters(result))
    pprint.pprint(com_type.get_estimation(result))