# Todo тоже к класс
UNKNOWN_ERROR_CODE = 0
VALIDATION_ERROR_CODE = 1
PARAMETER_ERROR_CODE = 2

ERROR_CODES = {
    UNKNOWN_ERROR_CODE: UNKNOWN_ERROR_CODE,
    VALIDATION_ERROR_CODE: VALIDATION_ERROR_CODE,
    PARAMETER_ERROR_CODE: PARAMETER_ERROR_CODE
}


class OptimizerError(Exception):
    def __init__(self, error_code: int, message: str):
        self.error_code = error_code
        self.message = message
        super().__init__()
