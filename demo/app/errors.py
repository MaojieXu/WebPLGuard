"""Safe, user-facing error categories for the interactive demo."""


class FilterError(RuntimeError):
    pass


class TargetEmptyError(RuntimeError):
    pass


class TargetIncompleteError(RuntimeError):
    pass


class TargetAPIError(RuntimeError):
    pass
