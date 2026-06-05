"""Exceptions raised by decisionlab."""
class DecisionLabError(Exception):
    pass


class ConfigError(DecisionLabError):
    pass


class PolicyShapeError(DecisionLabError):
    pass
