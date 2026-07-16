"""Desirability functions for multi-objective optimization"""

import math
from abc import ABC, abstractmethod
from typing import Optional

_LOG_FLOOR = 1e-10  # prevents log(0) in geometric mean


class DesirabilityFunction(ABC):
    """
    Abstract base class for desirability functions.
    Converts raw objective values to normalized desirability scores (0-1).
    """

    @abstractmethod
    def calculate(self, value: float) -> float:
        """
        Calculate desirability score for a given value.

        Args:
            value: Raw objective value

        Returns:
            float: Desirability score between 0 and 1
        """
        pass


class MinimizeDesirability(DesirabilityFunction):
    """
    Desirability function for minimization objectives (lower is better).
    Supports both exponential and linear decay based on scale parameter.
    """

    def __init__(self, target: float, acceptable: float, scale: float = 2.0):
        """
        Initialize minimization desirability.

        Args:
            target: Target value (desirability = 1.0, optimal performance)
            acceptable: Acceptable upper limit (desirability approaches 0.0)
            scale: Controls decay shape:
                   - scale = 1.0: Linear decay (more sensitive to cost changes)
                   - scale > 1.0: Exponential decay (original behavior)
        """
        self.target = target
        self.acceptable = acceptable
        self.scale = scale

        if acceptable <= target:
            raise ValueError("acceptable must be > target for minimization")

    def calculate(self, value: float) -> float:
        """Calculate desirability for minimization"""
        if value <= self.target:
            return 1.0

        if self.scale == 1.0:
            # Linear decay from target to acceptable
            # More sensitive to any cost increase
            if value >= self.acceptable:
                return 0.0
            normalized = (value - self.target) / (self.acceptable - self.target)
            desirability = 1.0 - normalized
        else:
            # Exponential decay from target to acceptable (original behavior)
            normalized = (value - self.target) / (self.acceptable - self.target)
            desirability = math.exp(-self.scale * normalized)

        return max(0.0, min(1.0, desirability))


class MaximizeDesirability(DesirabilityFunction):
    """
    Desirability function for maximization objectives (higher is better).
    Uses exponential growth towards target value.
    """

    def __init__(self, target: float, acceptable: float, scale: float = 2.0):
        """
        Initialize maximization desirability.

        Args:
            target: Target value (desirability = 1.0)
            acceptable: Acceptable lower limit (desirability = 0.5)
            scale: Steepness of growth (higher = steeper)
        """
        self.target = target
        self.acceptable = acceptable
        self.scale = scale

        if acceptable >= target:
            raise ValueError("acceptable must be < target for maximization")

    def calculate(self, value: float) -> float:
        """Calculate desirability for maximization"""
        if value >= self.target:
            return 1.0

        if value <= self.acceptable:
            return 0.0

        # Exponential growth from acceptable to target
        normalized = (value - self.acceptable) / (self.target - self.acceptable)
        desirability = 1.0 - math.exp(-self.scale * normalized)

        return max(0.0, min(1.0, desirability))


class TargetDesirability(DesirabilityFunction):
    """
    Desirability function for target values (closer to target is better).
    Supports both Gaussian and linear decay based on scale parameter.
    """

    def __init__(self, target: float, tolerance: float, scale: float = 2.0):
        """
        Initialize target desirability.

        Args:
            target: Target value (desirability = 1.0)
            tolerance: Acceptable deviation (desirability = 0.5 at target ± tolerance for Gaussian,
                      or desirability = 0.0 at target ± tolerance for linear)
            scale: Controls decay shape:
                   - scale = 1.0: Linear decay based on absolute error (more sensitive)
                   - scale > 1.0: Gaussian-like decay (smoother, less sensitive to small changes)
        """
        self.target = target
        self.tolerance = abs(tolerance)
        self.scale = scale

        if self.tolerance == 0:
            raise ValueError("tolerance must be > 0")

    def calculate(self, value: float) -> float:
        """Calculate desirability for target value"""
        # Calculate absolute deviation from target
        deviation = abs(value - self.target)

        if self.scale == 1.0:
            # Linear decay based on absolute error
            # Desirability decreases linearly: 1.0 at target, 0.0 at target ± tolerance
            if deviation == 0:
                return 1.0
            normalized = deviation / self.tolerance
            desirability = max(0.0, 1.0 - normalized)
        else:
            # Gaussian-like function centered on target (original behavior)
            normalized = deviation / self.tolerance
            desirability = math.exp(-self.scale * normalized**2)

        return max(0.0, min(1.0, desirability))


class RangeDesirability(DesirabilityFunction):
    """
    Desirability function for range constraints.
    Desirability = 1.0 within range, drops off outside.
    """

    def __init__(
        self,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        soft_margin: float = 0.1,
    ):
        """
        Initialize range desirability.

        Args:
            min_value: Minimum acceptable value (None = no minimum)
            max_value: Maximum acceptable value (None = no maximum)
            soft_margin: Fraction of range for soft transition (0-1)
        """
        self.min_value = min_value
        self.max_value = max_value
        self.soft_margin = max(0.0, min(0.5, soft_margin))

        if min_value is not None and max_value is not None:
            if min_value >= max_value:
                raise ValueError("min_value must be < max_value")

    def calculate(self, value: float) -> float:
        """Calculate desirability for range constraint"""
        # Perfect if within range
        if self.min_value is not None and value < self.min_value:
            # Below minimum - soft penalty
            range_size = (
                (self.max_value - self.min_value)
                if self.max_value is not None
                else self.min_value * 0.5
            )
            margin = range_size * self.soft_margin
            if margin > 0:
                violation = (self.min_value - value) / margin
                return max(0.0, math.exp(-violation))
            return 0.0

        if self.max_value is not None and value > self.max_value:
            # Above maximum - soft penalty
            range_size = (
                (self.max_value - self.min_value)
                if self.min_value is not None
                else self.max_value * 0.5
            )
            margin = range_size * self.soft_margin
            if margin > 0:
                violation = (value - self.max_value) / margin
                return max(0.0, math.exp(-violation))
            return 0.0

        # Within range
        return 1.0


class LinearDesirability(DesirabilityFunction):
    """
    Linear desirability function.
    Simple linear interpolation between two points.
    """

    def __init__(
        self,
        low_value: float,
        high_value: float,
        low_desirability: float = 0.0,
        high_desirability: float = 1.0,
    ):
        """
        Initialize linear desirability.

        Args:
            low_value: Value corresponding to low_desirability
            high_value: Value corresponding to high_desirability
            low_desirability: Desirability at low_value (default 0.0)
            high_desirability: Desirability at high_value (default 1.0)
        """
        self.low_value = low_value
        self.high_value = high_value
        self.low_desirability = low_desirability
        self.high_desirability = high_desirability

        if low_value == high_value:
            raise ValueError("low_value must be different from high_value")

    def calculate(self, value: float) -> float:
        """Calculate linear desirability"""
        # Clip to range
        if self.low_value < self.high_value:
            if value <= self.low_value:
                return self.low_desirability
            if value >= self.high_value:
                return self.high_desirability
        else:
            if value >= self.low_value:
                return self.low_desirability
            if value <= self.high_value:
                return self.high_desirability

        # Linear interpolation
        fraction = (value - self.low_value) / (self.high_value - self.low_value)
        desirability = self.low_desirability + fraction * (
            self.high_desirability - self.low_desirability
        )

        return max(0.0, min(1.0, desirability))


class CompositeDesirability:
    """
    Combines multiple desirability functions using geometric mean.
    This ensures balanced optimization across objectives.
    """

    def __init__(self, functions: dict[str, tuple[DesirabilityFunction, float]]):
        """
        Initialize composite desirability.

        Args:
            functions: Dict mapping objective names to (desirability_function, weight) tuples
        """
        self.functions = functions

        # Normalize weights
        total_weight = sum(weight for _, weight in functions.values())
        if total_weight == 0:
            raise ValueError("Total weight must be > 0")

        self.normalized_weights = {
            name: weight / total_weight for name, (_, weight) in functions.items()
        }

    def calculate(self, values: dict[str, float]) -> tuple[float, dict[str, float]]:
        """
        Calculate composite desirability using weighted geometric mean.

        The geometric mean ensures that a near-zero score on *any* objective
        pulls the overall score towards zero, preventing one strong objective
        from masking failures on another.

        Args:
            values: Dict mapping objective names to their values

        Returns:
            Tuple of (overall_desirability, individual_desirabilities)
        """
        individual = {}
        weighted_log_sum = 0.0

        for name, (func, _) in self.functions.items():
            if name not in values:
                raise ValueError(f"Missing value for objective: {name}")

            desirability = func.calculate(values[name])
            individual[name] = desirability

            weight = self.normalized_weights[name]
            weighted_log_sum += weight * math.log(max(desirability, _LOG_FLOOR))

        overall = math.exp(weighted_log_sum)
        return overall, individual

    def add_function(self, name: str, func: DesirabilityFunction, weight: float = 1.0):
        """Add a new desirability function"""
        self.functions[name] = (func, weight)

        # Recalculate normalized weights
        total_weight = sum(w for _, w in self.functions.values())
        self.normalized_weights = {
            n: w / total_weight for n, (_, w) in self.functions.items()
        }
