import re
import time
from abc import ABC, abstractmethod
from datetime import date, datetime, timezone
from typing import Any, List, Dict, Optional, Callable, Union
from pydantic import BaseModel

from app.core.logging_config import logger
from app.models.schemas import ValidationError, ValidationReport


def get_value_by_path(data: Any, path: str) -> Any:
    """Helper to extract a nested value from a Pydantic model or dict using dot-notation path."""
    parts = path.split(".")
    current = data
    for part in parts:
        if current is None:
            return None
        
        # Convert Pydantic object to dict if needed
        if hasattr(current, "model_dump"):
            current = current.model_dump()
            
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(current):
                current = current[idx]
            else:
                return None
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            return None
    return current


class ValidationRule(ABC):
    """Abstract Base Class representing a single validation rule."""

    @abstractmethod
    def validate(self, data: Any) -> List[ValidationError]:
        """Runs validation checks on the data and returns a list of ValidationErrors."""
        pass


class RequiredFieldsRule(ValidationRule):
    """Rule to verify that mandatory fields are present and not empty."""

    def __init__(self, required_paths: List[str]):
        self.required_paths = required_paths

    def validate(self, data: Any) -> List[ValidationError]:
        errors = []
        for path in self.required_paths:
            val = get_value_by_path(data, path)
            # Empty check: None, empty string, or empty list/dict
            is_empty = (val is None) or (isinstance(val, str) and not val.strip()) or (isinstance(val, (list, dict)) and not val)
            
            if is_empty:
                errors.append(
                    ValidationError(
                        error_code="MISSING_FIELD",
                        severity="error",
                        message=f"Mandatory field '{path}' is missing or empty.",
                        suggestion=f"Ensure that the document contains '{path}' and it is correctly extracted.",
                        field_path=path
                    )
                )
        return errors


class RegexValidationRule(ValidationRule):
    """Rule to validate that field values match a specific regular expression."""

    def __init__(self, path: str, pattern: str, error_msg: Optional[str] = None, suggestion: Optional[str] = None):
        self.path = path
        self.pattern = re.compile(pattern)
        self.error_msg = error_msg or f"Field '{path}' does not match pattern '{pattern}'."
        self.suggestion = suggestion or "Verify the format of the extracted text."

    def validate(self, data: Any) -> List[ValidationError]:
        val = get_value_by_path(data, self.path)
        if val is None or not isinstance(val, str) or not val.strip():
            return []  # Let RequiredFieldsRule handle empty validation
            
        if not self.pattern.match(val):
            return [
                ValidationError(
                    error_code="REGEX_MISMATCH",
                    severity="error",
                    message=self.error_msg,
                    suggestion=self.suggestion,
                    field_path=self.path
                )
            ]
        return []


class DateRangeRule(ValidationRule):
    """Rule to validate logical date boundaries (e.g. due_date must be after issue_date)."""

    def __init__(self, issue_date_path: str, due_date_path: str):
        self.issue_date_path = issue_date_path
        self.due_date_path = due_date_path

    @staticmethod
    def _parse_date(val: Any) -> Optional[date]:
        if isinstance(val, date):
            return val
        if isinstance(val, str):
            try:
                return datetime.strptime(val, "%Y-%m-%d").date()
            except ValueError:
                pass
        return None

    def validate(self, data: Any) -> List[ValidationError]:
        errors = []
        issue_val = get_value_by_path(data, self.issue_date_path)
        due_val = get_value_by_path(data, self.due_date_path)
        
        issue_date = self._parse_date(issue_val)
        due_date = self._parse_date(due_val)
        
        # 1. Verify range if both exist
        if issue_date and due_date and due_date < issue_date:
            errors.append(
                ValidationError(
                    error_code="INVALID_DATE_RANGE",
                    severity="error",
                    message=f"Due date '{due_date}' cannot be prior to issue date '{issue_date}'.",
                    suggestion="Verify dates on the document to resolve the mismatch.",
                    field_path=self.due_date_path
                )
            )
            
        # 2. Verify issue date is not in the future
        today = date.today()
        if issue_date and issue_date > today:
            errors.append(
                ValidationError(
                    error_code="DATE_IN_FUTURE",
                    severity="error",
                    message=f"Issue date '{issue_date}' is in the future compared to current date '{today}'.",
                    suggestion="Verify if the document issue date was extracted or parsed correctly.",
                    field_path=self.issue_date_path
                )
            )
            
        return errors


class NumericRangeRule(ValidationRule):
    """Rule to validate numeric thresholds (e.g. quantity must be positive)."""

    def __init__(self, path: str, min_val: Optional[float] = None, max_val: Optional[float] = None):
        self.path = path
        self.min_val = min_val
        self.max_val = max_val

    def validate(self, data: Any) -> List[ValidationError]:
        val = get_value_by_path(data, self.path)
        if val is None:
            return []
            
        try:
            num_val = float(val)
        except (ValueError, TypeError):
            return [
                ValidationError(
                    error_code="INVALID_NUMERIC_TYPE",
                    severity="error",
                    message=f"Field '{self.path}' value '{val}' is not a valid number.",
                    suggestion="Ensure only numeric values are supplied.",
                    field_path=self.path
                )
            ]
            
        if self.min_val is not None and num_val < self.min_val:
            return [
                ValidationError(
                    error_code="NUMERIC_OUT_OF_RANGE",
                    severity="error",
                    message=f"Field '{self.path}' value {num_val} is less than minimum limit of {self.min_val}.",
                    suggestion=f"Verify amount bounds on field '{self.path}'.",
                    field_path=self.path
                )
            ]
            
        if self.max_val is not None and num_val > self.max_val:
            return [
                ValidationError(
                    error_code="NUMERIC_OUT_OF_RANGE",
                    severity="error",
                    message=f"Field '{self.path}' value {num_val} is greater than maximum limit of {self.max_val}.",
                    suggestion=f"Verify amount bounds on field '{self.path}'.",
                    field_path=self.path
                )
            ]
            
        return []


class DuplicateDetectionRule(ValidationRule):
    """Rule to detect duplicate entries in nested list structures (e.g. duplicate line items)."""

    def __init__(self, list_path: str, uniqueness_keys: List[str]):
        self.list_path = list_path
        self.uniqueness_keys = uniqueness_keys

    def validate(self, data: Any) -> List[ValidationError]:
        items_list = get_value_by_path(data, self.list_path)
        if not items_list or not isinstance(items_list, list):
            return []
            
        errors = []
        seen_keys = set()
        
        for idx, item in enumerate(items_list):
            # Extract key properties
            key_values = []
            for key in self.uniqueness_keys:
                val = get_value_by_path(item, key)
                key_values.append(str(val).strip().lower() if val is not None else "")
                
            item_signature = tuple(key_values)
            
            # If all key values are empty, skip
            if not any(item_signature):
                continue
                
            if item_signature in seen_keys:
                desc = get_value_by_path(item, "description") or f"Item {idx + 1}"
                errors.append(
                    ValidationError(
                        error_code="DUPLICATE_ENTRY",
                        severity="warning",
                        message=f"Duplicate line item detected: '{desc}' matches a previous line item.",
                        suggestion="Consolidate duplicate line items or verify item counts.",
                        field_path=f"{self.list_path}[{idx}]"
                    )
                )
            else:
                seen_keys.add(item_signature)
                
        return errors


class TotalsVerificationRule(ValidationRule):
    """Business rule checking basic math balancing (subtotal + tax - discount == grand_total)."""

    def __init__(
        self, 
        subtotal_path: str, 
        tax_path: str, 
        discount_path: str, 
        grand_total_path: str,
        tolerance: float = 0.05
    ):
        self.subtotal_path = subtotal_path
        self.tax_path = tax_path
        self.discount_path = discount_path
        self.grand_total_path = grand_total_path
        self.tolerance = tolerance

    def validate(self, data: Any) -> List[ValidationError]:
        subtotal = float(get_value_by_path(data, self.subtotal_path) or 0.0)
        tax = float(get_value_by_path(data, self.tax_path) or 0.0)
        discount = float(get_value_by_path(data, self.discount_path) or 0.0)
        grand_total = float(get_value_by_path(data, self.grand_total_path) or 0.0)
        
        calculated_total = subtotal + tax - discount
        diff = abs(calculated_total - grand_total)
        
        if diff > self.tolerance:
            return [
                ValidationError(
                    error_code="TOTALS_MISMATCH",
                    severity="error",
                    message=(
                        f"Financial calculations mismatch. Stated Grand Total: {grand_total}. "
                        f"Calculated Total (Subtotal {subtotal} + Tax {tax} - Discount {discount}) = {round(calculated_total, 2)}. "
                        f"Discrepancy: {round(diff, 2)} exceeds tolerance of {self.tolerance}."
                    ),
                    suggestion="Verify unit prices, tax formulas, or shipping charges on the invoice.",
                    field_path=self.grand_total_path
                )
            ]
        return []


class CustomCallableRule(ValidationRule):
    """Allows user-defined custom logic via an arbitrary Python callable."""

    def __init__(self, callable_fn: Callable[[Any], List[ValidationError]]):
        self.callable_fn = callable_fn

    def validate(self, data: Any) -> List[ValidationError]:
        try:
            return self.callable_fn(data)
        except Exception as e:
            logger.error(f"Error executing custom user rule: {str(e)}", exc_info=True)
            return [
                ValidationError(
                    error_code="CUSTOM_RULE_FAILED",
                    severity="error",
                    message=f"User-defined custom rule failed to execute: {str(e)}",
                    suggestion="Review custom rule callable script for exceptions."
                )
            ]


class ValidationEngine:
    """Validator coordinator executing registered rules and producing final ValidationReports."""

    def __init__(self, rules: Optional[List[ValidationRule]] = None):
        self.rules = rules or []

    def register_rule(self, rule: ValidationRule):
        """Appends a new ValidationRule to the engine."""
        self.rules.append(rule)

    def validate(self, data: Any) -> ValidationReport:
        """Executes all registered rules against the data and groups reports by severity."""
        logger.info("Validation Started: executing rules engine")
        val_start = time.time()
        all_errors = []
        
        for idx, rule in enumerate(self.rules):
            try:
                rule_errors = rule.validate(data)
                if rule_errors:
                    all_errors.extend(rule_errors)
            except Exception as e:
                logger.error(f"Rule {idx + 1} ({rule.__class__.__name__}) crashed during validation: {str(e)}", exc_info=True)
                all_errors.append(
                    ValidationError(
                        error_code="RULE_CRASH",
                        severity="error",
                        message=f"Validation rule '{rule.__class__.__name__}' crashed: {str(e)}",
                        suggestion="Verify rule constructor arguments or target data paths."
                    )
                )
                
        # Split by severity
        blocking_errors = [err for err in all_errors if err.severity == "error"]
        warnings = [err for err in all_errors if err.severity == "warning"]
        
        is_valid = (len(blocking_errors) == 0)
        val_duration = time.time() - val_start
        
        metadata = {
            "rules_executed": len(self.rules),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "total_issues_found": len(all_errors)
        }
        
        logger.info(
            f"Validation Completed: status={'SUCCESS' if is_valid else 'FAILED'}, "
            f"Errors: {len(blocking_errors)}, Warnings: {len(warnings)}. "
            f"Execution Time: {round(val_duration, 4)} seconds."
        )
        
        return ValidationReport(
            is_valid=is_valid,
            errors=blocking_errors,
            warnings=warnings,
            metadata=metadata
        )
