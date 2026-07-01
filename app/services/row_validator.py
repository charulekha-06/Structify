from typing import Any, List, Optional, Callable
from pydantic import BaseModel

from app.core.logging_config import logger
from app.models.schemas import RowValidationReport


class RowValidatorService:
    """Service to validate row-level extraction properties and calculate completion validation metrics."""

    @staticmethod
    def _is_row_blank(row_dict: dict) -> bool:
        """Determines if a row contains only nulls, empty strings, or spaces."""
        for val in row_dict.values():
            if val is not None:
                if isinstance(val, str) and val.strip():
                    return False
                elif not isinstance(val, str):
                    return False
        return True

    @staticmethod
    def validate_rows(
        extracted_rows: List[Any], 
        expected_row_count: int, 
        row_error_check: Optional[Callable[[dict], bool]] = None
    ) -> RowValidationReport:
        """
        Audits extracted table rows against expected row counts, detects duplicate,
        blank, or erroneous rows, and returns a detailed RowValidationReport.
        
        Args:
            extracted_rows: List of extracted rows (either dicts or Pydantic models).
            expected_row_count: The total number of rows expected in the document.
            row_error_check: Optional callable that returns True if a row dict has validation errors.
            
        Returns:
            A RowValidationReport object.
        """
        logger.info(f"Auditing {len(extracted_rows)} extracted rows against {expected_row_count} expected rows")
        
        total_rows_found = len(extracted_rows)
        rows_missing = max(0, expected_row_count - total_rows_found)
        
        blank_rows = 0
        duplicate_rows = 0
        rows_with_errors = 0
        details = []
        
        seen_signatures = set()
        
        for idx, row in enumerate(extracted_rows):
            # Convert Pydantic model to dictionary representation if needed
            if hasattr(row, "model_dump"):
                row_dict = row.model_dump()
            elif isinstance(row, dict):
                row_dict = row
            else:
                row_dict = vars(row)
                
            # 1. Blank check
            if RowValidatorService._is_row_blank(row_dict):
                blank_rows += 1
                details.append(f"Row {idx + 1} is entirely blank.")
                continue  # Blank rows are not audited for errors or duplicates
                
            # 2. Duplicate check
            # Create a string representation signature of all values to detect identical entries
            sig_values = []
            for k, v in sorted(row_dict.items()):
                sig_values.append(f"{k}:{str(v).strip().lower() if v is not None else ''}")
            row_signature = "||".join(sig_values)
            
            if row_signature in seen_signatures:
                duplicate_rows += 1
                details.append(f"Row {idx + 1} is a duplicate of a previous row.")
            else:
                seen_signatures.add(row_signature)
                
            # 3. Custom error checking
            if row_error_check:
                try:
                    if row_error_check(row_dict):
                        rows_with_errors += 1
                        details.append(f"Row {idx + 1} failed custom rule validation.")
                except Exception as e:
                    logger.error(f"Row error checker crashed on row {idx + 1}: {str(e)}")
                    rows_with_errors += 1
                    details.append(f"Row {idx + 1} check crashed with error: {str(e)}")

        # 4. Calculate Validation Percentage
        # Validation score counts correct unique non-empty rows relative to expected count
        if expected_row_count > 0:
            correct_unique_rows = total_rows_found - duplicate_rows - blank_rows - rows_with_errors
            # Cap percentage bounds between 0.0 and 100.0
            percentage = (correct_unique_rows / expected_row_count) * 100
            validation_percentage = round(max(0.0, min(100.0, percentage)), 2)
        else:
            validation_percentage = 100.0

        # 5. Determine Overall Completion Status
        # Status succeeds only if validation meets 100% threshold and has no anomalies
        has_anomalies = (rows_missing > 0) or (duplicate_rows > 0) or (blank_rows > 0) or (rows_with_errors > 0)
        status = "SUCCESS" if (validation_percentage >= 100.0 and not has_anomalies) else "FAILED"
        
        # Build log audit summary details
        details.insert(0, f"Expected: {expected_row_count} | Found: {total_rows_found} | Missing: {rows_missing}")
        if duplicate_rows:
            details.append(f"Audit warning: Found {duplicate_rows} duplicate rows.")
        if blank_rows:
            details.append(f"Audit warning: Found {blank_rows} blank rows.")
        if rows_with_errors:
            details.append(f"Audit error: Found {rows_with_errors} rows failing validation.")
            
        logger.info(f"Row validation audit complete: Status: {status} | Score: {validation_percentage}%")
        
        return RowValidationReport(
            expected_rows=expected_row_count,
            total_rows_found=total_rows_found,
            rows_missing=rows_missing,
            duplicate_rows=duplicate_rows,
            blank_rows=blank_rows,
            rows_with_errors=rows_with_errors,
            validation_percentage=validation_percentage,
            status=status,
            details=details
        )
