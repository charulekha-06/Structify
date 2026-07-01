import pandas as pd
from typing import List, Dict, Any, Optional
from app.core.logging_config import logger
from app.models.schemas import InvoiceItem


class DataService:
    """Service to handle post-extraction data manipulation and validation using pandas."""

    @staticmethod
    def items_to_dataframe(items: List[Any]) -> pd.DataFrame:
        """
        Converts extracted line items to a pandas DataFrame.
        Works for both InvoiceItem instances or dictionaries.
        """
        if not items:
            return pd.DataFrame()
        
        # Convert objects to dictionaries if necessary
        dict_items = []
        for item in items:
            if hasattr(item, "model_dump"):
                dict_items.append(item.model_dump())
            elif isinstance(item, dict):
                dict_items.append(item)
            else:
                dict_items.append(vars(item))
                
        return pd.DataFrame(dict_items)

    @staticmethod
    def analyze_invoice_financials(
        line_items: List[InvoiceItem], 
        subtotal: Optional[float], 
        tax_amount: Optional[float], 
        total_amount: float
    ) -> Dict[str, Any]:
        """
        Uses pandas to aggregate line items, calculate discrepancies,
        and provide summary metrics.
        """
        analysis = {
            "calculated_subtotal": 0.0,
            "calculated_total": 0.0,
            "discrepancy_detected": False,
            "discrepancy_amount": 0.0,
            "item_count": len(line_items)
        }

        if not line_items:
            logger.info("No line items to analyze")
            return analysis

        try:
            # Load into Pandas DataFrame
            df = DataService.items_to_dataframe(line_items)
            
            # Fill missing unit prices or quantities with 0 or estimate
            df["quantity"] = pd.to_numeric(df["quantity"]).fillna(1.0)
            df["unit_price"] = pd.to_numeric(df["unit_price"]).fillna(0.0)
            
            # Compute total_amount per line item if it's missing
            if "total_amount" not in df.columns or df["total_amount"].isnull().any():
                df["total_amount"] = df["quantity"] * df["unit_price"]

            # Calculate metrics
            calc_subtotal = float(df["total_amount"].sum())
            analysis["calculated_subtotal"] = round(calc_subtotal, 2)
            
            tax = tax_amount if tax_amount is not None else 0.0
            calc_total = calc_subtotal + tax
            analysis["calculated_total"] = round(calc_total, 2)

            # Check discrepancies
            expected_subtotal = subtotal if subtotal is not None else calc_subtotal
            subtotal_diff = abs(calc_subtotal - expected_subtotal)
            total_diff = abs(calc_total - total_amount)

            if total_diff > 0.05 or subtotal_diff > 0.05:
                analysis["discrepancy_detected"] = True
                analysis["discrepancy_amount"] = round(total_diff, 2)
                logger.warning(
                    f"Financial discrepancy detected: Calculated Total ({calc_total}) vs "
                    f"Stated Total ({total_amount}). Diff: {total_diff}"
                )

        except Exception as e:
            logger.error(f"Error analyzing financials with pandas: {str(e)}", exc_info=True)
            # We don't raise here, we just return empty/partial metrics so extraction is not blocked
            
        return analysis
